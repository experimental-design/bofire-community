# Real Autograd Gradients for TabPFN in BoFire

## Problem

BoTorch's `gen_candidates_scipy` optimizer calls `torch.autograd.grad(acqf_value, candidates)` explicitly. TabPFN's standard inference path (`TabPFNRegressor.predict()`) wraps every forward pass in `torch.inference_mode()`, which detaches all tensors from the autograd graph. This caused:

```
RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

Setting `differentiable_input=True` raises `ValueError: "Differentiable input is not supported for regressors yet."` in TabPFN.

---

## Unacceptable Fix (Finite Differences)

A `torch.autograd.Function` subclass (`_TabPFNFunction`) was used with a central finite-difference backward:

```python
for j in range(d):
    Xp[:, j] += eps;  Xm[:, j] -= eps
    dmean = (f(Xp) - f(Xm)) / (2*eps)
    grad_X[:, j] = gm * dmean + gs * dstd
```

**Cost:** `2 × d` extra TabPFN forward passes per gradient evaluation. Expensive for high-dimensional benchmarks.

---

## Real Gradient Fix (GITBO-style)

Inspired by [GITBO's `VanillaDirectTabPFNRegressor`](https://github.com/rosenyu304/GITBO/blob/main/algorithms/tabpfn_wrapper.py).

### Key Insight

The `TabPFNRegressor` sklearn wrapper hardcodes `inference_mode`. But the underlying `Architecture` transformer (`self.model.models_[0]`) can be called **directly** under normal autograd — no `inference_mode` context.

### Implementation

In `_fit`, after `self.model.fit()`, store direct references:

```python
self._direct_model = self.model.models_[0]       # raw transformer
self._raw_bardist  = self.model.raw_space_bardist_  # FullSupportBarDistribution in y-space
self._y_train_mean = float(self.model.y_train_mean_)
self._y_train_std  = float(self.model.y_train_std_)
self._X_train_t    = torch.tensor(transformed_X.values, dtype=torch.float32)
self._y_znorm_t    = torch.tensor((target - mean) / std, dtype=torch.float32)
```

In `_direct_posterior_stats(X_test)`:

```python
device = next(self._direct_model.parameters()).device
X_test = X_test.to(device)   # keeps grad flowing back to original tensor

# Transformer input: [n_train + n_test, batch=1, d]
X_all   = torch.cat([X_train, X_test], dim=0).unsqueeze(1)
Y_train = y_znorm.unsqueeze(1)   # [n_train, 1] — model infers single_eval_pos from this

# Direct call — no inference_mode, full autograd graph
# Pass categorical_inds=[[]] explicitly (batch=1, no categoricals); None behaves differently.
output = self._direct_model(X_all, Y_train, only_return_standard_out=True,
                            categorical_inds=[[]])
# output shape: [n_test, 1, n_bins] → squeeze → [n_test, n_bins]
output = output.squeeze(1)

# Move output to bardist's device before calling mean/variance.
# FullSupportBarDistribution.mean_of_square() (used by variance()) does NOT call
# .to(logits.device) unlike mean(). Aligning here avoids device mismatch in matmul.
# Autograd grad still flows back through .to() device transfers.
bardist_device = self._raw_bardist.borders.device
output_bd = output.to(bardist_device)
mean_t = self._raw_bardist.mean(output_bd).to(device)      # [n_test], de-normalised
var_t  = self._raw_bardist.variance(output_bd).to(device)  # [n_test]
```

**Result:** `mean_t.sum().backward()` produces valid, non-zero gradients in `X_test.grad` with a **single** forward pass.

---

## Key Details & Gotchas

| Topic | Detail |
|---|---|
| **Device handling** | Save `caller_device = X_test.device` before moving to model device. Return `mean_t` and `var_t` via `.to(caller_device)`. BoFire uses `tkwargs = {"device": "cpu"}` so all baseline and posterior calls come in on CPU. Returning CUDA tensors causes `X[idcs]` to crash inside BoTorch's `prune_inferior_points` with *"indices should be on the same device as the indexed tensor (cpu)"*. Gradients flow through both `.to()` transfers. |
| **Y normalization** | The `raw_space_bardist_` already has borders scaled as `znorm_borders * y_std + y_mean`, so `mean()` and `variance()` return values in the original y-space automatically. No manual de-normalization needed. |
| **Logit format** | `bardist.mean(logits)` applies `softmax(logits)` internally. Pass **raw decoder output** — do **not** call `.log()` on it first (negative values → NaN). |
| **Output shape** | `model(..., only_return_standard_out=True)` returns `[n_test, 1, n_bins]`. Must `squeeze(1)` before passing to bardist. |
| **`categorical_inds`** | Pass `[[]]` explicitly (batch=1, no categoricals). Passing `None` can cause the encoder to behave differently. |
| **Device alignment for variance** | `mean_of_square()` (called by `variance()`) does NOT move tensors to `logits.device` unlike `mean()`. Move output to `bardist.borders.device` first, then move results back to `caller_device`. Grad flows through both `.to()` transfers. |
| **single_eval_pos** | Not passed explicitly. The transformer infers it from `Y_train.shape[0]`. Only training labels are in `Y_train`; test rows get no targets. |
| **`_predict` path kept** | `_predict()` (numpy, via `TabPFNRegressor.predict()`) is still used for the `pd.DataFrame` path (BoFire's internal `predict()` calls). No grad needed there. |

---

## Architecture Diagram

```
fit():
  TabPFNRegressor.fit(X_train, y)
  → stores models_[0], raw_space_bardist_, y_train_mean_, y_train_std_
  → pre-computes _X_train_t, _y_znorm_t

_posterior(X_test: Tensor):   ← X_test is on CPU (BoFire tkwargs = {"device":"cpu"})
  → _direct_posterior_stats(X_test)
       → caller_device = X_test.device        # save CPU
       → X_test = X_test.to(model_device)     # move to CUDA for fast inference
       → X_all = cat([X_train, X_test]).unsqueeze(1)   # [n_train+n_test, 1, d]
       → Y_train = y_znorm.unsqueeze(1)                # [n_train, 1]
       → model_(X_all, Y_train)               # full autograd, no inference_mode
       → output_bd = output.to(bardist_device)         # align for variance()
       → mean_t = bardist.mean(output_bd).to(caller_device)    # back to CPU ✓
       → var_t  = bardist.variance(output_bd).to(caller_device) # back to CPU ✓
  → MultivariateNormal(mean_t, diag(std_t²))   # CPU tensors — BoTorch happy
  → GPyTorchPosterior
  → BoTorch's prune_inferior_points: X[idcs] — both CPU ✓
```

---

## Environment Note

The `tabpfn` conda env has **PyTorch 2.10+cu128** which requires CUDA capability ≥ sm_70. The local Quadro P5000 GPUs are sm_61 — incompatible. Testing was done on CPU (`device="cpu"`) but production runs on a compatible GPU node where `device="cuda"` works correctly.
