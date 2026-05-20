# Real Autograd Gradients for TabICL in BoFire

## Problem

BoTorch's `gen_candidates_scipy` optimizer calls `torch.autograd.grad(acqf_value, candidates)` explicitly. TabICL's standard inference path wraps every forward pass in `torch.no_grad()` via its `InferenceManager`:

```python
# tabicl/model/inference.py:1066
with torch.no_grad(), flash_attn3_toggle(self.use_fa3):
    return forward_fn(**inputs)
```

This detaches all tensors from the autograd graph, causing:

```
RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

The same `no_grad` block is reached from every predict path in the sklearn regressor (`regressor.py` lines 458, 520, 589).

---

## Previous Fix (Finite Differences)

A `torch.autograd.Function` subclass (`_TabICLFunction`) was used with a central finite-difference backward — identical to the old TabPFN approach.

**Cost:** `2 × d` extra TabICL forward passes per gradient evaluation.

---

## Real Gradient Fix

### Key Insight

Every sub-module of `TabICL` (`col_embedder`, `row_interactor`, `icl_predictor`) gates on `self.training`:

```python
# e.g. tabicl/model/tabicl.py
if self.training:
    out = self._train_forward(X, y_train, ...)   # NO InferenceManager, NO no_grad
else:
    out = self._inference_forward(...)           # goes through InferenceManager → no_grad
```

Temporarily switching the model to **training mode** and calling `forward()` directly bypasses all `no_grad` contexts and produces a fully differentiable computation graph.

### `_fit()` — Extract References After Fitting

```python
eg   = self.model.ensemble_generator_
norm = "none" if "none" in eg.ensemble_configs_ else list(eg.ensemble_configs_)[0]
prep = eg.preprocessors_[norm]
feat_shuffle = eg.feature_shuffles_[norm][0]   # first variant's permutation

# Preprocessing params as tensors
css = prep.standard_scaler_
self._css_mean   = torch.tensor(css.mean_,  dtype=torch.float32)
self._css_scale  = torch.tensor(css.scale_, dtype=torch.float32)
self._css_clip   = (css.clip_min, css.clip_max)   # defaults: (-100, 100)

outr = prep.outlier_remover_
self._or_lower = torch.tensor(outr.lower_bounds_, dtype=torch.float32)
self._or_upper = torch.tensor(outr.upper_bounds_, dtype=torch.float32)

self._feat_shuffle_idx = torch.tensor(feat_shuffle, dtype=torch.long)
self._has_extra_norm   = (prep.normalizer_ is not None)
self._tabicl_norm_prep = prep   # sklearn fallback when extra norm is present

# Fixed training data (stays constant during BO, not part of grad graph)
X_proc_np = prep.X_transformed_[:, feat_shuffle]   # (n_train, H)
self._X_train_direct  = torch.tensor(X_proc_np, dtype=torch.float32)
self._y_train_scaled  = torch.tensor(eg.y_, dtype=torch.float32)   # (n_train,)

# y inverse-transform (y_scaler_ is a StandardScaler on the targets)
self._y_direct_mean = float(self.model.y_scaler_.mean_[0])
self._y_direct_std  = float(self.model.y_scaler_.scale_[0])

self._tabicl_nn = self.model.model_   # the TabICL nn.Module
```

### `_preprocess_test_tensor()` — Differentiable Preprocessing

TabICL's preprocessing pipeline for each normalization variant is:

1. **`CustomStandardScaler`** — `(X - mean) / scale`, then `clamp(-100, 100)`
2. **`OutlierRemover`** — soft-clamp: `max(-log1p(|x|) + L, x)` then `min(log1p(|x|) + U, x)`
3. **Feature shuffle** — integer-indexed column gather

For the `"none"` normalization variant (no power/quantile transform) all three steps are exactly differentiable tensor ops:

```python
X_proc = (X_test - css_mean) / css_scale
X_proc = torch.clamp(X_proc, clip_min, clip_max)
X_proc = torch.maximum(-torch.log1p(X_proc.abs()) + lower_bounds, X_proc)
X_proc = torch.minimum( torch.log1p(X_proc.abs()) + upper_bounds, X_proc)
X_proc = X_proc[:, feat_shuffle_idx]   # differentiable column gather
```

When the "none" variant is not available (only "power"/"quantile" norms exist), a **straight-through estimator (STE)** fallback is used:

```python
X_base = torch.tensor(prep.transform(X_test.detach().cpu().numpy()), ...)
return X_test + (X_base - X_test).detach()
# Forward: uses preprocessed values.  Backward: treats preprocessing as identity.
```

### `_direct_posterior_stats()` — Real Gradient Path

```python
caller_device = X_test.device
caller_dtype  = X_test.dtype   # BoFire sends double; TabICL is float32
model_device  = next(self._tabicl_nn.parameters()).device

# dtype cast preserves grad (autograd tracks .to() operations)
X_test = X_test.to(device=model_device, dtype=torch.float32)

X_test_proc = self._preprocess_test_tensor(X_test, model_device)

X_all  = torch.cat([X_train, X_test_proc], dim=0).unsqueeze(0)  # (1, n_train+n_test, H)
y_train = self._y_train_scaled.unsqueeze(0)                     # (1, n_train)

# Switch to training mode → bypasses InferenceManager → no no_grad
was_training = self._tabicl_nn.training
self._tabicl_nn.train()
try:
    raw_quantiles = self._tabicl_nn(X_all, y_train)   # (1, n_test, num_quantiles)
finally:
    if not was_training:
        self._tabicl_nn.eval()

raw_quantiles = raw_quantiles.squeeze(0)   # (n_test, num_quantiles)

# Monotonicity correction via torch.sort (differentiable) then mean/var
dist     = self._tabicl_nn.quantile_dist(raw_quantiles)
mono_q   = dist.quantiles            # (n_test, num_quantiles)
mean_t   = mono_q.mean(dim=-1) * y_std + y_mean
var_t    = mono_q.var(dim=-1)  * (y_std ** 2)

return mean_t.to(caller_device, caller_dtype), var_t.to(caller_device, caller_dtype)
```

---

## Key Details & Gotchas

| Topic | Detail |
|---|---|
| **`training` mode toggle** | `model.train()` bypasses `InferenceManager` (and its `no_grad`) in every sub-module. Always restore to `eval()` in a `finally` block. |
| **Normalization variant selection** | Prefer `"none"` — it has no sklearn transform that is hard to replicate as tensor ops. TabICL uses `["none", "power"]` by default, so `"none"` is nearly always available. |
| **Feature shuffle** | Use the first shuffle in `feature_shuffles_[norm][0]`. This is deterministic after `fit()`. Column gather `X[:, idx]` is differentiable. |
| **Training data is constant** | `_X_train_direct` and `_y_train_scaled` are fixed numpy → tensor conversions without `requires_grad`. They don't need gradients; only `X_test` does. |
| **dtype mismatch** | BoFire's `tkwargs = {"dtype": torch.double}` sends `float64` tensors. TabICL's weights are `float32`. Cast `X_test` with `.to(dtype=torch.float32)` early. Return results back in the caller's dtype (`float64`) so BoFire/BoTorch matmuls don't fail. |
| **Device handling** | Same pattern as TabPFN: save `caller_device` before moving to `model_device`. Return via `.to(caller_device, caller_dtype)`. Gradients flow through both `.to()` transfers. |
| **Output shape** | `forward()` in training mode returns `(B, n_test, num_quantiles)`. After `squeeze(0)`: `(n_test, num_quantiles)`. `num_quantiles` defaults to 999. |
| **`quantile_dist` call** | `self._tabicl_nn.quantile_dist(raw_quantiles)` returns a `QuantileDistribution`. Access `.quantiles` for the monotonicity-corrected values. Default crossing method is `"sort"` — i.e. `torch.sort` — which is fully differentiable. |
| **Mean/variance formula** | Mean = `mono_q.mean(dim=-1)`, variance = `mono_q.var(dim=-1)`. These are the mean/variance of the 999 quantile *positions*, not of the full distribution. Fast and differentiable. The `predict_stats()` helper on `QuantileDistribution` does the same. |
| **y inverse-transform** | `y_scaler_` is a `StandardScaler` fitted on targets: `mean_orig = scaled * scale + mean`. Variance scales by `scale²`. Both are linear — fully differentiable. |
| **STE for extra norms** | If "power" or "quantile" normalization is selected, exact differentiability through preprocessing is lost. The STE approach passes preprocessed values forward but lets gradients through unchanged (treating preprocessing as identity). This is approximate but sufficient for BO. |
| **No KV cache / ensemble averaging in direct path** | The direct path uses a single ensemble variant (`feature_shuffles_[norm][0]`). The full `predict()` averages over all `n_estimators` variants. The direct path therefore gives slightly different (but gradient-aware) predictions than `_predict()`. |
| **`_predict` kept** | The numpy path via `TabICLRegressor.predict()` (ensemble average, no grad) is still used for the `pd.DataFrame` input path — BoFire's internal evaluation calls. |

---

## Architecture Diagram

```
fit():
  TabICLRegressor.fit(X_train, y)
  → ensemble_generator_.preprocessors_["none"] → CSS + OutlierRemover params as tensors
  → feature_shuffles_["none"][0]               → feat_shuffle_idx tensor
  → prep.X_transformed_[:, shuffle]            → _X_train_direct (fixed float32 tensor)
  → eg.y_                                      → _y_train_scaled (fixed float32 tensor)
  → y_scaler_.mean_, scale_                    → _y_direct_mean, _y_direct_std
  → model_                                     → _tabicl_nn (TabICL nn.Module)

_posterior(X_test: Tensor):   ← X_test is float64 on CPU (BoFire tkwargs)
  → _direct_posterior_stats(X_test)
       → caller_device, caller_dtype = X_test.device, X_test.dtype
       → X_test = X_test.to(model_device, float32)      # dtype cast, grad preserved
       → _preprocess_test_tensor(X_test)
              → (X - css_mean) / css_scale → clamp       # differentiable
              → soft-clamp via log1p                      # differentiable
              → X[:, feat_shuffle_idx]                    # differentiable
       → X_all = cat([X_train_fixed, X_test_proc]).unsqueeze(0)  # (1, T, H)
       → y_train = _y_train_scaled.unsqueeze(0)          # (1, n_train)
       → _tabicl_nn.train()                              # bypass InferenceManager
       → raw_q = _tabicl_nn(X_all, y_train)              # full autograd, (1, n_test, 999)
       → _tabicl_nn.eval()                               # restore
       → mono_q = quantile_dist(raw_q).quantiles         # torch.sort — differentiable
       → mean_t = mono_q.mean(-1) * y_std + y_mean
       → var_t  = mono_q.var(-1)  * y_std²
       → return .to(caller_device, float64)              # back to CPU float64 ✓
  → MultivariateNormal(mean_t, diag(std_t²))             # float64, CPU — BoTorch happy
  → GPyTorchPosterior
```
