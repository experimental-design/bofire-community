from __future__ import annotations

import base64
import pickle
import sys
from typing import Literal, Optional, Type

import numpy as np
import pandas as pd

# ensure that TabICL and its dependencies are importable (assumes user has set $TABICL_PATH and $BOFIRE_PATH correctly)
BOFIRE_PATH = "" # insert the path to your local BoFire clone here if not set via env variable
if BOFIRE_PATH not in sys.path:
    sys.path.insert(0, BOFIRE_PATH)

TABICL_PATH = "" # insert the path to your local TabICL clone here if not set via env variable
if TABICL_PATH not in sys.path:
    sys.path.insert(0, TABICL_PATH)

from tabicl import TabICLRegressor

import bofire.surrogates.api as surrogates
from bofire.data_models.domain.api import Domain, Inputs, Outputs
from bofire.data_models.features.api import AnyOutput, CategoricalInput, ContinuousInput, ContinuousOutput
from bofire.data_models.objectives.api import MaximizeObjective
from bofire.data_models.surrogates.trainable_botorch import TrainableBotorchSurrogate
from bofire.surrogates.surrogate import Surrogate
from bofire.surrogates.trainable import TrainableSurrogate
from bofire.data_models.enum import CategoricalEncodingEnum

from gpytorch.distributions import MultivariateNormal
import torch
from botorch.posteriors.gpytorch import GPyTorchPosterior

from load_data import load_arylation_data


# ─────────────────────────────────────────────────────────────────────────────
# Real autograd gradients for TabICL (GITBO-style direct forward call)
#
# TabICL's inference path wraps everything in torch.no_grad() via its
# InferenceManager (tabicl/model/inference.py:1066).  Every sub-module
# (col_embedder, row_interactor, icl_predictor) gates on self.training:
#   - training=True  → _train_forward() path — NO InferenceManager, NO no_grad
#   - training=False → _inference_forward() path — InferenceManager with no_grad
#
# Strategy: temporarily put the model in training mode and call forward()
# directly.  The preprocessing (CustomStandardScaler + OutlierRemover) is
# reimplemented as differentiable tensor ops so gradients flow end-to-end 
# (TODO: use BoFire implementation which calls torch).
#
# Output: TabICL predicts num_quantiles (default 999) quantile values.
# Mean and variance are computed as mean/var over the monotonicity-corrected
# quantile tensor.
# ─────────────────────────────────────────────────────────────────────────────


class TabICLDataModel(TrainableBotorchSurrogate):
    type: Literal["TabICL"] = "TabICL"
    model_path: Optional[str] = None  # None → auto-download from HuggingFace
    device: str = "cuda"
    n_estimators: int = 8

    @classmethod
    def is_output_implemented(cls, my_type: Type[AnyOutput]) -> bool:
        return isinstance(my_type, type(ContinuousOutput))


class TabICLSurrogate(Surrogate, TrainableSurrogate):
    def __init__(self, data_model: TabICLDataModel, **kwargs):
        self.model_path = data_model.model_path
        self.device = data_model.device
        self.n_estimators = data_model.n_estimators
        super().__init__(data_model=data_model, **kwargs)

    def _fit(self, X: pd.DataFrame, Y: pd.DataFrame, **kwargs):
        transformed_X = self._prepare_data_for_predict(X)
        y_col = self.outputs.get_keys()[0]
        # Store input column names for later use in _posterior
        self.input_keys = transformed_X.columns.tolist()
        target = pd.to_numeric(Y[y_col], errors="raise").to_numpy(dtype=float)

        self.model = TabICLRegressor(
            model_path=self.model_path,
            device=self.device,
            n_estimators=self.n_estimators,
        )
        self.model.fit(transformed_X, target)
        self.model.posterior = self._posterior  # type: ignore

        # ── Direct-forward setup for real autograd gradients ──────────────────
        eg = self.model.ensemble_generator_
        # Prefer "none" normalization (standard-scaling only — easiest to
        # replicate as differentiable tensor ops).  Fall back to first key.
        avail_norms = list(eg.ensemble_configs_.keys())
        norm = "none" if "none" in avail_norms else avail_norms[0]
        prep = eg.preprocessors_[norm]
        feat_shuffle = eg.feature_shuffles_[norm][0]   # first variant's permutation

        # CustomStandardScaler params (applied first inside prep.transform)
        css = prep.standard_scaler_
        self._css_mean   = torch.tensor(css.mean_,  dtype=torch.float32)
        self._css_scale  = torch.tensor(css.scale_, dtype=torch.float32)
        self._css_clip   = (css.clip_min, css.clip_max)   # default (-100, 100)

        # OutlierRemover params (applied after std-scaling)
        outr = prep.outlier_remover_
        self._or_lower = torch.tensor(outr.lower_bounds_, dtype=torch.float32)
        self._or_upper = torch.tensor(outr.upper_bounds_, dtype=torch.float32)

        # Feature-shuffle index (gather)
        self._feat_shuffle_idx = torch.tensor(feat_shuffle, dtype=torch.long)

        # If a non-trivial normalization method is selected we cannot replicate
        # it exactly via tensors; store the sklearn transform as a fallback for
        # the preprocessing step (see _direct_posterior_stats).
        self._has_extra_norm = (prep.normalizer_ is not None)
        self._tabicl_norm_prep = prep  # sklearn pipeline for fallback

        # Pre-processed, shuffled training features  →  stored as a fixed tensor
        X_proc_np = prep.X_transformed_[:, feat_shuffle]  # (n_train, H)
        self._X_train_direct = torch.tensor(X_proc_np, dtype=torch.float32)

        # Scaled training targets (StandardScaler on y)
        self._y_train_scaled = torch.tensor(eg.y_, dtype=torch.float32)  # (n_train,)

        # y inverse-transform coefficients
        self._y_direct_mean = float(self.model.y_scaler_.mean_[0])
        self._y_direct_std  = float(self.model.y_scaler_.scale_[0])

        # The TabICL nn.Module (pretrained weights, kept in eval mode normally)
        self._tabicl_nn     = self.model.model_

    def _predict(self, transformed_X: pd.DataFrame):
        """Return (mean, std) arrays of shape (n, 1) each."""
        predictions = self.model.predict(transformed_X, output_type=["mean", "variance"])
        mean = predictions["mean"].reshape(-1, 1)
        var = np.clip(predictions["variance"].reshape(-1, 1), 1e-12, None)
        std = np.sqrt(var)
        return mean, std

    def _preprocess_test_tensor(self, X_test: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Apply TabICL's "none"-norm preprocessing to X_test as differentiable tensor ops.

        Pipeline (matches tabicl/sklearn/preprocessing.py):
          1. CustomStandardScaler: (X - mean) / scale
          2. OutlierRemover: soft-clamp via log1p
          3. Feature shuffle (differentiable gather)

        If a non-trivial normalizer (power/quantile) was selected, we fall back to
        numpy preprocessing and detach X_test from the graph for that part.
        The gradient still flows through the TabICL model itself.
        """
        if self._has_extra_norm:
            # Non-differentiable sklearn transform as a constant preprocessing step.
            # Gradient is approximate (assumes preprocessing Jacobian ≈ identity).
            X_np   = X_test.detach().cpu().numpy()
            X_proc = self._tabicl_norm_prep.transform(X_np)   # numpy
            X_proc = X_proc[:, self._feat_shuffle_idx.cpu().numpy()]
            # Reattach to X_test so that autograd treats preprocessing as identity
            X_base = torch.tensor(X_proc, dtype=torch.float32, device=device)
            # STE: forward uses preprocessed values, backward pretends preprocessing = I
            return X_test + (X_base - X_test).detach()

        # Differentiable path (only for "none" normalization):
        css_mean  = self._css_mean.to(device)
        css_scale = self._css_scale.to(device)
        # Step 1: standard scaling + clip
        X_proc = (X_test - css_mean) / css_scale
        X_proc = torch.clamp(X_proc, self._css_clip[0], self._css_clip[1])
        # Step 2: OutlierRemover soft-clamp
        lo = self._or_lower.to(device)
        hi = self._or_upper.to(device)
        X_proc = torch.maximum(-torch.log1p(X_proc.abs()) + lo, X_proc)
        X_proc = torch.minimum( torch.log1p(X_proc.abs()) + hi, X_proc)
        # Step 3: feature shuffle (gather — differentiable)
        idx = self._feat_shuffle_idx.to(device)
        return X_proc[:, idx]

    def _direct_posterior_stats(self, X_test: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute mean and variance with real autograd gradients.

        Calls TabICL._train_forward() (no InferenceManager → no no_grad).
        Returns tensors on the same device as X_test.
        """
        caller_device = X_test.device
        caller_dtype  = X_test.dtype
        model_device  = next(self._tabicl_nn.parameters()).device

        # BoFire sends double; TabICL weights are float32 — cast preserves grad
        X_test = X_test.to(device=model_device, dtype=torch.float32)

        # Apply preprocessing as differentiable tensor ops
        X_test_proc = self._preprocess_test_tensor(X_test, model_device)  # (n_test, H)

        # Combine with stored (fixed) training data: shape (1, n_train+n_test, H)
        X_train = self._X_train_direct.to(model_device)           # (n_train, H)
        X_all   = torch.cat([X_train, X_test_proc], dim=0).unsqueeze(0)  # (1, T, H)

        # Training labels: shape (1, n_train)
        y_train = self._y_train_scaled.to(model_device).unsqueeze(0)     # (1, n_train)

        # Run through _train_forward (train mode → no InferenceManager)
        was_training = self._tabicl_nn.training
        self._tabicl_nn.train()
        try:
            raw_quantiles = self._tabicl_nn(X_all, y_train)   # (1, n_test, num_quantiles)
        finally:
            if not was_training:
                self._tabicl_nn.eval()

        raw_quantiles = raw_quantiles.squeeze(0)   # (n_test, num_quantiles)

        # compute stats
        dist         = self._tabicl_nn.quantile_dist(raw_quantiles)
        mono_q       = dist.quantiles                  # (n_test, num_quantiles) monotonic
        mean_scaled  = mono_q.mean(dim=-1)             # (n_test,)
        var_scaled   = mono_q.var(dim=-1)              # (n_test,)

        # Inverse y-scaling (linear → fully differentiable)
        y_std  = self._y_direct_std
        y_mean = self._y_direct_mean
        mean_t = mean_scaled * y_std + y_mean
        var_t  = var_scaled  * (y_std ** 2)

        return mean_t.to(device=caller_device, dtype=caller_dtype), \
               var_t.to(device=caller_device, dtype=caller_dtype)

    def _posterior(self, X, posterior_transform=None, observation_noise=False) -> GPyTorchPosterior:
        if isinstance(X, pd.DataFrame):
            # Direct predict path (not from BoTorch acquisition) — no grad needed
            mean, std = self._predict(X)
            std    = np.maximum(std, 1e-6)
            mean_t = torch.from_numpy(mean.flatten()).float()
            cov_t  = torch.diag(torch.from_numpy(std.flatten() ** 2).float())
            mvn    = MultivariateNormal(mean_t, cov_t)
        else:
            X_in = X if torch.is_tensor(X) else torch.from_numpy(np.asarray(X)).float()
            if X_in.ndim == 2:
                # Simple 2D: [n_test, d] — from BoTorch acquisition optimizer
                mean_t, var_t = self._direct_posterior_stats(X_in)
                std_t  = torch.clamp(var_t, min=1e-12).sqrt()
                cov_t  = torch.diag(std_t ** 2)
                mvn    = MultivariateNormal(mean_t, cov_t)
            else:
                # Batched nD: [*batch_shape, q, d]  (BoTorch MC acquisition)
                *batch_shape, q, d = X_in.shape
                X_flat = X_in.reshape(-1, d)
                mean_t, var_t = self._direct_posterior_stats(X_flat)
                std_t  = torch.clamp(var_t, min=1e-12).sqrt()
                mean_t = mean_t.reshape(*batch_shape, q)
                std_t  = std_t.reshape(*batch_shape, q)
                cov_t  = torch.diag_embed(std_t ** 2)
                mvn    = MultivariateNormal(mean_t, cov_t)

        posterior = GPyTorchPosterior(distribution=mvn)
        if hasattr(self, "outcome_transform"):
            posterior = self.outcome_transform.untransform_posterior(posterior, X=X)
        if posterior_transform is not None:
            return posterior_transform(posterior)
        return posterior

    def _dumps(self) -> str:
        if self.model is None:
            raise ValueError("Model has to be fitted before dumping")
        return base64.b64encode(pickle.dumps(self.model)).decode("utf-8")

    def loads(self, data: str):
        self.model = pickle.loads(base64.b64decode(data.encode("utf-8")))


def register_tabicl_surrogate() -> None:
    surrogates.register(TabICLDataModel, TabICLSurrogate)
