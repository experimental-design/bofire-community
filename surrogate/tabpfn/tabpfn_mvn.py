from __future__ import annotations

import base64
import pickle
import sys
from typing import Literal, Type

import numpy as np
import pandas as pd


BOFIRE_PATH = "" # insert the path to your local BoFire clone here if not set via env variable
if BOFIRE_PATH not in sys.path:
    sys.path.insert(0, BOFIRE_PATH)

TABPFN_PATH = "" # insert the path to your local TabPFN clone here if not set via env variable
if TABPFN_PATH not in sys.path:
    sys.path.insert(0, TABPFN_PATH)

from tabpfn import TabPFNRegressor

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
# Real-gradient approach for TabPFN (GITBO-style)
#
# Instead of going through TabPFNRegressor.predict() (which hardcodes
# torch.inference_mode()), we call the raw Architecture transformer directly.
#
# Reference: https://github.com/rosenyu304/GITBO/blob/main/algorithms/tabpfn_wrapper.py
# ─────────────────────────────────────────────────────────────────────────────


class TabPFNDataModel(TrainableBotorchSurrogate):
    type: Literal["TabPFN"] = "TabPFN"
    model_path: str | None = "/home/ravikisl/.cache/tabpfn/tabpfn-v2-regressor.ckpt"
    device: str = "cuda"

    @classmethod
    def is_output_implemented(cls, my_type: Type[AnyOutput]) -> bool:
        return isinstance(my_type, type(ContinuousOutput))


class TabPFN(Surrogate, TrainableSurrogate):
    def __init__(self, data_model: TabPFNDataModel, **kwargs):
        self.model_path = data_model.model_path
        self.device = data_model.device
        super().__init__(data_model=data_model, **kwargs)

    def _fit(self, X: pd.DataFrame, Y: pd.DataFrame, **kwargs):
        transformed_X = self._prepare_data_for_predict(X)
        y_col = self.outputs.get_keys()[0]
        # store all X column names for later use in prediction from transformed X
        self.input_keys = transformed_X.columns.tolist()
        target = pd.to_numeric(Y[y_col], errors="raise").to_numpy(dtype=float)

        self.model = TabPFNRegressor(
            model_path=self.model_path,
            device=self.device,
        )
        self.model.fit(transformed_X, target)

        # Store references for differentiable direct inference (GITBO-style):
        # Calling models_[0] directly bypasses the inference_mode context in the
        # standard inference engine, giving a live autograd graph through X_test.
        self._direct_model  = self.model.models_[0]
        self._raw_bardist   = self.model.raw_space_bardist_
        self._y_train_mean  = float(self.model.y_train_mean_)
        self._y_train_std   = float(self.model.y_train_std_)

        # Raw training tensors (no X preprocessing; in-context learner handles scale)
        self._X_train_t = torch.tensor(
            transformed_X.values.astype(np.float32), dtype=torch.float32
        )
        # Pre-compute z-normalised training targets
        y_znorm = (target - self._y_train_mean) / self._y_train_std
        self._y_znorm_t = torch.tensor(y_znorm.astype(np.float32), dtype=torch.float32)

        self.model.posterior = self._posterior  # type: ignore

    def _predict(self, transformed_X: pd.DataFrame):
        full_out = self.model.predict(transformed_X, output_type="full")
        criterion = full_out["criterion"]          # FullSupportBarDistribution
        logits    = full_out["logits"]             # [n_test, n_bins]
        # criterion.mean/variance operate per-row on [n_test, n_bins] → [n_test]
        mean = criterion.mean(logits).detach().cpu().numpy().reshape(-1, 1)
        var  = criterion.variance(logits).detach().cpu().numpy().reshape(-1, 1)
        std  = np.sqrt(np.clip(var, 1e-12, None))
        return mean, std

    def _direct_posterior_stats(
        self, X_test: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Differentiable mean and variance via direct transformer call.

        Calls the raw Architecture model directly — no inference_mode context —
        so gradients flow through X_test into the returned tensors.  This enables
        BoTorch's L-BFGS-B optimizer to use real analytical gradients instead of
        finite differences.

        X_test: [n_test, d]  (float32, on any device)
        Returns: (mean, var) each [n_test], on the SAME device as X_test.
        """
        # Run model on its own device (e.g. CUDA), but return tensors on the
        # caller's device so BoFire/BoTorch can index into CPU tensors safely.
        # Gradients still flow through .to() since device transfers are differentiable.
        caller_device = X_test.device
        model_device  = next(self._direct_model.parameters()).device
        X_test = X_test.to(model_device)

        X_train = self._X_train_t.to(model_device)    # [n_train, d]
        y_znorm = self._y_znorm_t.to(model_device)    # [n_train]

        # Build [n_train+n_test, 1, d] — transformer expects (seq_len, batch=1, d)
        X_all = torch.cat([X_train, X_test], dim=0).unsqueeze(1)

        # Training targets only, shape [n_train, 1] — model infers single_eval_pos
        Y_train = y_znorm.unsqueeze(1)

        # Direct forward pass under normal autograd (no inference_mode wrapper)
        self._direct_model.eval()
        output = self._direct_model(
            X_all, Y_train,
            only_return_standard_out=True,
            categorical_inds=[[]],  # batch=1, no categorical features after BoFire preprocessing
        )
        # output: [n_test, 1, n_bins] — raw decoder logits; squeeze batch dim
        output = output.squeeze(1)                        # [n_test, n_bins]

        # Move output to bardist's device for mean/variance computation.
        # FullSupportBarDistribution.mean_of_square() does not call .to(logits.device),
        # so we align devices here instead. The grad still flows back through .to().
        bardist_device = self._raw_bardist.borders.device
        output_bd = output.to(bardist_device)

        # bardist.mean/variance apply softmax(logits) internally — pass raw logits
        mean_t = self._raw_bardist.mean(output_bd).to(caller_device)      # [n_test]
        var_t  = self._raw_bardist.variance(output_bd).to(caller_device)  # [n_test]
        return mean_t, var_t

    def _posterior(self, X, posterior_transform=None, observation_noise=False) -> GPyTorchPosterior:
        if isinstance(X, pd.DataFrame):
            # Direct predict path (not from BoTorch acquisition) — no grad needed
            mean, std = self._predict(X)
            std    = np.maximum(std, 1e-6)
            mean_t = torch.from_numpy(mean.flatten()).float()
            cov_t  = torch.diag(torch.from_numpy(std.flatten() ** 2).float())
            mvn    = MultivariateNormal(mean_t, cov_t)
        else:
            if X.dim() == 2:
                # Simple 2D: [n_test, d] — from BoTorch acquisition optimizer
                mean_t, var_t = self._direct_posterior_stats(X)
                std_t = torch.sqrt(var_t.clamp(min=1e-12))
                cov_t = torch.diag(std_t ** 2)
                mvn   = MultivariateNormal(mean_t, cov_t)
            else:
                # Batched: [*batch_shape, q, d]  (BoTorch MC acquisition)
                *batch_shape, q, d = X.shape
                X_flat = X.reshape(-1, d)
                mean_t, var_t = self._direct_posterior_stats(X_flat)
                std_t  = torch.sqrt(var_t.clamp(min=1e-12))
                mean_t = mean_t.reshape(*batch_shape, q)
                std_t  = std_t.reshape(*batch_shape, q)
                cov_t  = torch.diag_embed(std_t ** 2)
                mvn    = MultivariateNormal(mean_t, cov_t)

        posterior = GPyTorchPosterior(distribution=mvn)
        if posterior_transform is not None:
            return posterior_transform(posterior)
        return posterior

    def _dumps(self) -> str:
        if self.model is None:
            raise ValueError("Model has to be fitted before dumping")
        return base64.b64encode(pickle.dumps(self.model)).decode("utf-8")

    def loads(self, data: str):
        self.model = pickle.loads(base64.b64decode(data.encode("utf-8")))


def register_my_surrogate() -> None:
    surrogates.register(TabPFNDataModel, TabPFN)