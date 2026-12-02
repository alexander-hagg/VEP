"""
vep.training.v3 — v3 class-imbalance strategy subpackage.

This subpackage is the v3 implementation of the per-model class-imbalance
strategy recommended by the AI's report on the v2 inverse-strategy bugs
(see ``plans/v3_class_imbalance.md`` §1 for the bug list and §2 for the
per-model v3 strategy table).  The v3 subpackage is **completely
separate** from the v1/v2 code in ``vep/models/registry.py``,
``vep/training/cross_validation.py``, and ``vep/training/runner.py`` —
those files are 100% untouched, and the v3 subpackage is the only
place where the per-model v3 strategies are wired up.

Public surface (re-exported below):

* :data:`AVAILABLE_MODELS_V3` — dict of 10 model configs with the v3 per-model
  class-imbalance strategy already applied.
* :data:`V3_IMBALANCE_STRATEGIES` — tuple of the 5 v3 imbalance strategy names.
* :data:`V3_STRATEGY_PARTICIPATION` — dict mapping each v3 strategy to the
  per-model constructor overrides.
* :func:`get_model_v3` — instantiate a v3 model by name.
* :func:`get_hyperparameter_space_v3` — Optuna HP space for a v3 model
  (identical to the v2 HP spaces; the v3 fix is in the constructor, not
  the HPs).
* :func:`get_v3_fit_kwargs_fn` — per-model fit-kwargs dispatch (only XGBoost
  under ``xgb_inverse`` has a non-None return).
* :func:`get_v3_param_override` — per-model constructor param override
  dispatch.
* :func:`inverse_freq_weights_v3`, :func:`make_xgb_fit_kwargs_v3` —
  per-fold inverse-frequency weights (XGBoost only).
* :func:`get_knn_v3_pipeline`, :func:`get_mlp_v3_pipeline`,
  :func:`get_gnb_v3_pipeline` — ``imblearn.pipeline.Pipeline`` factories
  for the v3 resampling path.
* :func:`species_transfer_cv_v3` — species-transfer CV with the v3 per-model
  weighting.
* :func:`nested_cv_v3` — generic nested CV with the v3 per-model weighting.
* :func:`run_ablation_v3`, :func:`run_species_transfer_comparison_v3` —
  high-level orchestrators used by ``scripts/experiments/run_*_v3.py``.

The v3 subpackage version is :data:`V3_VERSION` (``"v3.0.0"``).
"""

from __future__ import annotations

from typing import Any

# Subpackage version.  Bump this when changing the v3 strategy in a
# backwards-incompatible way (e.g. swapping RandomOverSampler for SMOTENC,
# or removing a model from AVAILABLE_MODELS_V3).
V3_VERSION: str = "v3.0.0"


# sample_weights
from vep.training.v3.sample_weights import (
    inverse_freq_weights_v3,
    make_xgb_fit_kwargs_v3,
)

# pipelines
from vep.training.v3.pipelines import (
    IMBLEARN_AVAILABLE,
    get_gnb_v3_pipeline,
    get_knn_v3_pipeline,
    get_mlp_v3_pipeline,
)

# model_registry
from vep.training.v3.model_registry import (
    AVAILABLE_MODELS_V3,
    ModelConfigV3,
    V3_IMBALANCE_STRATEGIES,
    V3_STRATEGY_PARTICIPATION,
    get_hyperparameter_space_v3,
    get_model_v3,
    get_v3_fit_kwargs_fn,
    get_v3_param_override,
)

# cross_validation
from vep.training.v3.cross_validation import (
    nested_cv_v3,
    species_transfer_cv_v3,
)

# runner
from vep.training.v3.runner import (
    run_ablation_v3,
    run_species_transfer_comparison_v3,
)


__all__ = [
    "V3_VERSION",
    "IMBLEARN_AVAILABLE",
    "AVAILABLE_MODELS_V3",
    "ModelConfigV3",
    "V3_IMBALANCE_STRATEGIES",
    "V3_STRATEGY_PARTICIPATION",
    "get_model_v3",
    "get_hyperparameter_space_v3",
    "get_v3_fit_kwargs_fn",
    "get_v3_param_override",
    "inverse_freq_weights_v3",
    "make_xgb_fit_kwargs_v3",
    "get_knn_v3_pipeline",
    "get_mlp_v3_pipeline",
    "get_gnb_v3_pipeline",
    "nested_cv_v3",
    "species_transfer_cv_v3",
    "run_ablation_v3",
    "run_species_transfer_comparison_v3",
]
