"""
Training: the protocol the study reports.

Nested cross-validation with grouping by sequence position, the per-model
class-imbalance strategy, the model registry, the species-transfer and ablation
orchestrators, and the per-fold sample weights.

Public surface:

* :data:`AVAILABLE_MODELS` — the ten model configurations, each with its
  class-imbalance strategy already applied.
* :data:`IMBALANCE_STRATEGIES` — the imbalance strategies in use.
* :data:`STRATEGY_PARTICIPATION` — which constructor overrides each strategy
  requires.
* :func:`get_model`, :func:`get_hyperparameter_space`,
  :func:`get_fit_kwargs_fn`, :func:`get_param_override` — per-model dispatch.
* :func:`inverse_freq_weights`, :func:`make_xgb_fit_kwargs` — per-fold
  inverse-frequency weights (XGBoost).
* :func:`get_knn_pipeline`, :func:`get_mlp_pipeline`,
  :func:`get_gnb_pipeline` — resampling pipelines for the k-NN, MLP and naive
  Bayes models.
* :func:`nested_cv`, :func:`species_transfer_cv` — the two cross-validation
  schemes.
* :func:`run_ablation`, :func:`run_species_transfer_comparison` — the
  orchestrators behind ``scripts/experiments/run_*.py``.
"""

from __future__ import annotations

# Version recorded in each run's summary.json.
PROTOCOL_VERSION: str = "1.0.0"

# sample_weights
from vep.training.sample_weights import (
    inverse_freq_weights,
    make_xgb_fit_kwargs,
)

# pipelines
from vep.training.pipelines import (
    IMBLEARN_AVAILABLE,
    get_gnb_pipeline,
    get_knn_pipeline,
    get_mlp_pipeline,
)

# model_registry
from vep.training.model_registry import (
    AVAILABLE_MODELS,
    IMBALANCE_STRATEGIES,
    STRATEGY_PARTICIPATION,
    ModelConfig,
    get_fit_kwargs_fn,
    get_hyperparameter_space,
    get_model,
    get_param_override,
)

# cross_validation
from vep.training.cross_validation import (
    nested_cv,
    species_transfer_cv,
)

# runner
from vep.training.runner import (
    run_ablation,
    run_species_transfer_comparison,
)


__all__ = [
    "PROTOCOL_VERSION",
    "IMBLEARN_AVAILABLE",
    "AVAILABLE_MODELS",
    "ModelConfig",
    "IMBALANCE_STRATEGIES",
    "STRATEGY_PARTICIPATION",
    "get_model",
    "get_hyperparameter_space",
    "get_fit_kwargs_fn",
    "get_param_override",
    "inverse_freq_weights",
    "make_xgb_fit_kwargs",
    "get_knn_pipeline",
    "get_mlp_pipeline",
    "get_gnb_pipeline",
    "nested_cv",
    "species_transfer_cv",
    "run_ablation",
    "run_species_transfer_comparison",
]
