"""
vep.training.v3.model_registry — v3 model registry with the per-model
class-imbalance strategy applied.

This module is the v3 counterpart to
[vep/models/registry.py](../../models/registry.py:1).  The v3 registry
inherits the v2 model zoo and HP spaces (the v3 fix is in the
*constructor*, not the HPs), but applies the v3 per-model weighting
strategy on top via the :func:`get_model_v3` dispatch.

The v3 per-model strategy table (verbatim from ``plans/v3_class_imbalance.md``
§2 — the AI's report §2):

============== ===================== ================== ===================
Model class    v3 Strategy            Constructor        Fit kwargs
============== ===================== ================== ===================
LR             Cost-Sensitive         class_weight=...  none
SVM-RBF        Cost-Sensitive         class_weight=...  none
SVM-Linear     Cost-Sensitive         class_weight=...  none
Random Forest  Ensemble-Balanced      BalancedRandom... none
LightGBM       Cost-Sensitive         class_weight=...  none
KNN            Pipeline Resampling    imblearn.Pipeline  none
MLP            Pipeline Resampling    imblearn.Pipeline  none
GaussianNB     Pipeline Resampling    imblearn.Pipeline  none
XGBoost        Pipeline Weighting     bare constructor  sample_weight=1/cf
CatBoost       Cost-Sensitive         auto_class_wts... none
============== ===================== ================== ===================

The ``--imbalance`` CLI flag (one of ``none``, ``cost_sensitive``, ``ros``,
``brfc``, ``xgb_inverse``) controls which v3 strategy is applied on top
of the bare model:

* ``none``           — all 10 models unweighted (v1 baseline).
* ``cost_sensitive`` — apply constructor-level class_weight to the
                       models that support it (LR, SVM-RBF, SVM-Linear,
                       LightGBM, CatBoost).  The other 5 models stay
                       unweighted.
* ``ros``            — wrap KNN, MLP, GNB in an imblearn Pipeline with
                       RandomOverSampler.  The other 7 models stay
                       unweighted.
* ``brfc``           — swap RandomForestClassifier for
                       BalancedRandomForestClassifier.  The other 9
                       models stay unweighted.
* ``xgb_inverse``    — pass sample_weight=1/class_freq to XGBoost's fit.
                       The other 9 models stay unweighted.

Version: v3.0.0  (created 2026-06-16; v1 of the v3 subpackage).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

import numpy as np

# ── sklearn imports (always available) ─────────────────────────────────────
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
import lightgbm as lgb

# ── optional: imblearn for the v3 resampling / ensemble strategies ─────────
try:
    from imblearn.ensemble import BalancedRandomForestClassifier
    IMBLEARN_AVAILABLE = True
except ImportError:  # pragma: no cover
    IMBLEARN_AVAILABLE = False
    BalancedRandomForestClassifier = None  # type: ignore[assignment]

# ── optional: xgboost ──────────────────────────────────────────────────────
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:  # pragma: no cover
    XGBOOST_AVAILABLE = False
    xgb = None  # type: ignore[assignment]

# ── optional: catboost (uses the v2 wrapper for sklearn 1.6+ compat) ──────
try:
    from catboost import CatBoostClassifier as _CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:  # pragma: no cover
    CATBOOST_AVAILABLE = False
    _CatBoostClassifier = None  # type: ignore[assignment]

# ── v3 subpackage imports ──────────────────────────────────────────────────
from vep.training.v3.pipelines import (
    IMBLEARN_AVAILABLE as _V3_IMBLEARN_AVAILABLE,
    get_gnb_v3_pipeline,
    get_knn_v3_pipeline,
    get_mlp_v3_pipeline,
)


# =============================================================================
# CatBoost sklearn-1.6+ wrapper (mirrors vep.models.registry.CatBoostClassifier)
# =============================================================================
# We re-implement the wrapper here (instead of importing the v2 one) to keep
# the v3 subpackage 100% self-contained — the v3 path never imports from
# ``vep.models.registry``.  The wrapper is byte-for-byte identical to the
# v2 wrapper at [vep/models/registry.py:48-164](vep/models/registry.py:48).

if CATBOOST_AVAILABLE:
    from sklearn.base import BaseEstimator, ClassifierMixin

    class _V3CatBoostClassifier(BaseEstimator, ClassifierMixin):
        """v3 CatBoost wrapper — mirror of vep.models.registry.CatBoostClassifier.

        Same sklearn-1.6+ compat fix; same ``auto_class_weights`` support
        (the v3 ``cost_sensitive`` strategy passes ``auto_class_weights='Balanced'``).
        """

        def __init__(
            self,
            iterations: int = 100,
            learning_rate: Optional[float] = None,
            depth: int = 4,
            l2_leaf_reg: float = 3.0,
            bagging_temperature: Optional[float] = None,
            random_strength: Optional[float] = None,
            border_count: Optional[int] = None,
            auto_class_weights: Optional[str] = None,
            random_state: int = 42,
            verbose: bool = False,
            thread_count: int = -1,
            od_type: Optional[str] = None,
            od_wait: Optional[int] = None,
        ):
            self.iterations = iterations
            self.learning_rate = learning_rate
            self.depth = depth
            self.l2_leaf_reg = l2_leaf_reg
            self.bagging_temperature = bagging_temperature
            self.random_strength = random_strength
            self.border_count = border_count
            self.auto_class_weights = auto_class_weights
            self.random_state = random_state
            self.verbose = verbose
            self.thread_count = thread_count
            self.od_type = od_type
            self.od_wait = od_wait
            self._model = None

        def _get_catboost_params(self) -> dict:
            params = {
                "iterations": self.iterations,
                "depth": self.depth,
                "l2_leaf_reg": self.l2_leaf_reg,
                "random_seed": self.random_state,
                "verbose": self.verbose,
                "thread_count": self.thread_count,
            }
            if self.learning_rate is not None:
                params["learning_rate"] = self.learning_rate
            if self.bagging_temperature is not None:
                params["bagging_temperature"] = self.bagging_temperature
            if self.random_strength is not None:
                params["random_strength"] = self.random_strength
            if self.border_count is not None:
                params["border_count"] = self.border_count
            if self.auto_class_weights is not None:
                params["auto_class_weights"] = self.auto_class_weights
            if self.od_type is not None:
                params["od_type"] = self.od_type
            if self.od_wait is not None:
                params["od_wait"] = self.od_wait
            return params

        def fit(self, X, y, **kwargs):
            self._model = _CatBoostClassifier(**self._get_catboost_params())
            self._model.fit(X, y, **kwargs)
            return self

        def predict(self, X, **kwargs):
            return self._model.predict(X, **kwargs).ravel()

        def predict_proba(self, X, **kwargs):
            return self._model.predict_proba(X, **kwargs)

        @property
        def classes_(self):
            if self._model is None:
                raise AttributeError("Model not fitted yet.")
            return self._model.classes_

        def get_params(self, deep: bool = True) -> dict:
            return {
                "iterations": self.iterations,
                "learning_rate": self.learning_rate,
                "depth": self.depth,
                "l2_leaf_reg": self.l2_leaf_reg,
                "bagging_temperature": self.bagging_temperature,
                "random_strength": self.random_strength,
                "border_count": self.border_count,
                "auto_class_weights": self.auto_class_weights,
                "random_state": self.random_state,
                "verbose": self.verbose,
                "thread_count": self.thread_count,
                "od_type": self.od_type,
                "od_wait": self.od_wait,
            }

        def set_params(self, **params):
            for key, value in params.items():
                if hasattr(self, key):
                    setattr(self, key, value)
                else:
                    raise ValueError(f"Unknown parameter: {key}")
            return self


# =============================================================================
# ModelConfigV3
# =============================================================================

@dataclass
class ModelConfigV3:
    """v3 model configuration.

    Mirrors the v2 :class:`vep.models.registry.ModelConfig` (see
    [vep/models/registry.py:224-238](vep/models/registry.py:224)) with
    two v3-specific extensions:

    * ``v3_strategies``: a list of v3 imbalance strategies this model
      participates in (one of the v3 CLI enum values).  See
      :data:`V3_STRATEGY_PARTICIPATION` for the full mapping.
    * ``factory_v3``: an optional factory callable that takes
      ``(**params, imbalance_strategy)`` and returns the v3-configured
      model.  When set, :func:`get_model_v3` calls this factory instead
      of the default ``model_class(**params)`` constructor.  Used by
      KNN / MLP / GNB (imblearn Pipeline) and RF (BRFC under
      ``--imbalance brfc``).
    """
    name: str
    display_name: str
    model_class: type
    default_params: dict = field(default_factory=dict)
    requires_scaling: bool = True
    n_jobs_param: Optional[str] = "n_jobs"
    # v3-specific fields
    v3_strategies: tuple = ()  # tuple of v3 strategy names this model participates in
    factory_v3: Optional[Callable[..., Any]] = None  # v3 factory: (**params, imbalance_strategy) -> model


# =============================================================================
# v3 strategy participation map
# =============================================================================
# For each v3 CLI imbalance strategy, which models are "active" (i.e.
# receive the v3 weighting treatment).  Inactive models stay unweighted
# under that strategy.
#
# This mirrors the v3 dispatch table in ``plans/v3_class_imbalance.md`` §4.1.

V3_STRATEGY_PARTICIPATION: Dict[str, Dict[str, Any]] = {
    # ── none: no model receives v3 weighting ──
    "none": {},

    # ── cost_sensitive: constructor-level class_weight for the 5 models
    #    that support it natively; the other 5 stay unweighted ──
    "cost_sensitive": {
        "logistic_regression":  {"class_weight": "balanced"},
        "svm_rbf":              {"class_weight": "balanced"},
        "svm_linear":           {"class_weight": "balanced"},
        "lightgbm":             {"class_weight": "balanced"},
        "catboost":             {"auto_class_weights": "Balanced"},
        # RF, XGBoost, KNN, MLP, GNB stay unweighted.
    },

    # ── ros: imblearn Pipeline with RandomOverSampler for KNN/MLP/GNB;
    #    the other 7 stay unweighted (bare classifier, no class_weight) ──
    "ros": {
        "knn":          "use_pipeline",
        "mlp":          "use_pipeline",
        "gaussian_nb":  "use_pipeline",
        # All other 7 stay unweighted.
    },

    # ── brfc: BalancedRandomForestClassifier for RF; the other 9 stay
    #    unweighted (NOTE: the bare RandomForestClassifier is used here,
    #    not BRFC — see the plan §4.1) ──
    "brfc": {
        "random_forest": "use_brfc",
        # All other 9 stay unweighted.
    },

    # ── xgb_inverse: sample_weight=1/class_freq passed to XGBoost's fit
    #    (the constructor is unweighted); the other 9 stay unweighted ──
    "xgb_inverse": {
        "xgboost": "use_sample_weight",
        # All other 9 stay unweighted.
    },
}

# The set of all valid v3 CLI imbalance strategies.
V3_IMBALANCE_STRATEGIES: tuple = (
    "none",
    "cost_sensitive",
    "ros",
    "brfc",
    "xgb_inverse",
)


def get_v3_param_override(imbalance_strategy: str, model_name: str) -> Optional[Dict[str, Any]]:
    """Return the per-model v3 constructor param override for a given strategy.

    Returns
    -------
    dict or None
        * ``None`` if the model is inactive under this strategy (the
          bare ``default_params`` are used).
        * A dict of constructor param overrides if the model is active
          (the dict is merged into ``default_params`` before
          constructing the model).  For ``ros`` and ``brfc``, the
          return value is a *signal string* (e.g. ``"use_pipeline"``,
          ``"use_brfc"``) that :func:`get_model_v3` interprets by
          switching the factory.
    """
    if imbalance_strategy not in V3_STRATEGY_PARTICIPATION:
        raise ValueError(
            f"Unknown v3 imbalance strategy: {imbalance_strategy!r}. "
            f"Valid: {V3_IMBALANCE_STRATEGIES}"
        )
    return V3_STRATEGY_PARTICIPATION[imbalance_strategy].get(model_name, None)


# =============================================================================
# Per-model v3 factory overrides
# =============================================================================
# Some v3 strategies require a different *factory* (not just a param
# override): KNN/MLP/GNB need an imblearn Pipeline under ``--imbalance
# ros``; RF needs BalancedRandomForestClassifier under ``--imbalance
# brfc``.  These factories are the bridge between the v3 strategy
# dispatch and the v3 model registry.

def _knn_factory_v3(**params) -> Any:
    """v3 KNN factory: bare KNeighborsClassifier (cost_sensitive) or imblearn Pipeline (ros)."""
    imbalance_strategy = params.pop("imbalance_strategy", "none")
    knn_params = {
        "n_neighbors": params.get("n_neighbors", 5),
        "weights": params.get("weights", "distance"),
        "metric": params.get("metric", "minkowski"),
        "n_jobs": params.get("n_jobs", -1),
    }
    if imbalance_strategy == "ros":
        # KNN/MLP/GNB get the imblearn Pipeline under ``ros``.
        return get_knn_v3_pipeline(
            seed=params.get("random_state", 42),
            n_neighbors=knn_params["n_neighbors"],
            weights=knn_params["weights"],
            metric=knn_params["metric"],
        )
    # cost_sensitive / none: bare KNN (unweighted, since KNN has no class_weight).
    return KNeighborsClassifier(**knn_params)


def _mlp_factory_v3(**params) -> Any:
    """v3 MLP factory: bare MLPClassifier (cost_sensitive) or imblearn Pipeline (ros)."""
    imbalance_strategy = params.pop("imbalance_strategy", "none")
    mlp_params = {
        "hidden_layer_sizes": params.get("hidden_layer_sizes", (16,)),
        "activation": params.get("activation", "relu"),
        "solver": params.get("solver", "adam"),
        "alpha": params.get("alpha", 1e-3),
        "learning_rate_init": params.get("learning_rate_init", 1e-3),
        "batch_size": params.get("batch_size", 32),
        "max_iter": params.get("max_iter", 500),
        "early_stopping": params.get("early_stopping", True),
        "validation_fraction": params.get("validation_fraction", 0.1),
        "random_state": params.get("random_state", 42),
    }
    if imbalance_strategy == "ros":
        return get_mlp_v3_pipeline(
            seed=mlp_params["random_state"],
            hidden_layer_sizes=mlp_params["hidden_layer_sizes"],
            activation=mlp_params["activation"],
            alpha=mlp_params["alpha"],
            learning_rate_init=mlp_params["learning_rate_init"],
            batch_size=mlp_params["batch_size"],
            max_iter=mlp_params["max_iter"],
            validation_fraction=mlp_params["validation_fraction"],
        )
    return MLPClassifier(**mlp_params)


def _gnb_factory_v3(**params) -> Any:
    """v3 GNB factory: bare GaussianNB (cost_sensitive) or imblearn Pipeline (ros)."""
    imbalance_strategy = params.pop("imbalance_strategy", "none")
    gnb_params = {"var_smoothing": params.get("var_smoothing", 1e-9)}
    if imbalance_strategy == "ros":
        return get_gnb_v3_pipeline(
            seed=params.get("random_state", 42),
            var_smoothing=gnb_params["var_smoothing"],
        )
    return GaussianNB(**gnb_params)


def _rf_factory_v3(**params) -> Any:
    """v3 RF factory: bare RandomForestClassifier (cost_sensitive) or BRFC (brfc)."""
    imbalance_strategy = params.pop("imbalance_strategy", "none")
    rf_params = {
        "n_estimators": params.get("n_estimators", 100),
        "random_state": params.get("random_state", 42),
        "n_jobs": params.get("n_jobs", -1),
    }
    if imbalance_strategy == "brfc":
        if not IMBLEARN_AVAILABLE:
            raise ImportError(
                "imblearn is not installed; the v3 'brfc' strategy requires it. "
                "Install with:  pip install imbalanced-learn"
            )
        return BalancedRandomForestClassifier(
            n_estimators=rf_params["n_estimators"],
            random_state=rf_params["random_state"],
            n_jobs=rf_params["n_jobs"],
        )
    return RandomForestClassifier(**rf_params)


# =============================================================================
# AVAILABLE_MODELS_V3
# =============================================================================
# The 10-model v3 zoo, mirroring v2's AVAILABLE_MODELS but with v3 defaults
# (unweighted, no class_weight) so the v3 path is unweighted by default
# and the CLI ``--imbalance`` flag applies the right weighting on top.

AVAILABLE_MODELS_V3: Dict[str, ModelConfigV3] = {
    "logistic_regression": ModelConfigV3(
        name="logistic_regression",
        display_name="Logistic Regression (v3)",
        model_class=LogisticRegression,
        default_params={
            "max_iter": 1000,
            "random_state": 42,
            "n_jobs": -1,
        },
        requires_scaling=True,
        n_jobs_param="n_jobs",
        # v3: participates in ``cost_sensitive`` (the CLI flag adds class_weight).
        v3_strategies=("cost_sensitive", "none"),
    ),
    "svm_rbf": ModelConfigV3(
        name="svm_rbf",
        display_name="SVM (RBF) (v3)",
        model_class=SVC,
        default_params={
            "kernel": "rbf",
            "random_state": 42,
            "probability": False,
            "max_iter": 5000,
        },
        requires_scaling=True,
        n_jobs_param=None,  # SVC has no n_jobs
        v3_strategies=("cost_sensitive", "none"),
    ),
    "svm_linear": ModelConfigV3(
        name="svm_linear",
        display_name="SVM (Linear) (v3)",
        model_class=SVC,
        default_params={
            "kernel": "linear",
            "random_state": 42,
            "probability": False,
            "max_iter": 5000,
        },
        requires_scaling=True,
        n_jobs_param=None,
        v3_strategies=("cost_sensitive", "none"),
    ),
    "random_forest": ModelConfigV3(
        name="random_forest",
        display_name="Random Forest (v3)",
        model_class=RandomForestClassifier,
        default_params={
            "n_estimators": 100,
            "random_state": 42,
            "n_jobs": -1,
        },
        requires_scaling=False,
        n_jobs_param="n_jobs",
        # v3: participates in ``brfc`` (swaps in BalancedRandomForestClassifier).
        v3_strategies=("brfc", "none"),
        factory_v3=_rf_factory_v3,
    ),
    "lightgbm": ModelConfigV3(
        name="lightgbm",
        display_name="LightGBM (v3)",
        model_class=lgb.LGBMClassifier,
        default_params={
            "n_estimators": 100,
            "random_state": 42,
            "verbose": -1,
            "n_jobs": -1,
        },
        requires_scaling=False,
        n_jobs_param="n_jobs",
        v3_strategies=("cost_sensitive", "none"),
    ),
    "knn": ModelConfigV3(
        name="knn",
        display_name="KNN (v3)",
        model_class=KNeighborsClassifier,
        default_params={
            "n_neighbors": 5,
            "weights": "distance",
            "n_jobs": -1,
        },
        requires_scaling=True,
        n_jobs_param="n_jobs",
        # v3: KNN's factory returns the imblearn Pipeline under ``ros``
        # and the bare classifier under all other strategies.  The bare
        # classifier is the v3 default (KNN has no class_weight).
        v3_strategies=("ros", "none"),
        factory_v3=_knn_factory_v3,
    ),
    "mlp": ModelConfigV3(
        name="mlp",
        display_name="MLP (v3)",
        model_class=MLPClassifier,
        default_params={
            "hidden_layer_sizes": (16,),
            "activation": "relu",
            "solver": "adam",
            "alpha": 1e-3,
            "learning_rate_init": 1e-3,
            "batch_size": 32,
            "max_iter": 500,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "random_state": 42,
        },
        requires_scaling=True,
        n_jobs_param=None,  # MLPClassifier has no n_jobs
        # v3: MLP's factory returns the imblearn Pipeline under ``ros``
        # and the bare classifier under all other strategies.  The bare
        # classifier is the v3 default (MLP has no class_weight in the
        # v3 constructor; the v3 ROS path is the explicit weighting).
        v3_strategies=("ros", "none"),
        factory_v3=_mlp_factory_v3,
    ),
    "gaussian_nb": ModelConfigV3(
        name="gaussian_nb",
        display_name="GaussianNB (v3)",
        model_class=GaussianNB,
        default_params={"var_smoothing": 1e-9},
        requires_scaling=False,
        n_jobs_param=None,
        # v3: GNB's factory returns the imblearn Pipeline under ``ros``
        # and the bare classifier under all other strategies.
        v3_strategies=("ros", "none"),
        factory_v3=_gnb_factory_v3,
    ),
}

# Conditionally add XGBoost
if XGBOOST_AVAILABLE:
    AVAILABLE_MODELS_V3["xgboost"] = ModelConfigV3(
        name="xgboost",
        display_name="XGBoost (v3)",
        model_class=xgb.XGBClassifier,
        default_params={
            "n_estimators": 100,
            "eval_metric": "mlogloss",
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": 0,
        },
        requires_scaling=False,
        n_jobs_param="n_jobs",
        # v3: XGBoost participates in ``xgb_inverse`` (sample_weight=1/cf
        # passed to fit) and ``none``.  The constructor is unweighted
        # under both strategies; the v3 dispatch is at the fit-kwarg level.
        v3_strategies=("xgb_inverse", "none"),
    )

# Conditionally add CatBoost
if CATBOOST_AVAILABLE:
    AVAILABLE_MODELS_V3["catboost"] = ModelConfigV3(
        name="catboost",
        display_name="CatBoost (v3)",
        model_class=_V3CatBoostClassifier,
        default_params={
            "iterations": 100,
            "random_state": 42,
            "verbose": False,
            "thread_count": -1,
        },
        requires_scaling=False,
        n_jobs_param="thread_count",
        # v3: CatBoost participates in ``cost_sensitive`` (the CLI flag
        # adds auto_class_weights='Balanced').  Note: under ``none`` the
        # v3 default is auto_class_weights=None (unweighted), which is
        # different from the v2 default (auto_class_weights='Balanced').
        v3_strategies=("cost_sensitive", "none"),
    )


# =============================================================================
# get_model_v3
# =============================================================================

def get_model_v3(
    name: str,
    params: Optional[dict] = None,
    random_state: Optional[int] = None,
    n_jobs: int = -1,
    imbalance_strategy: str = "none",
) -> Any:
    """Get a v3 model instance with the v3 imbalance strategy applied.

    Parameters
    ----------
    name : str
        Model name (e.g. ``"logistic_regression"``).
    params : dict, optional
        Override default HPs (the Optuna-suggested HPs from
        :func:`get_hyperparameter_space_v3`).
    random_state : int, optional
        Random seed (overrides default).
    n_jobs : int, default -1
        Number of parallel jobs (used by the inner model, not the
        cross-validation loop).
    imbalance_strategy : str, default "none"
        One of the v3 CLI enum values: ``"none"``, ``"cost_sensitive"``,
        ``"ros"``, ``"brfc"``, ``"xgb_inverse"``.

    Returns
    -------
    model
        A fresh (unfit) estimator with the v3 imbalance strategy applied
        (via constructor params, factory swap, or fit-kwarg signal —
        see :data:`V3_STRATEGY_PARTICIPATION`).

    Raises
    ------
    ValueError
        If ``name`` is not in :data:`AVAILABLE_MODELS_V3`, or if
        ``imbalance_strategy`` is not a valid v3 strategy.
    """
    if name not in AVAILABLE_MODELS_V3:
        raise ValueError(
            f"Unknown v3 model: {name!r}. "
            f"Available: {list(AVAILABLE_MODELS_V3.keys())}"
        )
    if imbalance_strategy not in V3_IMBALANCE_STRATEGIES:
        raise ValueError(
            f"Unknown v3 imbalance strategy: {imbalance_strategy!r}. "
            f"Valid: {V3_IMBALANCE_STRATEGIES}"
        )

    config = AVAILABLE_MODELS_V3[name]

    # Start with the v3 default constructor params.
    model_params: dict = dict(config.default_params)

    # Apply the user-provided HP overrides.
    if params:
        model_params.update(params)

    # Apply the v3 imbalance strategy.
    override = get_v3_param_override(imbalance_strategy, name)
    if override is not None and not isinstance(override, str):
        # It's a dict of constructor param overrides.
        model_params.update(override)

    # Apply the random_state and n_jobs.
    if random_state is not None and "random_state" in model_params:
        model_params["random_state"] = random_state
    if config.n_jobs_param and config.n_jobs_param in model_params:
        model_params[config.n_jobs_param] = n_jobs

    # The v3 factory path is used for KNN, MLP, GNB (all use ``ros``)
    # and RF (uses ``brfc``).  The factory takes the imbalance_strategy
    # signal and returns either the imblearn Pipeline or the bare
    # classifier.
    if config.factory_v3 is not None:
        return config.factory_v3(imbalance_strategy=imbalance_strategy, **model_params)

    # The default path: bare constructor.
    return config.model_class(**model_params)


def get_v3_fit_kwargs_fn(name: str, imbalance_strategy: str) -> Optional[Callable]:
    """Return the v3 fit-kwargs function for a given (model, strategy) pair.

    Only the ``xgb_inverse`` strategy on XGBoost has a non-None return
    value: the returned function builds ``sample_weight=1/class_freq``
    on the per-fold training ``y`` and returns the dict to splat into
    ``XGBClassifier.fit(...)``.  All other (model, strategy) pairs
    return None (no extra fit kwargs; the model is already configured
    via the constructor or the imblearn Pipeline).

    Returns
    -------
    callable or None
        ``None`` if no extra fit kwargs are needed.  Otherwise a
        ``(X, y) -> dict`` callable that returns the fit-kwargs dict.
    """
    if name == "xgboost" and imbalance_strategy == "xgb_inverse":
        from vep.training.v3.sample_weights import make_xgb_fit_kwargs_v3
        return lambda X, y: make_xgb_fit_kwargs_v3(y)
    return None


# =============================================================================
# Hyperparameter spaces
# =============================================================================
# The v3 HP spaces are *identical* to the v2 HP spaces (the v3 fix is
# in the *constructor*, not the HPs).  We re-implement them here (instead
# of importing from ``vep.models.registry``) to keep the v3 subpackage
# 100% self-contained.

def _classify_dim(encoding: str, n_features: Optional[int] = None) -> str:
    """Classify dimensionality into 'low', 'medium', or 'high'."""
    if n_features is not None:
        if n_features >= 100:
            return "high"
        elif n_features >= 20:
            return "medium"
        return "low"
    if encoding in ("fullseq", "full_sequence"):
        return "high"
    if encoding == "onehot":
        return "medium"
    return "low"


def _hp_logistic_regression_v3(trial, dim: str) -> dict:
    """v3 LR HP space — identical to v2's at
    [vep/models/registry.py:546-568](vep/models/registry.py:546)."""
    c_max = 1.0 if dim == "high" else 100.0
    return {
        "C": trial.suggest_float("C", 1e-4, c_max, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        "solver": "saga",
        "max_iter": trial.suggest_int("max_iter", 500, 2000),
    }


def _hp_svm_rbf_v3(trial, dim: str) -> dict:
    """v3 SVM-RBF HP space — identical to v2's."""
    gamma_type = trial.suggest_categorical("gamma_type", ["scale", "auto", "float"])
    c_max = 10.0 if dim == "high" else 5e3
    params = {
        "C": trial.suggest_float("C", 1e-4, c_max, log=True),
        "kernel": "rbf",
        "max_iter": trial.suggest_int("max_iter", 5000, 20000),
    }
    if gamma_type == "float":
        params["gamma"] = trial.suggest_float("gamma", 1e-5, 1, log=True)
    else:
        params["gamma"] = gamma_type
    return params


def _hp_svm_linear_v3(trial, dim: str) -> dict:
    """v3 SVM-Linear HP space — identical to v2's."""
    c_max = 1.0 if dim == "high" else 1e3
    return {
        "C": trial.suggest_float("C", 1e-4, c_max, log=True),
        "kernel": "linear",
        "max_iter": trial.suggest_int("max_iter", 5000, 20000),
    }


def _hp_random_forest_v3(trial, dim: str) -> dict:
    """v3 RF HP space — identical to v2's.

    NOTE: under ``--imbalance brfc``, the v3 factory swaps in
    BalancedRandomForestClassifier; BalancedRandomForestClassifier
    accepts the same ``n_estimators`` and (most of) the other RF HPs.
    The v3 RF HP space is identical regardless of the v3 imbalance
    strategy.
    """
    depth_max = 4 if dim == "high" else 5
    leaf_min = 0.10 if dim == "high" else 0.05
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 500),
        "max_depth": trial.suggest_int("max_depth", 2, depth_max),
        "min_samples_split": trial.suggest_float("min_samples_split", 0.05, 0.2),
        "min_samples_leaf": trial.suggest_float("min_samples_leaf", leaf_min, 0.20),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
    }


def _hp_lightgbm_v3(trial, dim: str) -> dict:
    """v3 LightGBM HP space — identical to v2's (with class_weight dropped)."""
    leaves_max = 10 if dim == "high" else 15
    child_max = 10 if dim == "high" else 20
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "num_leaves": trial.suggest_int("num_leaves", 3, leaves_max),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 2, child_max),
        "subsample": trial.suggest_float("subsample", 0.5, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 1, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-5, 1, log=True),
        "early_stopping": trial.suggest_categorical("early_stopping", [True, False]),
    }


def _hp_knn_v3(trial, dim: str) -> dict:
    """v3 KNN HP space — identical to v2's."""
    n_max = 9 if dim == "high" else 11
    return {
        "n_neighbors": trial.suggest_int("n_neighbors", 3, n_max),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "metric": trial.suggest_categorical("metric", ["euclidean", "manhattan", "minkowski"]),
    }


def _hp_xgboost_v3(trial, dim: str) -> dict:
    """v3 XGBoost HP space — identical to v2's (without class_weight)."""
    depth_max = 5 if dim == "high" else 5
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 1, depth_max),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.5, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 1, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-5, 1, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 5),
        "gamma": trial.suggest_float("gamma", 1e-5, 1, log=True),
        "eval_metric": "mlogloss",
        "verbosity": 0,
        "early_stopping": trial.suggest_categorical("early_stopping", [True, False]),
    }


def _hp_catboost_v3(trial, dim: str) -> dict:
    """v3 CatBoost HP space — identical to v2's (without auto_class_weights)."""
    max_depth = 4 if dim == "high" else 6
    max_border = 64 if dim == "high" else 128
    early_stopping = trial.suggest_categorical("early_stopping", [True, False])
    params = {
        "iterations": trial.suggest_int("iterations", 50, 300),
        "depth": trial.suggest_int("depth", 1, max_depth),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.5, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-5, 10, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
        "random_strength": trial.suggest_float("random_strength", 1e-5, 10, log=True),
        "border_count": trial.suggest_int("border_count", 32, max_border),
        "early_stopping": early_stopping,
    }
    if early_stopping:
        # CatBoost uses od_type="Iter" and od_wait in the constructor,
        # not early_stopping_rounds in .fit().
        params["od_type"] = "Iter"
        params["od_wait"] = 50
    return params


def _hp_mlp_v3(trial, dim: str) -> dict:
    """v3 MLP HP space — identical to v2's."""
    n_units_max = 10 if dim == "high" else 16
    alpha_max = 10.0 if dim == "high" else 1.0
    return {
        "hidden_layer_sizes": (trial.suggest_int("n_units", 2, n_units_max),),
        "activation": trial.suggest_categorical("activation", ["relu", "tanh"]),
        "solver": "adam",
        "alpha": trial.suggest_float("alpha", 1e-3, alpha_max, log=True),
        "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32]),
        "max_iter": trial.suggest_int("max_iter", 200, 500),
        "early_stopping": trial.suggest_categorical("early_stopping", [True, False]),
        "validation_fraction": 0.1,  # keep fixed, only relevant when early_stopping=True
    }


def _hp_gaussian_nb_v3(trial, dim: str) -> dict:
    """v3 GNB HP space — identical to v2's."""
    return {
        "var_smoothing": trial.suggest_float("var_smoothing", 1e-12, 1e-4, log=True),
    }


_V3_HP_DISPATCH = {
    "logistic_regression":  _hp_logistic_regression_v3,
    "svm_rbf":              _hp_svm_rbf_v3,
    "svm_linear":           _hp_svm_linear_v3,
    "random_forest":        _hp_random_forest_v3,
    "lightgbm":             _hp_lightgbm_v3,
    "knn":                  _hp_knn_v3,
    "xgboost":              _hp_xgboost_v3,
    "catboost":             _hp_catboost_v3,
    "mlp":                  _hp_mlp_v3,
    "gaussian_nb":          _hp_gaussian_nb_v3,
}


def get_hyperparameter_space_v3(
    name: str,
    trial,
    encoding: str = "ordinal",
    n_features: Optional[int] = None,
) -> dict:
    """Get hyperparameter suggestions for the v3 Optuna optimisation.

    The v3 HP space is *identical* to the v2 HP space
    (see [vep/models/registry.py:491-543](vep/models/registry.py:491))
    — the v3 fix is in the *constructor*, not the HPs.  We re-implement
    the HP spaces here to keep the v3 subpackage 100% self-contained.

    Parameters
    ----------
    name : str
        Model name (must be in :data:`AVAILABLE_MODELS_V3`).
    trial : optuna.Trial
        Optuna trial object.
    encoding : str, default "ordinal"
        Encoding type (affects HP ranges — same as v2).
    n_features : int, optional
        Number of features (affects some HP ranges — same as v2).

    Returns
    -------
    dict
        Suggested HPs for the model.
    """
    if name not in _V3_HP_DISPATCH:
        raise ValueError(f"No v3 hyperparameter space defined for: {name!r}")
    dim = _classify_dim(encoding, n_features)
    return _V3_HP_DISPATCH[name](trial, dim)
