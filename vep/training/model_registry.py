"""
vep.training.model_registry — the model zoo and its class-imbalance strategies.

Ten classifiers, each paired with the imbalance strategy its ``fit`` interface
can actually apply:

============== ===================== ================== ===================
Model class    Strategy              Constructor        Fit kwargs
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

The ``--imbalance`` flag (one of ``none``, ``cost_sensitive``, ``ros``,
``brfc``, ``xgb_inverse``) selects which strategy is applied on top of the
bare estimator:

* ``none``           — no model is weighted.
* ``cost_sensitive`` — constructor-level class_weight for the five models
                       that support it; the other five stay unweighted.
* ``ros``            — KNN, MLP and GaussianNB wrapped in an imblearn
                       Pipeline with RandomOverSampler; the other seven stay
                       unweighted.
* ``brfc``           — RandomForestClassifier replaced by
                       BalancedRandomForestClassifier; the other nine stay
                       unweighted.
* ``xgb_inverse``    — ``sample_weight=1/class_freq`` passed to XGBoost's
                       ``fit``; the other nine stay unweighted.

No model receives two mechanisms at once: :data:`STRATEGY_PARTICIPATION`
records which strategies each model takes part in, and the tests assert that
the constructor override and the fit kwargs never both act.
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

# ── optional: imblearn for the resampling / ensemble strategies ─────────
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

# ── optional: catboost (wrapped below for sklearn 1.6+ compatibility) ───
try:
    from catboost import CatBoostClassifier as _CatBoostBase
    CATBOOST_AVAILABLE = True
except ImportError:  # pragma: no cover
    CATBOOST_AVAILABLE = False
    _CatBoostBase = None  # type: ignore[assignment]

# ── subpackage imports ──────────────────────────────────────────────────
from vep.training.pipelines import (
    IMBLEARN_AVAILABLE as IMBLEARN_AVAILABLE,
    get_gnb_pipeline,
    get_knn_pipeline,
    get_mlp_pipeline,
)


# =============================================================================
# CatBoost sklearn-1.6+ wrapper
# =============================================================================
# CatBoost's own sklearn interface does not accept ``random_state`` in the
# versions used here; this wrapper maps the scikit-learn conventions onto the
# native ``random_seed`` argument and exposes ``classes_``/``predict_proba``
# like any other classifier in the registry.

if CATBOOST_AVAILABLE:
    from sklearn.base import BaseEstimator, ClassifierMixin

    class _CatBoostClassifier(BaseEstimator, ClassifierMixin):
        """Scikit-learn compatible CatBoost classifier.

        Adapts the constructor arguments (``random_state`` → ``random_seed``)
        and supports ``auto_class_weights='Balanced'`` for the
        ``cost_sensitive`` strategy.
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
            self._model = _CatBoostBase(**self._get_catboost_params())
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
# ModelConfig
# =============================================================================

@dataclass
class ModelConfig:
    """One model's configuration.

    :class:`ModelConfig` pairs a scikit-learn compatible estimator with the
    class-imbalance strategy it participates in and, where the strategy needs
    it, a constructor factory:

    * ``strategies``: the imbalance strategies this model participates in
      (values from ``--imbalance``). See :data:`STRATEGY_PARTICIPATION` for the
      full mapping.
    * ``factory``: an optional callable taking
      ``(**params, imbalance_strategy)`` and returning the configured model.
      When set, :func:`get_model` calls it instead of the default
      ``model_class(**params)`` constructor. Used by KNN, MLP and GaussianNB
      (imblearn Pipeline) and by RandomForest (BRFC under
      ``--imbalance brfc``).
    """
    name: str
    display_name: str
    model_class: type
    default_params: dict = field(default_factory=dict)
    requires_scaling: bool = True
    n_jobs_param: Optional[str] = "n_jobs"
    # imbalance wiring
    strategies: tuple = ()  # strategy names this model participates in
    factory: Optional[Callable[..., Any]] = None  # (**params, imbalance_strategy) -> model


# =============================================================================
# strategy participation map
# =============================================================================
# For each CLI imbalance strategy, which models are "active" (i.e.
# receive the weighting treatment). Inactive models stay unweighted
# under that strategy.
#
# This mirrors the dispatch table in the model registry above.

STRATEGY_PARTICIPATION: Dict[str, Dict[str, Any]] = {
    # ── none: no model receives weighting ──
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

# The set of all valid CLI imbalance strategies.
IMBALANCE_STRATEGIES: tuple = (
    "none",
    "cost_sensitive",
    "ros",
    "brfc",
    "xgb_inverse",
)


def get_param_override(imbalance_strategy: str, model_name: str) -> Optional[Dict[str, Any]]:
    """Return the per-model constructor param override for a given strategy.

    Returns
    -------
    dict or None
        * ``None`` if the model is inactive under this strategy (the
          bare ``default_params`` are used).
        * A dict of constructor param overrides if the model is active
          (the dict is merged into ``default_params`` before
          constructing the model).  For ``ros`` and ``brfc``, the
          return value is a *signal string* (e.g. ``"use_pipeline"``,
          ``"use_brfc"``) that :func:`get_model` interprets by
          switching the factory.
    """
    if imbalance_strategy not in STRATEGY_PARTICIPATION:
        raise ValueError(
            f"Unknown imbalance strategy: {imbalance_strategy!r}. "
            f"Valid: {IMBALANCE_STRATEGIES}"
        )
    return STRATEGY_PARTICIPATION[imbalance_strategy].get(model_name, None)


# =============================================================================
# Per-model factory overrides
# =============================================================================
# Some strategies require a different *factory* (not just a param
# override): KNN/MLP/GNB need an imblearn Pipeline under ``--imbalance
# ros``; RF needs BalancedRandomForestClassifier under ``--imbalance
# brfc``. These factories are the bridge between the strategy
# dispatch and the model registry.

def _knn_factory(**params) -> Any:
    """ KNN factory: bare KNeighborsClassifier (cost_sensitive) or imblearn Pipeline (ros)."""
    imbalance_strategy = params.pop("imbalance_strategy", "none")
    knn_params = {
        "n_neighbors": params.get("n_neighbors", 5),
        "weights": params.get("weights", "distance"),
        "metric": params.get("metric", "minkowski"),
        "n_jobs": params.get("n_jobs", -1),
    }
    if imbalance_strategy == "ros":
        # KNN/MLP/GNB get the imblearn Pipeline under ``ros``.
        return get_knn_pipeline(
            seed=params.get("random_state", 42),
            n_neighbors=knn_params["n_neighbors"],
            weights=knn_params["weights"],
            metric=knn_params["metric"],
        )
    # cost_sensitive / none: bare KNN (unweighted, since KNN has no class_weight).
    return KNeighborsClassifier(**knn_params)


def _mlp_factory(**params) -> Any:
    """ MLP factory: bare MLPClassifier (cost_sensitive) or imblearn Pipeline (ros)."""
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
        return get_mlp_pipeline(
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


def _gnb_factory(**params) -> Any:
    """ GNB factory: bare GaussianNB (cost_sensitive) or imblearn Pipeline (ros)."""
    imbalance_strategy = params.pop("imbalance_strategy", "none")
    gnb_params = {"var_smoothing": params.get("var_smoothing", 1e-9)}
    if imbalance_strategy == "ros":
        return get_gnb_pipeline(
            seed=params.get("random_state", 42),
            var_smoothing=gnb_params["var_smoothing"],
        )
    return GaussianNB(**gnb_params)


def _rf_factory(**params) -> Any:
    """ RF factory: bare RandomForestClassifier (cost_sensitive) or BRFC (brfc)."""
    imbalance_strategy = params.pop("imbalance_strategy", "none")
    rf_params = {
        "n_estimators": params.get("n_estimators", 100),
        "random_state": params.get("random_state", 42),
        "n_jobs": params.get("n_jobs", -1),
    }
    if imbalance_strategy == "brfc":
        if not IMBLEARN_AVAILABLE:
            raise ImportError(
                "imblearn is not installed; the 'brfc' strategy requires it. "
                "Install with:  pip install imbalanced-learn"
            )
        return BalancedRandomForestClassifier(
            n_estimators=rf_params["n_estimators"],
            random_state=rf_params["random_state"],
            n_jobs=rf_params["n_jobs"],
        )
    return RandomForestClassifier(**rf_params)


# =============================================================================
# AVAILABLE_MODELS
# =============================================================================
# The 10-model zoo, mirroring 's AVAILABLE_MODELS but with defaults
# (unweighted, no class_weight) so the path is unweighted by default
# and the CLI ``--imbalance`` flag applies the right weighting on top.

AVAILABLE_MODELS: Dict[str, ModelConfig] = {
    "logistic_regression": ModelConfig(
        name="logistic_regression",
        display_name="Logistic Regression ()",
        model_class=LogisticRegression,
        default_params={
            "max_iter": 1000,
            "random_state": 42,
            "n_jobs": -1,
        },
        requires_scaling=True,
        n_jobs_param="n_jobs",
        # : participates in ``cost_sensitive`` (the CLI flag adds class_weight).
        strategies=("cost_sensitive", "none"),
    ),
    "svm_rbf": ModelConfig(
        name="svm_rbf",
        display_name="SVM (RBF) ()",
        model_class=SVC,
        default_params={
            "kernel": "rbf",
            "random_state": 42,
            "probability": False,
            "max_iter": 5000,
        },
        requires_scaling=True,
        n_jobs_param=None,  # SVC has no n_jobs
        strategies=("cost_sensitive", "none"),
    ),
    "svm_linear": ModelConfig(
        name="svm_linear",
        display_name="SVM (Linear) ()",
        model_class=SVC,
        default_params={
            "kernel": "linear",
            "random_state": 42,
            "probability": False,
            "max_iter": 5000,
        },
        requires_scaling=True,
        n_jobs_param=None,
        strategies=("cost_sensitive", "none"),
    ),
    "random_forest": ModelConfig(
        name="random_forest",
        display_name="Random Forest ()",
        model_class=RandomForestClassifier,
        default_params={
            "n_estimators": 100,
            "random_state": 42,
            "n_jobs": -1,
        },
        requires_scaling=False,
        n_jobs_param="n_jobs",
        # : participates in ``brfc`` (swaps in BalancedRandomForestClassifier).
        strategies=("brfc", "none"),
        factory=_rf_factory,
    ),
    "lightgbm": ModelConfig(
        name="lightgbm",
        display_name="LightGBM ()",
        model_class=lgb.LGBMClassifier,
        default_params={
            "n_estimators": 100,
            "random_state": 42,
            "verbose": -1,
            "n_jobs": -1,
        },
        requires_scaling=False,
        n_jobs_param="n_jobs",
        strategies=("cost_sensitive", "none"),
    ),
    "knn": ModelConfig(
        name="knn",
        display_name="KNN ()",
        model_class=KNeighborsClassifier,
        default_params={
            "n_neighbors": 5,
            "weights": "distance",
            "n_jobs": -1,
        },
        requires_scaling=True,
        n_jobs_param="n_jobs",
        # : KNN's factory returns the imblearn Pipeline under ``ros``
        # and the bare classifier under all other strategies.  The bare
        # classifier is the default (KNN has no class_weight).
        strategies=("ros", "none"),
        factory=_knn_factory,
    ),
    "mlp": ModelConfig(
        name="mlp",
        display_name="MLP ()",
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
        # : MLP's factory returns the imblearn Pipeline under ``ros``
        # and the bare classifier under all other strategies.  The bare
        # classifier is the default (MLP has no class_weight in the
        # constructor; the ROS path is the explicit weighting).
        strategies=("ros", "none"),
        factory=_mlp_factory,
    ),
    "gaussian_nb": ModelConfig(
        name="gaussian_nb",
        display_name="GaussianNB ()",
        model_class=GaussianNB,
        default_params={"var_smoothing": 1e-9},
        requires_scaling=False,
        n_jobs_param=None,
        # : GNB's factory returns the imblearn Pipeline under ``ros``
        # and the bare classifier under all other strategies.
        strategies=("ros", "none"),
        factory=_gnb_factory,
    ),
}

# Conditionally add XGBoost
if XGBOOST_AVAILABLE:
    AVAILABLE_MODELS["xgboost"] = ModelConfig(
        name="xgboost",
        display_name="XGBoost ()",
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
        # : XGBoost participates in ``xgb_inverse`` (sample_weight=1/cf
        # passed to fit) and ``none``.  The constructor is unweighted
        # under both strategies; the dispatch is at the fit-kwarg level.
        strategies=("xgb_inverse", "none"),
    )

# Conditionally add CatBoost
if CATBOOST_AVAILABLE:
    AVAILABLE_MODELS["catboost"] = ModelConfig(
        name="catboost",
        display_name="CatBoost ()",
        model_class=_CatBoostClassifier,
        default_params={
            "iterations": 100,
            "random_state": 42,
            "verbose": False,
            "thread_count": -1,
        },
        requires_scaling=False,
        n_jobs_param="thread_count",
        # : CatBoost participates in ``cost_sensitive`` (the CLI flag
        # adds auto_class_weights='Balanced').  Note: under ``none`` the
        # default is auto_class_weights=None (unweighted), which is
        # different from the default (auto_class_weights='Balanced').
        strategies=("cost_sensitive", "none"),
    )


# =============================================================================
# get_model
# =============================================================================

def get_model(
    name: str,
    params: Optional[dict] = None,
    random_state: Optional[int] = None,
    n_jobs: int = -1,
    imbalance_strategy: str = "none",
) -> Any:
    """Get a model instance with the imbalance strategy applied.

    Parameters
    ----------
    name : str
        Model name (e.g. ``"logistic_regression"``).
    params : dict, optional
        Override default HPs (the Optuna-suggested HPs from
        :func:`get_hyperparameter_space`).
    random_state : int, optional
        Random seed (overrides default).
    n_jobs : int, default -1
        Number of parallel jobs (used by the inner model, not the
        cross-validation loop).
    imbalance_strategy : str, default "none"
        One of the CLI enum values: ``"none"``, ``"cost_sensitive"``,
        ``"ros"``, ``"brfc"``, ``"xgb_inverse"``.

    Returns
    -------
    model
        A fresh (unfit) estimator with the imbalance strategy applied
        (via constructor params, factory swap, or fit-kwarg signal —
        see :data:`STRATEGY_PARTICIPATION`).

    Raises
    ------
    ValueError
        If ``name`` is not in :data:`AVAILABLE_MODELS`, or if
        ``imbalance_strategy`` is not a valid strategy.
    """
    if name not in AVAILABLE_MODELS:
        raise ValueError(
            f"Unknown model: {name!r}. "
            f"Available: {list(AVAILABLE_MODELS.keys())}"
        )
    if imbalance_strategy not in IMBALANCE_STRATEGIES:
        raise ValueError(
            f"Unknown imbalance strategy: {imbalance_strategy!r}. "
            f"Valid: {IMBALANCE_STRATEGIES}"
        )

    config = AVAILABLE_MODELS[name]

    # Start with the default constructor params.
    model_params: dict = dict(config.default_params)

    # Apply the user-provided HP overrides.
    if params:
        model_params.update(params)

    # Apply the imbalance strategy.
    override = get_param_override(imbalance_strategy, name)
    if override is not None and not isinstance(override, str):
        # It's a dict of constructor param overrides.
        model_params.update(override)

    # Apply the random_state and n_jobs.
    if random_state is not None and "random_state" in model_params:
        model_params["random_state"] = random_state
    if config.n_jobs_param and config.n_jobs_param in model_params:
        model_params[config.n_jobs_param] = n_jobs

    # The factory path is used for KNN, MLP, GNB (all use ``ros``)
    # and RF (uses ``brfc``).  The factory takes the imbalance_strategy
    # signal and returns either the imblearn Pipeline or the bare
    # classifier.
    if config.factory is not None:
        return config.factory(imbalance_strategy=imbalance_strategy, **model_params)

    # The default path: bare constructor.
    return config.model_class(**model_params)


def get_fit_kwargs_fn(name: str, imbalance_strategy: str) -> Optional[Callable]:
    """Return the fit-kwargs function for a given (model, strategy) pair.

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
        from vep.training.sample_weights import make_xgb_fit_kwargs
        return lambda X, y: make_xgb_fit_kwargs(y)
    return None


# =============================================================================
# Hyperparameter spaces
# =============================================================================
# The HP spaces are *identical* to the HP spaces (the fix is
# in the *constructor*, not the HPs).  We re-implement them here (instead
# of importing from ``vep.models.registry``) to keep the subpackage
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


def _hp_logistic_regression(trial, dim: str) -> dict:
    """Logistic-regression search space."""
    c_max = 1.0 if dim == "high" else 100.0
    return {
        "C": trial.suggest_float("C", 1e-4, c_max, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
        "solver": "saga",
        "max_iter": trial.suggest_int("max_iter", 500, 2000),
    }


def _hp_svm_rbf(trial, dim: str) -> dict:
    """ SVM-RBF HP space — identical to 's."""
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


def _hp_svm_linear(trial, dim: str) -> dict:
    """ SVM-Linear HP space — identical to 's."""
    c_max = 1.0 if dim == "high" else 1e3
    return {
        "C": trial.suggest_float("C", 1e-4, c_max, log=True),
        "kernel": "linear",
        "max_iter": trial.suggest_int("max_iter", 5000, 20000),
    }


def _hp_random_forest(trial, dim: str) -> dict:
    """ RF HP space — identical to 's.

    NOTE: under ``--imbalance brfc``, the factory swaps in
    BalancedRandomForestClassifier; BalancedRandomForestClassifier
    accepts the same ``n_estimators`` and (most of) the other RF HPs.
    The RF HP space is identical regardless of the imbalance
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


def _hp_lightgbm(trial, dim: str) -> dict:
    """ LightGBM HP space — identical to 's (with class_weight dropped)."""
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
    }


def _hp_knn(trial, dim: str) -> dict:
    """ KNN HP space — identical to 's."""
    n_max = 9 if dim == "high" else 11
    return {
        "n_neighbors": trial.suggest_int("n_neighbors", 3, n_max),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "metric": trial.suggest_categorical("metric", ["euclidean", "manhattan", "minkowski"]),
    }


def _hp_xgboost(trial, dim: str) -> dict:
    """ XGBoost HP space — identical to 's (without class_weight)."""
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
    }


def _hp_catboost(trial, dim: str) -> dict:
    """ CatBoost HP space — identical to 's (without auto_class_weights)."""
    max_depth = 4 if dim == "high" else 6
    max_border = 64 if dim == "high" else 128
    return {
        "iterations": trial.suggest_int("iterations", 50, 300),
        "depth": trial.suggest_int("depth", 1, max_depth),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.5, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-5, 10, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 1),
        "random_strength": trial.suggest_float("random_strength", 1e-5, 10, log=True),
        "border_count": trial.suggest_int("border_count", 32, max_border),
    }


def _hp_mlp(trial, dim: str) -> dict:
    """ MLP HP space — identical to 's."""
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


def _hp_gaussian_nb(trial, dim: str) -> dict:
    """ GNB HP space — identical to 's."""
    return {
        "var_smoothing": trial.suggest_float("var_smoothing", 1e-12, 1e-4, log=True),
    }


HP_DISPATCH = {
    "logistic_regression": _hp_logistic_regression,
    "svm_rbf": _hp_svm_rbf,
    "svm_linear": _hp_svm_linear,
    "random_forest": _hp_random_forest,
    "lightgbm": _hp_lightgbm,
    "knn": _hp_knn,
    "xgboost": _hp_xgboost,
    "catboost": _hp_catboost,
    "mlp": _hp_mlp,
    "gaussian_nb": _hp_gaussian_nb,
}


def get_hyperparameter_space(
    name: str,
    trial,
    encoding: str = "ordinal",
    n_features: Optional[int] = None,
) -> dict:
    """Suggest one hyperparameter configuration from an Optuna trial.

    The search space belongs to the estimator, not to the imbalance strategy:
    strategies change the constructor or the fit kwargs, never the ranges
    searched here.

    Parameters
    ----------
    name : str
        Model name (must be in :data:`AVAILABLE_MODELS`).
    trial : optuna.Trial
        Optuna trial object.
    encoding : str, default "ordinal"
        Encoding type; some ranges depend on it.
    n_features : int, optional
        Number of features; some ranges are scaled to it.

    Returns
    -------
    dict
        Suggested HPs for the model.
    """
    if name not in HP_DISPATCH:
        raise ValueError(f"No hyperparameter space defined for: {name!r}")
    dim = _classify_dim(encoding, n_features)
    return HP_DISPATCH[name](trial, dim)
