"""
Model registry and hyperparameter spaces.

This module provides a unified interface for creating models and defining
hyperparameter search spaces for Optuna optimization.
"""

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
import lightgbm as lgb

# Optional imports for XGBoost and CatBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from catboost import CatBoostClassifier as _CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False


# =============================================================================
# SKLEARN COMPATIBILITY WRAPPERS
# =============================================================================

if CATBOOST_AVAILABLE:
    from sklearn.base import BaseEstimator, ClassifierMixin
    
    class CatBoostClassifier(BaseEstimator, ClassifierMixin):
        """
        CatBoost wrapper for sklearn 1.6+ compatibility.
        
        sklearn 1.6+ requires __sklearn_tags__ method which CatBoost doesn't
        implement. This wrapper uses composition instead of inheritance to
        avoid MRO issues with get_params().
        
        Uses sklearn convention (random_state) and converts to CatBoost's
        native parameter (random_seed) internally.
        
        Parameters commonly used in hyperparameter tuning are exposed as
        explicit arguments; additional parameters can be passed via **kwargs.
        """
        
        def __init__(
            self,
            iterations: int = 1000,
            learning_rate: float | None = None,
            depth: int = 6,
            l2_leaf_reg: float = 3.0,
            bagging_temperature: float | None = None,
            random_strength: float | None = None,
            border_count: int | None = None,
            auto_class_weights: str | None = None,
            random_state: int = 42,  # sklearn convention
            verbose: bool = False,
            thread_count: int = -1,
        ):
            # Store all parameters as instance attributes for get_params()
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
            
            # Internal CatBoost model (created on fit)
            self._model = None
        
        def _get_catboost_params(self) -> dict:
            """Build parameter dict for CatBoost."""
            params = {
                'iterations': self.iterations,
                'depth': self.depth,
                'l2_leaf_reg': self.l2_leaf_reg,
                'random_seed': self.random_state,  # Convert to CatBoost's name
                'verbose': self.verbose,
                'thread_count': self.thread_count,
            }
            # Add optional parameters if set
            if self.learning_rate is not None:
                params['learning_rate'] = self.learning_rate
            if self.bagging_temperature is not None:
                params['bagging_temperature'] = self.bagging_temperature
            if self.random_strength is not None:
                params['random_strength'] = self.random_strength
            if self.border_count is not None:
                params['border_count'] = self.border_count
            if self.auto_class_weights is not None:
                params['auto_class_weights'] = self.auto_class_weights
            
            return params
        
        def fit(self, X, y, **kwargs):
            """Fit the model."""
            self._model = _CatBoostClassifier(**self._get_catboost_params())
            self._model.fit(X, y, **kwargs)
            return self
        
        def predict(self, X, **kwargs):
            """Predict class labels."""
            return self._model.predict(X, **kwargs).ravel()
        
        def predict_proba(self, X, **kwargs):
            """Predict class probabilities."""
            return self._model.predict_proba(X, **kwargs)
        
        @property
        def classes_(self):
            """Return classes from fitted model."""
            if self._model is None:
                raise AttributeError("Model not fitted yet.")
            return self._model.classes_
        
        def get_params(self, deep=True):
            """Get parameters for this estimator."""
            return {
                'iterations': self.iterations,
                'learning_rate': self.learning_rate,
                'depth': self.depth,
                'l2_leaf_reg': self.l2_leaf_reg,
                'bagging_temperature': self.bagging_temperature,
                'random_strength': self.random_strength,
                'border_count': self.border_count,
                'auto_class_weights': self.auto_class_weights,
                'random_state': self.random_state,
                'verbose': self.verbose,
                'thread_count': self.thread_count,
            }
        
        def set_params(self, **params):
            """Set parameters for this estimator."""
            for key, value in params.items():
                if hasattr(self, key):
                    setattr(self, key, value)
                else:
                    raise ValueError(f"Unknown parameter: {key}")
            return self


# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

def _nan_to_num_safe(X):
    """Replace NaN/Inf with 0 (used as a NaN-safety step inside the
    KNN Pipeline so all-NaN columns do not poison the distance
    computation; see ``_knn_with_imputer_factory``)."""
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def _knn_with_imputer_factory(**params) -> Pipeline:
    """Factory for KNN that wraps a ``SimpleImputer`` and a
    NaN-safety ``FunctionTransformer`` around the
    ``KNeighborsClassifier`` (Fix 4 + Fix 5: KNN was failing on the
    curated 306-row suite when any feature column was NaN at the
    inner fold, and the HPC run was aborting with "All 50 Optuna
    trials failed for knn/combined"; see
    [scripts/hpc/HPC_CHANGES.md](HPC_CHANGES.md) §2.2 risk note and
    the ``vep_ablation_curated_156160`` / ``vep_species_curated_*``
    SLURM error logs).

    The three steps:
    1. ``SimpleImputer(strategy='median')`` replaces per-column NaN
       with the column median, computed on the training fold.  This
       is the v1 behaviour.
    2. ``FunctionTransformer(_nan_to_num_safe)`` catches the
       *all-NaN column* edge case: when the inner training fold has
       no observed values for a given column (e.g. an unmappable
       structural position in a small inner fold), ``SimpleImputer``
       leaves that column as NaN, which would then produce NaN
       distances inside ``KNeighborsClassifier`` and propagate to
       NaN F1 scores — failing all 50 Optuna trials and aborting the
       whole species-transfer / ablation run.  ``np.nan_to_num(nan=0)``
       replaces any leftover NaN with 0 so the distance is well
       defined.  Median + ``nan_to_num`` is the same defensive
       strategy used by the v1 ``simple_cross_validation`` Pipeline
       wrapper at
       [vep/training/cross_validation.py:758-761](../training/cross_validation.py)
       and is robust to outliers in the RSMD / ΔΔG feature columns.
    3. ``KNeighborsClassifier`` runs on a guaranteed-NaN-free
       feature matrix.

    Returning a full ``Pipeline`` (not a bare ``KNeighborsClassifier``)
    means the HP-search trial is a Pipeline — the per-fold model
    persistence via ``joblib.dump(...)`` still pickles the full
    pipeline, and ``sklearn.inspection.permutation_importance`` is
    Pipeline-aware (it calls ``pipeline.predict`` which re-applies
    the imputer and nan-safety steps).
    """
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('nan_safe', FunctionTransformer(_nan_to_num_safe)),
        ('clf', KNeighborsClassifier(**params)),
    ])


@dataclass
class ModelConfig:
    """Configuration for a model."""
    name: str
    display_name: str
    model_class: type
    default_params: dict = field(default_factory=dict)
    requires_scaling: bool = True
    supports_class_weight: bool = True
    n_jobs_param: Optional[str] = 'n_jobs'  # Name of parallelization param
    # Optional factory callable; when set, ``get_model`` calls this
    # factory with the resolved ``model_params`` dict instead of
    # ``model_class(**model_params)``.  Used by KNN to wrap a
    # ``SimpleImputer`` around the bare classifier.
    model_factory: Optional[Callable[..., Any]] = None


# =============================================================================
# MODEL DEFINITIONS
# =============================================================================

AVAILABLE_MODELS = {
    'logistic_regression': ModelConfig(
        name='logistic_regression',
        display_name='Logistic Regression',
        model_class=LogisticRegression,
        default_params={
            'max_iter': 1000,
            'class_weight': 'balanced',
            'random_state': 42,
            'n_jobs': -1,
        },
        requires_scaling=True,
        supports_class_weight=True,
    ),
    
    'svm_rbf': ModelConfig(
        name='svm_rbf',
        display_name='SVM (RBF)',
        model_class=SVC,
        default_params={
            'kernel': 'rbf',
            'class_weight': 'balanced',
            'random_state': 42,
            'probability': False,  # Faster without probability
            'max_iter': 5000,  # Prevent infinite optimization
        },
        requires_scaling=True,
        supports_class_weight=True,
        n_jobs_param=None,  # SVC doesn't have n_jobs
    ),
    
    'svm_linear': ModelConfig(
        name='svm_linear',
        display_name='SVM (Linear)',
        model_class=SVC,
        default_params={
            'kernel': 'linear',
            'class_weight': 'balanced',
            'random_state': 42,
            'probability': False,
            'max_iter': 5000,  # Prevent infinite optimization
        },
        requires_scaling=True,
        supports_class_weight=True,
        n_jobs_param=None,
    ),
    
    'random_forest': ModelConfig(
        name='random_forest',
        display_name='Random Forest',
        model_class=RandomForestClassifier,
        default_params={
            'n_estimators': 100,
            'class_weight': 'balanced',
            'random_state': 42,
            'n_jobs': -1,
        },
        requires_scaling=False,  # Tree-based models don't need scaling
        supports_class_weight=True,
    ),
    
    'lightgbm': ModelConfig(
        name='lightgbm',
        display_name='LightGBM',
        model_class=lgb.LGBMClassifier,
        default_params={
            'n_estimators': 100,
            'class_weight': 'balanced',
            'random_state': 42,
            'verbose': -1,
            'n_jobs': -1,
        },
        requires_scaling=False,
        supports_class_weight=True,
    ),
    
    'knn': ModelConfig(
        name='knn',
        display_name='KNN',
        model_class=KNeighborsClassifier,
        default_params={
            'n_neighbors': 5,
            'weights': 'distance',
            'n_jobs': -1,
        },
        requires_scaling=True,  # KNN is distance-based
        supports_class_weight=False,
        # v2 (Fix 4): wrap KNN in a ``Pipeline`` with a median
        # ``SimpleImputer`` so any NaN feature values in the inner
        # fold (e.g. from a per-position feature that has no data
        # in the human-only split) do not crash the HP-search trial
        # or the final fit.  ``model_factory`` is preferred over
        # ``model_class`` in ``get_model`` so the resolved params
        # dict is forwarded to ``KNeighborsClassifier(**params)``
        # inside the factory.
        model_factory=_knn_with_imputer_factory,
    ),
    
    'mlp': ModelConfig(
        name='mlp',
        display_name='MLP Neural Network',
        model_class=MLPClassifier,
        default_params={
            'hidden_layer_sizes': (100, 50),
            'activation': 'relu',
            'solver': 'adam',
            'max_iter': 500,
            'early_stopping': True,
            'validation_fraction': 0.1,
            'random_state': 42,
        },
        requires_scaling=True,  # Neural networks need scaling
        supports_class_weight=False,
        n_jobs_param=None,  # MLPClassifier doesn't have n_jobs
    ),
    
    'gaussian_nb': ModelConfig(
        name='gaussian_nb',
        display_name='Gaussian Naive Bayes',
        model_class=GaussianNB,
        default_params={},
        requires_scaling=False,  # NB doesn't require scaling
        supports_class_weight=False,
        n_jobs_param=None,
    ),
}

# Conditionally add XGBoost if available
if XGBOOST_AVAILABLE:
    AVAILABLE_MODELS['xgboost'] = ModelConfig(
        name='xgboost',
        display_name='XGBoost',
        model_class=xgb.XGBClassifier,
        default_params={
            'n_estimators': 100,
            'eval_metric': 'mlogloss',
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 0,
        },
        requires_scaling=False,  # Tree-based
        supports_class_weight=True,
    )

# Conditionally add CatBoost if available
if CATBOOST_AVAILABLE:
    AVAILABLE_MODELS['catboost'] = ModelConfig(
        name='catboost',
        display_name='CatBoost',
        model_class=CatBoostClassifier,
        default_params={
            'iterations': 100,
            'auto_class_weights': 'Balanced',
            'random_state': 42,
            'verbose': False,
            'thread_count': -1,
        },
        requires_scaling=False,  # Tree-based
        supports_class_weight=True,
        n_jobs_param='thread_count',
    )


def get_model(
    name: str,
    params: Optional[dict] = None,
    random_state: Optional[int] = None,
    n_jobs: int = -1,
) -> Any:
    """
    Get a model instance.
    
    Parameters
    ----------
    name : str
        Model name (e.g., 'logistic_regression', 'svm_rbf')
    params : dict, optional
        Override default parameters
    random_state : int, optional
        Random seed (overrides default)
    n_jobs : int
        Number of parallel jobs
    
    Returns
    -------
    model
        Sklearn-compatible model instance
    """
    if name not in AVAILABLE_MODELS:
        raise ValueError(
            f"Unknown model: {name}. Available: {list(AVAILABLE_MODELS.keys())}"
        )
    
    config = AVAILABLE_MODELS[name]
    
    # Start with default params
    model_params = config.default_params.copy()
    
    # Override with provided params
    if params:
        model_params.update(params)
    
    # Set random state
    if random_state is not None and 'random_state' in model_params:
        model_params['random_state'] = random_state
    
    # Set n_jobs
    if config.n_jobs_param and config.n_jobs_param in model_params:
        model_params[config.n_jobs_param] = n_jobs

    # v2: prefer the optional ``model_factory`` over a bare
    # ``model_class(**kwargs)`` call.  ``model_factory`` returns a
    # fully-constructed estimator (e.g. KNN's impute-then-clf
    # Pipeline) and is the only way to attach a non-class wrapper
    # like ``Pipeline`` to a model config.
    if config.model_factory is not None:
        return config.model_factory(**model_params)
    return config.model_class(**model_params)


# =============================================================================
# HYPERPARAMETER SPACES
# =============================================================================

def _classify_dim(encoding: str, n_features: Optional[int] = None) -> str:
    """Classify dimensionality into 'low', 'medium', or 'high'.

    Uses the encoding name as a prior, then refines with the actual
    feature count when available.  This lets the HP spaces adapt to
    both known encodings and any future high-dimensional encodings.
    """
    if n_features is not None:
        if n_features >= 100:
            return 'high'
        elif n_features >= 20:
            return 'medium'
        else:
            return 'low'
    # Fallback: encoding name only
    if encoding in ('fullseq', 'full_sequence'):
        return 'high'
    if encoding == 'onehot':
        return 'medium'
    return 'low'


def get_hyperparameter_space(
    name: str,
    trial: 'optuna.Trial',
    encoding: str = 'ordinal',
    n_features: Optional[int] = None,
) -> dict:
    """
    Get hyperparameter suggestions for Optuna optimization.
    
    Parameters
    ----------
    name : str
        Model name
    trial : optuna.Trial
        Optuna trial object
    encoding : str
        Encoding type (affects parameter ranges)
    n_features : int, optional
        Number of features (affects some parameter ranges).
        When provided, takes precedence over encoding-based heuristics.
    
    Returns
    -------
    dict
        Hyperparameters for the model
    """
    if not OPTUNA_AVAILABLE:
        raise ImportError("Optuna required for hyperparameter optimization")
    
    dim = _classify_dim(encoding, n_features)
    
    if name == 'logistic_regression':
        return _hp_logistic_regression(trial, dim)
    elif name == 'svm_rbf':
        return _hp_svm_rbf(trial, dim)
    elif name == 'svm_linear':
        return _hp_svm_linear(trial, dim)
    elif name == 'random_forest':
        return _hp_random_forest(trial, dim)
    elif name == 'lightgbm':
        return _hp_lightgbm(trial, dim)
    elif name == 'knn':
        return _hp_knn(trial, dim)
    elif name == 'xgboost':
        return _hp_xgboost(trial, dim)
    elif name == 'catboost':
        return _hp_catboost(trial, dim)
    elif name == 'mlp':
        return _hp_mlp(trial, dim)
    elif name == 'gaussian_nb':
        return _hp_gaussian_nb(trial, dim)
    else:
        raise ValueError(f"No hyperparameter space defined for: {name}")


def _hp_logistic_regression(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for Logistic Regression with ElasticNet.

    Uses a continuous ``l1_ratio`` in [0, 1] so Optuna can choose between
    pure Ridge (0), pure Lasso (1), or any ElasticNet mix in between.
    Pure L1 can arbitrarily drop correlated features; pure L2 keeps all
    of them.  ElasticNet gets the best of both worlds, which matters for
    medium/high-dim encodings where features are correlated (e.g. the 8
    AAIndex properties).

    ``solver='saga'`` is the only solver that supports ElasticNet.
    """
    # Cap C for high-dimensional encodings (e.g. 64 train × 699 features).
    # Small C = strong regularisation.
    c_max = 1.0 if dim == 'high' else 100.0

    return {
        'C': trial.suggest_float('C', 1e-4, c_max, log=True),
        'l1_ratio': trial.suggest_float('l1_ratio', 0.0, 1.0),
        'solver': 'saga',
        'max_iter': trial.suggest_int('max_iter', 500, 2000),
        'class_weight': 'balanced',
    }


def _hp_svm_rbf(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for SVM with RBF kernel."""
    # gamma_type is just used to decide whether to use float or string
    gamma_type = trial.suggest_categorical('gamma_type', ['scale', 'auto', 'float'])
    
    # Cap C for high-dimensional encodings — with 64 samples × 699 features,
    # C>1 lets the model use virtually any decision boundary.
    c_max = 1.0 if dim == 'high' else 1e3
    
    params = {
        'C': trial.suggest_float('C', 1e-4, c_max, log=True),
        'kernel': 'rbf',
        'class_weight': 'balanced',
        'max_iter': 5000,  # Prevent infinite optimization
    }
    
    # Set gamma based on gamma_type (don't pass gamma_type itself)
    if gamma_type == 'float':
        params['gamma'] = trial.suggest_float('gamma', 1e-5, 1, log=True)
    else:
        params['gamma'] = gamma_type  # 'scale' or 'auto'
    
    return params


def _hp_svm_linear(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for Linear SVM."""
    c_max = 1.0 if dim == 'high' else 1e3
    return {
        'C': trial.suggest_float('C', 1e-4, c_max, log=True),
        'kernel': 'linear',
        'class_weight': 'balanced',
        'max_iter': 5000,  # Prevent infinite optimization
    }


def _hp_random_forest(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for Random Forest.

    Depth and leaf constraints are set for the smallest inner fold
    (~51 samples, human-only).  Depth 5 means at most 32 leaves;
    min_samples_leaf = 0.10 forces at least ~5 samples per leaf.
    """
    depth_max = 4 if dim == 'high' else 5
    leaf_min  = 0.10 if dim == 'high' else 0.05

    return {
        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
        'max_depth': trial.suggest_int('max_depth', 2, depth_max),
        'min_samples_split': trial.suggest_float('min_samples_split', 0.05, 0.2),
        'min_samples_leaf': trial.suggest_float('min_samples_leaf', leaf_min, 0.20),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
        'class_weight': 'balanced',
    }


def _hp_lightgbm(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for LightGBM.

    ``num_leaves`` is the effective tree capacity — LightGBM grows leaf-wise
    so it can easily exceed 2^depth.  Capped at 15 leaves so that even on
    the smallest inner fold (~51 samples) each leaf has ~3.4 samples on
    average, preventing pure memorisation.
    """
    leaves_max = 10 if dim == 'high' else 15
    child_max  = 10 if dim == 'high' else 20

    return {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', 2, 6),
        'num_leaves': trial.suggest_int('num_leaves', 3, leaves_max),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'min_child_samples': trial.suggest_int('min_child_samples', 2, child_max),
        'subsample': trial.suggest_float('subsample', 0.5, 0.9),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 0.9),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-5, 1, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-5, 1, log=True),
        'class_weight': trial.suggest_categorical('class_weight', ['balanced', None]),
        'verbose': -1,
    }


def _hp_knn(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for KNN.

    ``n_neighbors`` is capped at 11 so k never exceeds the minority class
    (LOF) count in the human-only inner fold (~10-11 samples).
    """
    n_max = 9 if dim == 'high' else 11
    return {
        'n_neighbors': trial.suggest_int('n_neighbors', 3, n_max),
        'weights': trial.suggest_categorical('weights', ['uniform', 'distance']),
        'metric': trial.suggest_categorical('metric', ['euclidean', 'manhattan', 'minkowski']),
    }


def _hp_xgboost(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for XGBoost.

    Depth is kept low — even depth 4 (16 leaves) with only ~51 training
    samples is already 3 samples/leaf on average.  Depth 1 (decision
    stumps) is deliberately included; stump ensembles often perform
    surprisingly well at this sample size.
    """
    depth_max = 3 if dim == 'high' else 4

    return {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', 1, depth_max),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-5, 1, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-5, 1, log=True),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 5),
        'gamma': trial.suggest_float('gamma', 1e-5, 1, log=True),
        'eval_metric': 'mlogloss',
        'verbosity': 0,
    }


def _hp_catboost(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for CatBoost.

    Depth is kept low (max 3-4 leaves), aligning with the XGBoost
    space.  CatBoost's ordered boosting provides some additional
    protection against overfitting, but the sample size dominates.
    """
    max_depth = 2 if dim == 'high' else 4
    max_border = 64 if dim == 'high' else 128

    return {
        'iterations': trial.suggest_int('iterations', 50, 300),
        'depth': trial.suggest_int('depth', 1, max_depth),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-5, 10, log=True),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 1),
        'random_strength': trial.suggest_float('random_strength', 1e-5, 10, log=True),
        'border_count': trial.suggest_int('border_count', 32, max_border),
        'auto_class_weights': trial.suggest_categorical('auto_class_weights', ['Balanced', 'SqrtBalanced', None]),
        'verbose': False,
    }


def _hp_mlp(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for MLP Neural Network.

    The architecture is aggressively restricted: a single hidden layer
    with at most 16 units.  For fullseq (699 features) this is still
    ~11k parameters for ~51 training samples — hence the strong L2
    upper bound (alpha=10) to penalise large weights.
    """
    n_units_max = 10 if dim == 'high' else 16
    alpha_max = 10.0 if dim == 'high' else 1.0

    return {
        'hidden_layer_sizes': (trial.suggest_int('n_units', 2, n_units_max),),
        'activation': trial.suggest_categorical('activation', ['relu', 'tanh']),
        'solver': 'adam',
        'alpha': trial.suggest_float('alpha', 1e-3, alpha_max, log=True),
        'learning_rate_init': trial.suggest_float('learning_rate_init', 1e-4, 1e-2, log=True),
        'batch_size': trial.suggest_categorical('batch_size', [8, 16, 32]),
        'max_iter': trial.suggest_int('max_iter', 200, 500),
        'early_stopping': True,
        'validation_fraction': 0.1,
    }


def _hp_gaussian_nb(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for Gaussian Naive Bayes."""
    return {
        'var_smoothing': trial.suggest_float('var_smoothing', 1e-12, 1e-6, log=True),
    }
