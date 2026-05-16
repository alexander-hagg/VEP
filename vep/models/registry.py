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
    n_samples: Optional[int] = None,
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
    n_samples : int, optional
        Training sample size (affects leaf-size and depth ranges).
        When provided, HP ranges are scaled to prevent overfitting
        on small datasets (e.g. human-only with ~64 samples).
    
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
        return _hp_random_forest(trial, dim, n_samples=n_samples)
    elif name == 'lightgbm':
        return _hp_lightgbm(trial, dim, n_samples=n_samples)
    elif name == 'knn':
        return _hp_knn(trial, dim, n_samples=n_samples)
    elif name == 'xgboost':
        return _hp_xgboost(trial, dim, n_samples=n_samples)
    elif name == 'catboost':
        return _hp_catboost(trial, dim, n_samples=n_samples)
    elif name == 'mlp':
        return _hp_mlp(trial, dim)
    elif name == 'gaussian_nb':
        return _hp_gaussian_nb(trial, dim)
    else:
        raise ValueError(f"No hyperparameter space defined for: {name}")


def _hp_logistic_regression(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for Logistic Regression."""
    # For high-dimensional encodings (699 feats, ~64 samples), use ElasticNet
    # (continuous l1_ratio via SAGA) so the optimiser can blend L1+L2.
    # For low/medium dim, keep the binary L1-vs-L2 choice (faster with lbfgs).
    if dim == 'high':
        solver = 'saga'
        l1_ratio = trial.suggest_float('l1_ratio', 0.0, 1.0)
        max_iter = trial.suggest_int('max_iter', 500, 2000)
        c_max = 1.0
    else:
        penalty = trial.suggest_categorical('penalty', ['l1', 'l2'])
        solver = 'saga' if penalty == 'l1' else 'lbfgs'
        l1_ratio = 1.0 if penalty == 'l1' else 0.0
        max_iter = trial.suggest_int('max_iter', 500, 2000) if solver == 'saga' else 5000
        c_max = 100.0

    return {
        'C': trial.suggest_float('C', 1e-4, c_max, log=True),
        'l1_ratio': l1_ratio,
        'solver': solver,
        'max_iter': max_iter,
        'class_weight': 'balanced',
    }


def _hp_svm_rbf(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for SVM with RBF kernel."""
    # Cap C for high-dimensional encodings — with 64 samples × 699 features,
    # C>1 lets the model use virtually any decision boundary.
    c_max = 1.0 if dim == 'high' else 1e3
    
    params = {
        'C': trial.suggest_float('C', 1e-4, c_max, log=True),
        'kernel': 'rbf',
        'class_weight': 'balanced',
        'max_iter': 5000,  # Prevent infinite optimization
    }
    
    # For high dim, gamma=1.0 in 699-D space creates hyper-localised
    # boundaries that isolate individual points.  Restrict to 'scale'
    # (which adapts to n_features) or a narrow float range.
    if dim == 'high':
        gamma_type = trial.suggest_categorical('gamma_type', ['scale', 'float'])
        if gamma_type == 'float':
            params['gamma'] = trial.suggest_float('gamma', 1e-4, 1e-2, log=True)
        else:
            params['gamma'] = 'scale'
    else:
        gamma_type = trial.suggest_categorical('gamma_type', ['scale', 'auto', 'float'])
        if gamma_type == 'float':
            params['gamma'] = trial.suggest_float('gamma', 1e-5, 1, log=True)
        else:
            params['gamma'] = gamma_type
    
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


def _hp_random_forest(trial: 'optuna.Trial', dim: str, n_samples: int | None = None) -> dict:
    """Hyperparameter space for Random Forest."""
    # Scale depth and leaf constraints by actual sample size.
    # With ~64 samples, depth > 4 creates single-sample leaves.
    n = n_samples if n_samples else 64  # safe default for smallest fold
    depth_max = 4 if dim == 'high' else min(8, max(2, int(np.log2(n))))

    # min_samples_leaf: never let a leaf form on fewer than 3 samples,
    # and at most ~10% of training data.
    leaf_min = max(3, int(n * 0.03))
    leaf_max = max(leaf_min + 2, int(n * 0.10))

    return {
        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
        'max_depth': trial.suggest_int('max_depth', 2, depth_max),
        'min_samples_split': trial.suggest_int('min_samples_split', 5, min(20, max(5, int(n * 0.15)))),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', leaf_min, leaf_max),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
        'class_weight': 'balanced',
    }


def _hp_lightgbm(trial: 'optuna.Trial', dim: str, n_samples: int | None = None) -> dict:
    """Hyperparameter space for LightGBM."""
    n = n_samples if n_samples else 64
    depth_max = 4 if dim == 'high' else min(6, max(2, int(np.log2(n))))
    max_depth = trial.suggest_int('max_depth', 2, depth_max)

    # num_leaves must be strictly < 2^max_depth to avoid wasted trials.
    leaves_upper = max(5, min(2 ** max_depth - 1, 16 if dim == 'high' else 32))
    num_leaves = trial.suggest_int('num_leaves', 5, leaves_upper)

    # min_child_samples scaled to sample size: ~5-15% of n
    child_min = max(3, int(n * 0.03))
    child_max = max(child_min + 2, int(n * 0.15))

    # Conditional: high learning rate + many estimators = rapid overfit.
    lr = trial.suggest_float('learning_rate', 0.01, 0.2, log=True)
    n_est_max = 100 if lr > 0.1 else 300

    return {
        'n_estimators': trial.suggest_int('n_estimators', 50, n_est_max),
        'max_depth': max_depth,
        'num_leaves': num_leaves,
        'learning_rate': lr,
        'min_child_samples': trial.suggest_int('min_child_samples', child_min, child_max),
        'subsample': trial.suggest_float('subsample', 0.5, 0.9),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 0.9),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-5, 1, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-5, 1, log=True),
        'class_weight': trial.suggest_categorical('class_weight', ['balanced', None]),
        'verbose': -1,
    }


def _hp_knn(trial: 'optuna.Trial', dim: str, n_samples: int | None = None) -> dict:
    """Hyperparameter space for KNN."""
    n = n_samples if n_samples else 64
    # n_neighbors should be at most ~30% of training data.
    n_max = min(20 if dim == 'high' else 25, max(5, int(n * 0.3)))
    return {
        'n_neighbors': trial.suggest_int('n_neighbors', 5, n_max),
        'weights': trial.suggest_categorical('weights', ['uniform', 'distance']),
        'metric': trial.suggest_categorical('metric', ['euclidean', 'manhattan', 'minkowski']),
    }


def _hp_xgboost(trial: 'optuna.Trial', dim: str, n_samples: int | None = None) -> dict:
    """Hyperparameter space for XGBoost."""
    n = n_samples if n_samples else 64
    depth_max = 4 if dim == 'high' else min(6, max(2, int(np.log2(n))))

    # min_child_weight scaled to sample size.
    child_max = max(3, int(n * 0.05))

    # Conditional: high learning rate + many estimators = rapid overfit.
    lr = trial.suggest_float('learning_rate', 0.01, 0.3, log=True)
    n_est_max = 100 if lr > 0.1 else 300

    return {
        'n_estimators': trial.suggest_int('n_estimators', 50, n_est_max),
        'max_depth': trial.suggest_int('max_depth', 2, depth_max),
        'learning_rate': lr,
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-5, 1, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-5, 1, log=True),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, child_max),
        'gamma': trial.suggest_float('gamma', 1e-5, 1, log=True),
        'eval_metric': 'mlogloss',
        'verbosity': 0,
    }


def _hp_catboost(trial: 'optuna.Trial', dim: str, n_samples: int | None = None) -> dict:
    """Hyperparameter space for CatBoost."""
    n = n_samples if n_samples else 64
    depth_max = 4 if dim == 'high' else min(6, max(2, int(np.log2(n))))

    # border_count controls split candidates per feature. With 699 fullseq
    # features, border_count=255 means ~178k candidates per tree — far too
    # many for this dataset size. 64 is sufficient for high-dim encodings.
    max_border = 64 if dim == 'high' else 128

    # Conditional: high learning rate + many iterations = rapid overfit.
    lr = trial.suggest_float('learning_rate', 0.01, 0.3, log=True)
    iter_max = 100 if lr > 0.1 else 300

    return {
        'iterations': trial.suggest_int('iterations', 50, iter_max),
        'depth': trial.suggest_int('depth', 2, depth_max),
        'learning_rate': lr,
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-5, 10, log=True),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 1),
        'random_strength': trial.suggest_float('random_strength', 1e-5, 10, log=True),
        'border_count': trial.suggest_int('border_count', 32, max_border),
        'auto_class_weights': trial.suggest_categorical('auto_class_weights', ['Balanced', 'SqrtBalanced', None]),
        'verbose': False,
    }


def _hp_mlp(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for MLP Neural Network.

    The architecture is aggressively restricted because the smallest
    training folds have only ~64 samples.  For high-dim encodings
    (699 features), a single layer of 16 units already creates
    699 × 16 + 16 × 3 ≈ 11,200 parameters — 175× the sample count.
    """
    # Single hidden layer only; cap units aggressively for high dim.
    n_units = trial.suggest_int('n_units', 4, 16) if dim == 'high' else trial.suggest_int('n_units', 8, 64)
    # Stronger L2 regularisation for high dim
    alpha_max = 1.0 if dim == 'high' else 0.1

    return {
        'hidden_layer_sizes': (n_units,),
        'activation': trial.suggest_categorical('activation', ['relu', 'tanh']),
        'solver': 'adam',
        'alpha': trial.suggest_float('alpha', 1e-4, alpha_max, log=True),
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
