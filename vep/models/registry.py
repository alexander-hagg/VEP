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
            'use_label_encoder': False,
            'eval_metric': 'mlogloss',
            'random_state': 42,
            'n_jobs': -1,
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
        Number of features (affects some parameter ranges)
    
    Returns
    -------
    dict
        Hyperparameters for the model
    """
    if not OPTUNA_AVAILABLE:
        raise ImportError("Optuna required for hyperparameter optimization")
    
    # Adjust ranges based on encoding dimensionality
    if encoding in ['fullseq', 'full_sequence']:
        dim = 'high'
    elif encoding == 'onehot':
        dim = 'medium'
    else:
        dim = 'low'
    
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
    """Hyperparameter space for Logistic Regression."""
    penalty = trial.suggest_categorical('penalty', ['l1', 'l2'])

    # lbfgs converges much faster than saga on l2, especially for high-dim
    # encodings (fullseq: 699 features). saga is only needed for l1.
    solver = 'saga' if penalty == 'l1' else 'lbfgs'

    # For lbfgs, max_iter should not be tuned — it is a quasi-Newton solver
    # that stops when the gradient norm is small, not at a fixed iteration count.
    # Capping it prematurely causes ConvergenceWarnings without improving speed.
    # For saga (l1), keep it tunable since saga's convergence is iteration-dependent.
    max_iter = trial.suggest_int('max_iter', 500, 2000) if solver == 'saga' else 5000

    return {
        'C': trial.suggest_float('C', 1e-4, 1e2, log=True),  # 1e4 → 1e2: very large C causes non-convergence on small (≈60-sample) folds with high-dim encodings
        'penalty': penalty,
        'solver': solver,
        'max_iter': max_iter,
        'class_weight': 'balanced',
    }


def _hp_svm_rbf(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for SVM with RBF kernel."""
    # gamma_type is just used to decide whether to use float or string
    gamma_type = trial.suggest_categorical('gamma_type', ['scale', 'auto', 'float'])
    
    params = {
        'C': trial.suggest_float('C', 1e-4, 1e3, log=True),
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
    return {
        'C': trial.suggest_float('C', 1e-4, 1e3, log=True),
        'kernel': 'linear',
        'class_weight': 'balanced',
        'max_iter': 5000,  # Prevent infinite optimization
    }


def _hp_random_forest(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for Random Forest."""
    return {
        'n_estimators': trial.suggest_int('n_estimators', 50, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'min_samples_split': trial.suggest_float('min_samples_split', 0.05, 0.2),
        'min_samples_leaf': trial.suggest_float('min_samples_leaf', 0.02, 0.1),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
        'class_weight': 'balanced',
    }


def _hp_lightgbm(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for LightGBM."""
    return {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 8),
        'num_leaves': trial.suggest_int('num_leaves', 5, 64),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
        'subsample': trial.suggest_float('subsample', 0.5, 0.9),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 0.9),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-5, 1, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-5, 1, log=True),
        'class_weight': trial.suggest_categorical('class_weight', ['balanced', None]),
        'verbose': -1,
    }


def _hp_knn(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for KNN."""
    return {
        'n_neighbors': trial.suggest_int('n_neighbors', 5, 30),
        'weights': trial.suggest_categorical('weights', ['uniform', 'distance']),
        'metric': trial.suggest_categorical('metric', ['euclidean', 'manhattan', 'minkowski']),
    }


def _hp_xgboost(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for XGBoost."""
    return {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-5, 1, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-5, 1, log=True),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'gamma': trial.suggest_float('gamma', 1e-5, 1, log=True),
        'use_label_encoder': False,
        'eval_metric': 'mlogloss',
    }


def _hp_catboost(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for CatBoost."""
    # Depth complexity is O(2^depth) per tree. With only ~228 training samples,
    # depth > 8 massively overfits and is very slow (especially on fullseq).
    max_depth = 6 if dim == 'high' else 8

    # border_count controls split candidates per feature. With 699 fullseq
    # features, border_count=255 means ~178k candidates per tree — far too
    # many for this dataset size. 64 is sufficient for high-dim encodings.
    max_border = 64 if dim == 'high' else 128

    return {
        'iterations': trial.suggest_int('iterations', 50, 300),
        'depth': trial.suggest_int('depth', 3, max_depth),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-5, 10, log=True),
        'bagging_temperature': trial.suggest_float('bagging_temperature', 0, 1),
        'random_strength': trial.suggest_float('random_strength', 1e-5, 10, log=True),
        'border_count': trial.suggest_int('border_count', 32, max_border),
        'auto_class_weights': trial.suggest_categorical('auto_class_weights', ['Balanced', 'SqrtBalanced', None]),
        'verbose': False,
    }


def _hp_mlp(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for MLP Neural Network."""
    # Number of hidden layers
    n_layers = trial.suggest_int('n_layers', 1, 3)
    
    # Build hidden layer sizes tuple
    hidden_layers = []
    for i in range(n_layers):
        n_units = trial.suggest_int(f'n_units_l{i}', 32, 256)
        hidden_layers.append(n_units)
    
    return {
        'hidden_layer_sizes': tuple(hidden_layers),
        'activation': trial.suggest_categorical('activation', ['relu', 'tanh']),
        'solver': 'adam',
        'alpha': trial.suggest_float('alpha', 1e-5, 1e-1, log=True),  # L2 regularization
        'learning_rate_init': trial.suggest_float('learning_rate_init', 1e-4, 1e-2, log=True),
        'batch_size': trial.suggest_categorical('batch_size', [16, 32, 64]),
        'max_iter': trial.suggest_int('max_iter', 200, 500),
        'early_stopping': True,
        'validation_fraction': 0.1,
    }


def _hp_gaussian_nb(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for Gaussian Naive Bayes."""
    return {
        'var_smoothing': trial.suggest_float('var_smoothing', 1e-12, 1e-6, log=True),
    }
