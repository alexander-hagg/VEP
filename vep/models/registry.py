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
import lightgbm as lgb

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False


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
}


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
    else:
        raise ValueError(f"No hyperparameter space defined for: {name}")


def _hp_logistic_regression(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for Logistic Regression."""
    if dim == 'high':
        c_range = (1e-4, 5)
    elif dim == 'medium':
        c_range = (1e-3, 20)
    else:
        c_range = (1e-3, 50)
    
    # For multiclass, liblinear only supports l2 penalty
    # Use saga for both l1 and l2 (supports multiclass for both)
    penalty = trial.suggest_categorical('penalty', ['l1', 'l2'])
    
    return {
        'C': trial.suggest_float('C', c_range[0], c_range[1], log=True),
        'penalty': penalty,
        'solver': 'saga',  # saga supports multiclass with both l1 and l2
        'max_iter': trial.suggest_int('max_iter', 500, 2000),
        'class_weight': 'balanced',
    }


def _hp_svm_rbf(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for SVM with RBF kernel."""
    if dim == 'high':
        c_range = (0.01, 100)
        gamma_range = (1e-5, 0.1)
    elif dim == 'medium':
        c_range = (0.1, 200)
        gamma_range = (1e-4, 1)
    else:
        c_range = (0.1, 500)
        gamma_range = (1e-4, 5)
    
    # gamma_type is just used to decide whether to use float or string
    gamma_type = trial.suggest_categorical('gamma_type', ['scale', 'auto', 'float'])
    
    params = {
        'C': trial.suggest_float('C', c_range[0], c_range[1], log=True),
        'kernel': 'rbf',
        'class_weight': 'balanced',
        'max_iter': 5000,  # Prevent infinite optimization
    }
    
    # Set gamma based on gamma_type (don't pass gamma_type itself)
    if gamma_type == 'float':
        params['gamma'] = trial.suggest_float('gamma', gamma_range[0], gamma_range[1], log=True)
    else:
        params['gamma'] = gamma_type  # 'scale' or 'auto'
    
    return params


def _hp_svm_linear(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for Linear SVM."""
    if dim == 'high':
        c_range = (1e-4, 5)
    elif dim == 'medium':
        c_range = (1e-3, 20)
    else:
        c_range = (1e-3, 50)
    
    return {
        'C': trial.suggest_float('C', c_range[0], c_range[1], log=True),
        'kernel': 'linear',
        'class_weight': 'balanced',
        'max_iter': 5000,  # Prevent infinite optimization
    }


def _hp_random_forest(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for Random Forest."""
    if dim == 'high':
        max_depth_range = (2, 10)
    elif dim == 'medium':
        max_depth_range = (3, 12)
    else:
        max_depth_range = (3, 15)
    
    return {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', max_depth_range[0], max_depth_range[1]),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
        'class_weight': trial.suggest_categorical('class_weight', ['balanced', 'balanced_subsample']),
    }


def _hp_lightgbm(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for LightGBM."""
    if dim == 'high':
        max_depth_range = (2, 6)
        num_leaves_range = (5, 30)
    elif dim == 'medium':
        max_depth_range = (2, 8)
        num_leaves_range = (5, 40)
    else:
        max_depth_range = (2, 10)
        num_leaves_range = (5, 50)
    
    return {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', max_depth_range[0], max_depth_range[1]),
        'num_leaves': trial.suggest_int('num_leaves', num_leaves_range[0], num_leaves_range[1]),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10, log=True),
        'class_weight': trial.suggest_categorical('class_weight', ['balanced', None]),
        'verbose': -1,
    }


def _hp_knn(trial: 'optuna.Trial', dim: str) -> dict:
    """Hyperparameter space for KNN."""
    if dim == 'high':
        n_neighbors_range = (5, 20)
    elif dim == 'medium':
        n_neighbors_range = (5, 25)
    else:
        n_neighbors_range = (5, 30)
    
    return {
        'n_neighbors': trial.suggest_int('n_neighbors', n_neighbors_range[0], n_neighbors_range[1]),
        'weights': trial.suggest_categorical('weights', ['uniform', 'distance']),
        'metric': trial.suggest_categorical('metric', ['euclidean', 'manhattan', 'minkowski']),
    }
