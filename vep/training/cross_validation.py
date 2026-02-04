"""
Cross-validation strategies for VEP experiments.

This module provides:
- Nested cross-validation with inner HP optimization
- Multi-seed evaluation for robust estimates
- Support for both local and HPC execution
"""

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from joblib import Parallel, delayed
from tqdm import tqdm

from vep.config import DEFAULT_SEEDS, PRIMARY_SEED
from vep.models.registry import get_model, get_hyperparameter_space, AVAILABLE_MODELS

try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

# Suppress sklearn deprecation warnings
warnings.filterwarnings('ignore', message=".*'penalty' was deprecated.*", category=FutureWarning)
warnings.filterwarnings('ignore', message=".*'n_jobs' has no effect.*", category=FutureWarning)


# =============================================================================
# RESULT DATACLASSES
# =============================================================================

@dataclass
class FoldResult:
    """Results from a single CV fold."""
    fold_idx: int
    train_indices: np.ndarray
    test_indices: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    f1_score: float
    best_params: Optional[dict] = None
    cv_score: Optional[float] = None  # Inner CV score


@dataclass
class SeedResult:
    """Results from all folds for a single seed."""
    seed: int
    fold_results: list[FoldResult]
    mean_f1: float
    std_f1: float
    confusion_matrix: np.ndarray
    classification_report: dict


@dataclass
class NestedCVResult:
    """Complete nested CV results across all seeds."""
    model_name: str
    encoding: str
    dataset_name: str
    seed_results: list[SeedResult]
    
    # Aggregate statistics
    overall_mean_f1: float
    overall_std_f1: float
    per_seed_f1: list[float]
    
    # Metadata
    n_samples: int
    n_features: int
    n_outer_folds: int
    n_inner_folds: int
    n_seeds: int
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'model_name': self.model_name,
            'encoding': self.encoding,
            'dataset_name': self.dataset_name,
            'overall_mean_f1': self.overall_mean_f1,
            'overall_std_f1': self.overall_std_f1,
            'per_seed_f1': self.per_seed_f1,
            'n_samples': self.n_samples,
            'n_features': self.n_features,
            'n_outer_folds': self.n_outer_folds,
            'n_inner_folds': self.n_inner_folds,
            'n_seeds': self.n_seeds,
            'timestamp': self.timestamp,
            'seed_results': [
                {
                    'seed': sr.seed,
                    'mean_f1': sr.mean_f1,
                    'std_f1': sr.std_f1,
                    'confusion_matrix': sr.confusion_matrix.tolist(),
                    'classification_report': sr.classification_report,
                }
                for sr in self.seed_results
            ],
        }
    
    def save(self, path: str | Path) -> None:
        """Save results to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


# =============================================================================
# NESTED CROSS-VALIDATION
# =============================================================================

def nested_cross_validation(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str,
    encoding: str = 'ordinal',
    dataset_name: str = 'unknown',
    n_outer_folds: int = 5,
    n_inner_folds: int = 5,
    seeds: list[int] = None,
    n_trials: int = 50,
    n_jobs: int = 1,
    verbose: int = 1,
    save_predictions: bool = True,
) -> NestedCVResult:
    """
    Perform nested cross-validation with hyperparameter optimization.
    
    The outer loop evaluates model performance on held-out test folds.
    The inner loop performs hyperparameter optimization using Optuna.
    Multiple seeds are used for robust performance estimates.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    y : np.ndarray
        Labels (n_samples,)
    model_name : str
        Model to evaluate (e.g., 'logistic_regression', 'svm_rbf')
    encoding : str
        Encoding type (affects HP ranges)
    dataset_name : str
        Name of dataset for logging
    n_outer_folds : int
        Number of outer CV folds
    n_inner_folds : int
        Number of inner CV folds for HP optimization
    seeds : list[int]
        Random seeds for CV splits
    n_trials : int
        Number of Optuna trials per fold
    n_jobs : int
        Parallel jobs (-1 for all cores)
    verbose : int
        Verbosity level
    save_predictions : bool
        Whether to save all predictions
    
    Returns
    -------
    NestedCVResult
        Complete results including all folds and seeds
    """
    if seeds is None:
        seeds = DEFAULT_SEEDS
    
    if not OPTUNA_AVAILABLE:
        raise ImportError("Optuna required for nested CV. Install with: pip install optuna")
    
    n_samples, n_features = X.shape
    seed_results = []
    all_f1_scores = []
    
    # Determine if model needs scaling
    model_config = AVAILABLE_MODELS.get(model_name)
    needs_scaling = model_config.requires_scaling if model_config else True
    
    for seed in (tqdm(seeds, desc="Seeds") if verbose else seeds):
        fold_results = []
        
        # Outer CV
        outer_cv = StratifiedKFold(
            n_splits=n_outer_folds, 
            shuffle=True, 
            random_state=seed
        )
        
        for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Scale if needed
            if needs_scaling:
                scaler = RobustScaler()
                X_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)
            
            # Inner HP optimization
            best_params = _optimize_hyperparameters(
                X_train, y_train,
                model_name=model_name,
                encoding=encoding,
                n_folds=n_inner_folds,
                n_trials=n_trials,
                seed=seed,
                n_jobs=n_jobs,
                verbose=verbose > 1,
            )
            
            # Train final model with best params; allow multi-core here to speed the final fit
            model = get_model(model_name, params=best_params, random_state=seed, n_jobs=n_jobs)
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_test)
            fold_f1 = f1_score(y_test, y_pred, average='macro')
            
            fold_results.append(FoldResult(
                fold_idx=fold_idx,
                train_indices=train_idx,
                test_indices=test_idx,
                y_true=y_test,
                y_pred=y_pred,
                f1_score=fold_f1,
                best_params=best_params,
            ))
        
        # Aggregate fold results
        fold_f1s = [fr.f1_score for fr in fold_results]
        all_y_true = np.concatenate([fr.y_true for fr in fold_results])
        all_y_pred = np.concatenate([fr.y_pred for fr in fold_results])
        
        seed_result = SeedResult(
            seed=seed,
            fold_results=fold_results,
            mean_f1=np.mean(fold_f1s),
            std_f1=np.std(fold_f1s),
            confusion_matrix=confusion_matrix(all_y_true, all_y_pred),
            classification_report=classification_report(
                all_y_true, all_y_pred, output_dict=True
            ),
        )
        seed_results.append(seed_result)
        all_f1_scores.append(seed_result.mean_f1)
    
    # Overall results
    return NestedCVResult(
        model_name=model_name,
        encoding=encoding,
        dataset_name=dataset_name,
        seed_results=seed_results,
        overall_mean_f1=np.mean(all_f1_scores),
        overall_std_f1=np.std(all_f1_scores),
        per_seed_f1=all_f1_scores,
        n_samples=n_samples,
        n_features=n_features,
        n_outer_folds=n_outer_folds,
        n_inner_folds=n_inner_folds,
        n_seeds=len(seeds),
    )


def _optimize_hyperparameters(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str,
    encoding: str,
    n_folds: int,
    n_trials: int,
    seed: int,
    n_jobs: int = 1,
    verbose: bool = False,
) -> dict:
    """Run Optuna optimization for hyperparameters."""
    
    def objective(trial):
        # Get hyperparameters for this trial
        params = get_hyperparameter_space(model_name, trial, encoding)
        
        # Create model
        model = get_model(model_name, params=params, random_state=seed, n_jobs=1)
        
        # Inner CV
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Allow cross-validation folds to parallelize across cores; the model itself stays single-threaded
            scores = cross_val_score(
                model, X, y, cv=cv, scoring='f1_macro', n_jobs=n_jobs
            )
        
        return np.mean(scores)
    
    # Create study with in-memory storage for thread-safety during parallel execution
    sampler = TPESampler(seed=seed)
    storage = optuna.storages.InMemoryStorage()
    study = optuna.create_study(
        direction='maximize',
        sampler=sampler,
        storage=storage,
    )
    
    # Optimize with parallel trials for significant speedup
    # n_jobs controls parallelism; InMemoryStorage ensures thread-safety
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=n_jobs,  # Parallelize trials
        show_progress_bar=verbose,
    )
    
    # Reconstruct params from best trial (to avoid extra Optuna-tracked params)
    best_params = get_hyperparameter_space(model_name, study.best_trial, encoding)
    
    return best_params


# =============================================================================
# SIMPLE CROSS-VALIDATION (for quick evaluation)
# =============================================================================

def simple_cross_validation(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str,
    params: Optional[dict] = None,
    n_folds: int = 5,
    seeds: list[int] = None,
    n_jobs: int = -1,
) -> dict:
    """
    Simple cross-validation without hyperparameter optimization.
    
    Useful for quick evaluation with fixed hyperparameters.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Labels
    model_name : str
        Model to evaluate
    params : dict, optional
        Model hyperparameters
    n_folds : int
        Number of CV folds
    seeds : list[int]
        Random seeds
    n_jobs : int
        Parallel jobs
    
    Returns
    -------
    dict
        Results with mean and std F1 scores
    """
    if seeds is None:
        seeds = DEFAULT_SEEDS
    
    model_config = AVAILABLE_MODELS.get(model_name)
    needs_scaling = model_config.requires_scaling if model_config else True
    
    all_scores = []
    
    for seed in seeds:
        model = get_model(model_name, params=params, random_state=seed)
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        
        if needs_scaling:
            pipeline = Pipeline([
                ('scaler', RobustScaler()),
                ('model', model)
            ])
        else:
            pipeline = model
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = cross_val_score(
                pipeline, X, y, cv=cv, scoring='f1_macro', n_jobs=n_jobs
            )
        
        all_scores.extend(scores)
    
    return {
        'mean_f1': np.mean(all_scores),
        'std_f1': np.std(all_scores),
        'all_scores': all_scores,
        'n_seeds': len(seeds),
        'n_folds': n_folds,
    }
