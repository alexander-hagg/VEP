"""
Cross-validation strategies for VEP experiments.

This module provides:
- Nested cross-validation with inner HP optimization
- Multi-seed evaluation for robust estimates
- Support for both local and HPC execution
"""

from dataclasses import dataclass, field
from typing import Any, Optional, Callable
import gc
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.utils.parallel import Parallel, delayed
from joblib import dump as joblib_dump
from tqdm import tqdm

from vep.config import DEFAULT_SEEDS, PRIMARY_SEED, SPECIES_TRANSFER_SEEDS, PDB_ID
from vep.models.registry import get_model, get_hyperparameter_space, AVAILABLE_MODELS
from vep.training.evaluation import (
    FeatureImportanceAnalyzer,
    FeatureImportanceResult,
    is_tree_model,
)

try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

# Suppress sklearn deprecation and convergence warnings
# These are expected during HP search (solver/max_iter combinations that
# don't converge are simply poor trials — Optuna discards them naturally).
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', message=".*'n_jobs' has no effect.*", category=FutureWarning)
warnings.filterwarnings('ignore', category=ConvergenceWarning)
warnings.filterwarnings('ignore', message=".*lbfgs failed to converge.*", category=UserWarning)
warnings.filterwarnings('ignore', message=".*X does not have valid feature names.*", category=UserWarning)
warnings.filterwarnings('ignore', message=".*batch_size.*clipped.*", category=UserWarning)


# =============================================================================
# Label-encoding note
# =============================================================================
# The species-transfer path receives labels in {0, 1, 2} form
# (``encoder.get_labels(df)`` returns the sklearn-standard encoding
# from the ``vep/features`` encoders; the canonical {-1, 0, 1}
# convention lives only in ``scripts/zooimprovement/``).  This is
# exactly what XGBoost (and every other multi:softprob model) expects,
# so we do not remap.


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
    model_path: Optional[str] = None  # Path to saved model file


@dataclass
class SeedResult:
    """Results from all folds for a single seed."""
    seed: int
    fold_results: list[FoldResult]
    mean_f1: float
    std_f1: float
    confusion_matrix: np.ndarray
    classification_report: dict


# =============================================================================
# SPECIES TRANSFER RESULT DATACLASSES
# =============================================================================

@dataclass
class ConditionFoldResult:
    """Results from a single fold for one training condition."""
    fold_idx: int
    condition: str  # 'human_only', 'mouse_only', 'mixed'
    train_indices: np.ndarray
    test_indices: np.ndarray  # Always human test samples
    y_true: np.ndarray
    y_pred: np.ndarray
    f1_score: float
    best_params: Optional[dict] = None
    n_train_samples: int = 0
    model_path: Optional[str] = None  # Path to saved model file
    # v2 zooimprovement plumbing: per-class F1 (3 floats, canonical
    # order: loss, nne, gof).  Used by --per-class-report to emit
    # delta_f1_LoF / delta_f1_NnE / delta_f1_GoF columns.
    per_class_f1: list[float] = field(
        default_factory=lambda: [float("nan"), float("nan"), float("nan")]
    )


@dataclass
class SpeciesTransferFoldResult:
    """Results from one outer fold with all three training conditions."""
    fold_idx: int
    test_indices: np.ndarray  # Human test sample indices
    human_only: ConditionFoldResult
    mouse_only: ConditionFoldResult
    mixed: ConditionFoldResult


@dataclass
class SpeciesTransferSeedResult:
    """Results from all folds for a single seed in species transfer experiment."""
    seed: int
    fold_results: list[SpeciesTransferFoldResult]

    # Per-condition aggregates
    human_only_f1: float
    human_only_std: float
    mouse_only_f1: float
    mouse_only_std: float
    mixed_f1: float
    mixed_std: float

    # Per-condition confusion matrices (aggregated across folds)
    human_only_confusion: np.ndarray
    mouse_only_confusion: np.ndarray
    mixed_confusion: np.ndarray

    # Per-condition classification reports
    human_only_report: dict
    mouse_only_report: dict
    mixed_report: dict

    # v2 plumbing (--per-class-report): per-fold per-class F1
    # (3 floats per fold, canonical {loss, nne, gof} order), one list
    # per condition.  Populated by _aggregate_species_transfer_seed
    # from the per-fold ``ConditionFoldResult.per_class_f1`` values.
    human_only_per_fold_per_class_f1: list[list[float]] = field(
        default_factory=list
    )
    mouse_only_per_fold_per_class_f1: list[list[float]] = field(
        default_factory=list
    )
    mixed_per_fold_per_class_f1: list[list[float]] = field(
        default_factory=list
    )


@dataclass
class SpeciesTransferResult:
    """Complete species transfer experiment results across all seeds."""
    model_name: str
    encoding: str
    dataset_name: str
    seed_results: list[SpeciesTransferSeedResult]
    
    # Overall statistics per condition (mean across seeds)
    human_only_mean_f1: float
    human_only_std_f1: float
    mouse_only_mean_f1: float
    mouse_only_std_f1: float
    mixed_mean_f1: float
    mixed_std_f1: float
    
    # Per-seed F1 scores for statistical tests
    human_only_per_seed_f1: list[float]
    mouse_only_per_seed_f1: list[float]
    mixed_per_seed_f1: list[float]
    
    # Metadata
    n_human_samples: int
    n_mouse_samples: int
    n_features: int
    n_outer_folds: int
    n_inner_folds: int
    n_seeds: int
    pdb_id: str = PDB_ID
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'model_name': self.model_name,
            'encoding': self.encoding,
            'dataset_name': self.dataset_name,
            # Overall statistics
            'human_only_mean_f1': self.human_only_mean_f1,
            'human_only_std_f1': self.human_only_std_f1,
            'mouse_only_mean_f1': self.mouse_only_mean_f1,
            'mouse_only_std_f1': self.mouse_only_std_f1,
            'mixed_mean_f1': self.mixed_mean_f1,
            'mixed_std_f1': self.mixed_std_f1,
            # Per-seed scores for paired tests
            'human_only_per_seed_f1': self.human_only_per_seed_f1,
            'mouse_only_per_seed_f1': self.mouse_only_per_seed_f1,
            'mixed_per_seed_f1': self.mixed_per_seed_f1,
            # Metadata
            'n_human_samples': self.n_human_samples,
            'n_mouse_samples': self.n_mouse_samples,
            'n_features': self.n_features,
            'n_outer_folds': self.n_outer_folds,
            'n_inner_folds': self.n_inner_folds,
            'n_seeds': self.n_seeds,
            'pdb_id': self.pdb_id,
            'timestamp': self.timestamp,
            # Detailed per-seed results
            'seed_results': [
                {
                    'seed': sr.seed,
                    'human_only_f1': sr.human_only_f1,
                    'human_only_std': sr.human_only_std,
                    'mouse_only_f1': sr.mouse_only_f1,
                    'mouse_only_std': sr.mouse_only_std,
                    'mixed_f1': sr.mixed_f1,
                    'mixed_std': sr.mixed_std,
                    'human_only_confusion': sr.human_only_confusion.tolist(),
                    'mouse_only_confusion': sr.mouse_only_confusion.tolist(),
                    'mixed_confusion': sr.mixed_confusion.tolist(),
                    'human_only_report': sr.human_only_report,
                    'mouse_only_report': sr.mouse_only_report,
                    'mixed_report': sr.mixed_report,
                    # v2 plumbing (--per-class-report): per-fold per-class
                    # F1 (canonical {loss, nne, gof}) for the
                    # ``--per-class-report`` post-loop step in
                    # ``run_species_transfer_comparison``.
                    'human_only_per_fold_per_class_f1': [
                        list(x) for x in sr.human_only_per_fold_per_class_f1
                    ],
                    'mouse_only_per_fold_per_class_f1': [
                        list(x) for x in sr.mouse_only_per_fold_per_class_f1
                    ],
                    'mixed_per_fold_per_class_f1': [
                        list(x) for x in sr.mixed_per_fold_per_class_f1
                    ],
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
    pdb_id: str = PDB_ID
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
            'pdb_id': self.pdb_id,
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
    feature_names: Optional[list[str]] = None,
    compute_feature_importance: bool = False,
    save_models: bool = False,
    output_dir: Optional[str | Path] = None,
) -> tuple['NestedCVResult', Optional['FeatureImportanceResult']]:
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
    feature_names : list[str], optional
        Names of features in X (needed for feature importance analysis)
    compute_feature_importance : bool
        Whether to compute SHAP / built-in feature importance for tree models
    save_models : bool
        Whether to persist each outer-fold model to disk via joblib
    output_dir : str or Path, optional
        Base directory for saved models (required when save_models=True)
    
    Returns
    -------
    tuple[NestedCVResult, FeatureImportanceResult or None]
        Complete results including all folds and seeds, plus optional
        feature importance aggregated across all folds.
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
    
    # Prepare feature importance analyzer (if requested and model is tree-based)
    importance_analyzer: Optional[FeatureImportanceAnalyzer] = None
    if compute_feature_importance:
        if is_tree_model(model_name):
            try:
                importance_analyzer = FeatureImportanceAnalyzer(method='shap')
            except ImportError:
                importance_analyzer = FeatureImportanceAnalyzer(method='builtin')
        else:
            importance_analyzer = FeatureImportanceAnalyzer(method='builtin')
    
    # Prepare model saving directory
    model_save_dir: Optional[Path] = None
    if save_models:
        if output_dir is None:
            raise ValueError("output_dir is required when save_models=True")
        model_save_dir = Path(output_dir) / 'models' / f'{encoding}_{model_name}_{dataset_name}'
        model_save_dir.mkdir(parents=True, exist_ok=True)
    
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
            
            # Optional: save model to disk
            saved_model_path: Optional[str] = None
            if save_models and model_save_dir is not None:
                model_file = model_save_dir / f'seed{seed}_fold{fold_idx}.joblib'
                joblib_dump(model, model_file)
                saved_model_path = str(model_file)
            
            # Optional: compute feature importance
            if importance_analyzer is not None:
                try:
                    importance_analyzer.add_fold_result(model, X_test, feature_names, y_test=y_test)
                except Exception as e:
                    if verbose:
                        print(f"  Warning: feature importance failed for fold {fold_idx}: {e}")
            
            fold_results.append(FoldResult(
                fold_idx=fold_idx,
                train_indices=train_idx,
                test_indices=test_idx,
                y_true=y_test,
                y_pred=y_pred,
                f1_score=fold_f1,
                best_params=best_params,
                model_path=saved_model_path,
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
                all_y_true, all_y_pred, output_dict=True, zero_division=0
            ),
        )
        seed_results.append(seed_result)
        all_f1_scores.append(seed_result.mean_f1)
    
    # Aggregate feature importance across folds (if computed)
    importance_result: Optional[FeatureImportanceResult] = None
    if importance_analyzer is not None and importance_analyzer._fold_importances:
        try:
            importance_result = importance_analyzer.aggregate(
                model_name=model_name, encoding=encoding
            )
        except Exception as e:
            if verbose:
                print(f"  Warning: feature importance aggregation failed: {e}")
    
    # Overall results
    nested_cv_result = NestedCVResult(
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
    return (nested_cv_result, importance_result)


# =============================================================================
# HELPERS
# =============================================================================

# Module-level set tracking which "dropping sample_weight" warnings
# have already been printed in this process.  The warning is
# informational only; we don't want it once per inner fold
# (= thousands of times across a full v2 species-transfer + ablation
# run), so we deduplicate by (class name) at module scope.  Tests
# can reset this set via ``_reset_sample_weight_warnings()``.
_SAMPLE_WEIGHT_WARNED: set[str] = set()


def _warn_sample_weight_dropped_once(class_name: str, detail: str) -> None:
    """Print a one-time ``[vep] dropping sample_weight for <class>`` line.

    Called from ``_route_fit_kwargs_to_pipeline`` whenever it has to
    drop ``sample_weight`` because the target estimator's ``fit``
    does not accept it.  Without this deduplication, the same line
    would be printed for every Optuna trial × inner fold × condition
    in the v2 nested CV (= thousands of identical lines per run).
    """
    import sys as _sys
    if class_name in _SAMPLE_WEIGHT_WARNED:
        return
    _SAMPLE_WEIGHT_WARNED.add(class_name)
    print(
        f"[vep] dropping sample_weight for {class_name} ({detail})",
        file=_sys.stderr, flush=True,
    )


def _reset_sample_weight_warnings() -> None:
    """Test helper: clear the deduplication set so warnings re-fire."""
    _SAMPLE_WEIGHT_WARNED.clear()


def _step_accepts_sample_weight(step) -> bool:
    """Return True iff ``step.fit`` declares a ``sample_weight`` kwarg.

    The check is per-step (and per-installation) because not every
    classifier in this registry's v2 path accepts ``sample_weight``
    in its ``fit`` method:

    * ``KNeighborsClassifier.fit`` does **not** accept
      ``sample_weight`` in any released sklearn version (verified
      against sklearn 1.8.0, 2026-06-16).  The KNN API exposes only
      the ``weights`` constructor parameter, which controls
      *prediction-time* distance weighting, not training-time sample
      weighting.  Passing ``sample_weight`` therefore raises
      ``TypeError: KNeighborsClassifier.fit() got an unexpected
      keyword argument 'sample_weight'``.
    * ``MLPClassifier.fit`` accepts ``sample_weight`` from
      sklearn 1.3+.
    * The gradient boosters (XGBoost / LightGBM / CatBoost) have
      always accepted ``sample_weight``.

    We therefore probe the actual ``fit`` signature on the running
    installation and drop ``sample_weight`` for any estimator that
    does not accept it, matching the v1 fallback semantics
    ("silently no-op for KNN and emit a log line").
    """
    import inspect
    try:
        sig = inspect.signature(step.fit)
    except (AttributeError, TypeError, ValueError):
        return False
    return "sample_weight" in sig.parameters


def _route_fit_kwargs_to_pipeline(estimator, fit_kwargs):
    """Remap top-level fit kwargs to the stepname__parameter syntax
    that ``sklearn.pipeline.Pipeline`` requires in sklearn 1.5+ AND
    drop kwargs the final step doesn't accept (so we stay
    forward- and backward-compatible across sklearn versions).

    sklearn 1.5+ removed the implicit routing of ``sample_weight``
    (and any other classifier-level fit kwarg) through to the
    final Pipeline step.  Calling ``Pipeline.fit(X, y, sample_weight=w)``
    now raises::

        ValueError: Pipeline.fit does not accept the sample_weight
        parameter. You can pass parameters to specific steps of your
        pipeline using the stepname__parameter format, e.g.
        ``Pipeline.fit(X, y, logisticregression__sample_weight=sample_weight)``.

    Separately, ``KNeighborsClassifier.fit`` does not accept
    ``sample_weight`` in any released sklearn version (verified
    against sklearn 1.8.0, 2026-06-16) — only the ``weights``
    constructor parameter exists, and that controls *prediction-time*
    distance weighting, not training-time sample weighting.  We
    probe the final step's signature and drop ``sample_weight`` if
    it is not accepted, matching the v1 fallback semantics
    ("silently no-op for KNN and emit a log line").  If genuine
    class weighting is needed for KNN, use ``imblearn`` (e.g.
    ``RandomOverSampler`` / ``SMOTE`` variants) wrapped in a
    Pipeline *before* the KNN, or use the ``smotenc`` /
    ``smote_tomek`` branches of ``make_sample_weight_fn``.

    For a bare estimator (XGBoost, LightGBM, CatBoost, MLP, …) the
    kwargs are returned unchanged (after the per-step signature
    check).

    Parameters
    ----------
    estimator : object
        The estimator that will be ``fit(...)``.
    fit_kwargs : dict
        The kwargs to pass to ``fit``.  Currently only
        ``sample_weight`` is recognised; the function is a no-op for
        any other key (those are still passed through unchanged).

    Returns
    -------
    dict
        ``fit_kwargs`` with ``sample_weight`` renamed to
        ``<last_step_name>__sample_weight`` when ``estimator`` is a
        ``Pipeline`` AND the final step accepts it; otherwise
        ``sample_weight`` is dropped (with a one-line stderr log).
        Other keys are passed through unchanged.
    """
    if not fit_kwargs:
        return dict(fit_kwargs)
    out = dict(fit_kwargs)
    if isinstance(estimator, Pipeline):
        last_step_name, last_step = estimator.steps[-1]
        accepts = _step_accepts_sample_weight(last_step)
        if not accepts and "sample_weight" in out:
            _warn_sample_weight_dropped_once(
                type(last_step).__name__,
                "KNeighborsClassifier.fit() does not accept "
                "sample_weight; the v2 --imbalance inverse strategy "
                "is a no-op for this estimator.  Use imblearn for "
                "KNN-style class weighting if needed.",
            )
            out.pop("sample_weight", None)
        elif "sample_weight" in out:
            sw = out.pop("sample_weight")
            out[f"{last_step_name}__sample_weight"] = sw
    else:
        # Bare estimator — only drop sample_weight if the signature
        # also rejects it (defence-in-depth for older sklearn).
        if not _step_accepts_sample_weight(estimator) and "sample_weight" in out:
            _warn_sample_weight_dropped_once(
                type(estimator).__name__,
                f"{type(estimator).__name__}.fit() does not accept sample_weight",
            )
            out.pop("sample_weight", None)
    return out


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
    scoring: str = "f1_macro",
    fit_kwargs_fn: Optional[Callable] = None,
) -> dict:
    """Run Optuna optimization for hyperparameters.

    Parallelism strategy
    --------------------
    We parallelise at exactly **one** level to avoid nested fork-bombs:
    - Optuna trials run **sequentially** (n_jobs=1).
    - For most models: ``cross_val_score`` distributes CV folds across
      ``min(n_jobs, n_folds)`` workers; each model is single-threaded.
    - For models with native C++ thread pools that segfault under fork()
      (CatBoost): ``cross_val_score`` runs **sequentially** (n_jobs=1)
      and the model uses its own ``thread_count`` for parallelism.

    This avoids CatBoost's C++ runtime crash when loky forks the process.
    """
    n_feats = X.shape[1]
    # Models whose C++ runtimes segfault when forked by loky
    _NATIVE_THREAD_MODELS = {'catboost'}

    if model_name in _NATIVE_THREAD_MODELS:
        # No forking — let the model's own thread pool handle parallelism
        cv_n_jobs = 1
        model_n_jobs = n_jobs
    else:
        # Fork CV folds across workers; model stays single-threaded
        cv_n_jobs = min(n_jobs, n_folds)
        model_n_jobs = 1
    
    def objective(trial):
        # Get hyperparameters for this trial
        params = get_hyperparameter_space(model_name, trial, encoding, n_features=n_feats)

        # Create model — use model_n_jobs for native-thread models, 1 otherwise
        model = get_model(model_name, params=params, random_state=seed, n_jobs=model_n_jobs)

        # Inner CV — manual loop (not ``cross_val_score``) so we can
        # thread ``sample_weight`` through ``model.fit(...)`` on every
        # fold.  ``cross_val_score``'s ``fit_params`` kwarg was removed
        # in sklearn 1.3+; doing it manually is forward-compatible.
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

        # Compute the per-fit kwargs (e.g. sample_weight) once per
        # trial so the HPs are tuned under the same weighting the final
        # model is trained with.  Without this, ``inverse`` class
        # weighting + ``f1_macro`` inner objective produces degenerate
        # HPs (model never predicts the minority class).
        fit_kwargs: dict = {}
        if fit_kwargs_fn is not None:
            try:
                fit_kwargs = fit_kwargs_fn(X, y) or {}
            except Exception:
                fit_kwargs = {}

        from sklearn.base import clone as _clone
        from sklearn.metrics import f1_score as _f1_inner

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores = []
            for tr_idx, val_idx in cv.split(X, y):
                m = _clone(model)
                # ``fit_kwargs_fn`` is called per-fold with the fold's
                # training data so the ``sample_weight`` array length
                # matches the number of samples being fit.  Calling
                # it once with the full ``y`` (and then re-using the
                # weight array on every fold) would produce a shape
                # mismatch.
                fold_fit_kwargs: dict = {}
                if fit_kwargs_fn is not None:
                    try:
                        fold_fit_kwargs = (
                            fit_kwargs_fn(X[tr_idx], y[tr_idx]) or {}
                        )
                    except Exception:
                        fold_fit_kwargs = {}
                try:
                    # sklearn 1.5+ removed implicit ``sample_weight``
                    # routing through ``Pipeline.fit``; remap to the
                    # stepname__parameter syntax for Pipeline models
                    # (KNN is the only Pipeline model in v2; see
                    # ``_route_fit_kwargs_to_pipeline``).
                    m.fit(
                        X[tr_idx], y[tr_idx],
                        **_route_fit_kwargs_to_pipeline(m, fold_fit_kwargs),
                    )
                    preds = m.predict(X[val_idx])
                    if _SKLEARN_SCORING == "f1_macro":
                        score = _f1_inner(
                            y[val_idx], preds, average="macro", zero_division=0
                        )
                    elif _SKLEARN_SCORING == "accuracy":
                        score = float((y[val_idx] == preds).mean())
                    elif _SKLEARN_SCORING == "balanced_accuracy":
                        from sklearn.metrics import balanced_accuracy_score as _bas
                        score = _bas(y[val_idx], preds)
                    else:
                        score = _f1_inner(
                            y[val_idx], preds, average="macro", zero_division=0
                        )
                    # NaN safety: if the model returned NaN predictions
                    # (e.g. KNN distance was NaN on an all-NaN test
                    # column) the F1 macro with zero_division=0 is
                    # still NaN because the per-class sums are NaN.
                    # Treat the fold as failed so Optuna's "value nan
                    # is not acceptable" warning can be tracked down
                    # via the per-fold log below.
                    if not np.isfinite(score):
                        raise ValueError(
                            f"Non-finite score {score!r} from "
                            f"{model_name}/{encoding} on inner fold "
                            f"(preds[:5]={np.asarray(preds).ravel()[:5]!r}, "
                            f"y_true[:5]={y[val_idx][:5]!r})"
                        )
                    scores.append(float(score))
                except Exception as _exc:
                    # Surface the real per-fold exception in the .err log
                    # so the next smoke run makes the KNN / MLP / NB
                    # root cause visible (was previously swallowed by
                    # the bare ``except Exception``).  Print to stderr
                    # directly because the surrounding
                    # ``warnings.catch_warnings(simplefilter='ignore')``
                    # block would suppress ``warnings.warn``.
                    import sys as _sys
                    import traceback as _tb
                    print(
                        f"[vep] inner-fold failure for "
                        f"{model_name}/{encoding}: "
                        f"{type(_exc).__name__}: {_exc}",
                        file=_sys.stderr, flush=True,
                    )
                    _tb.print_exc(file=_sys.stderr)
                    scores.append(float("nan"))
            mean_score = float(np.nanmean(scores)) if scores else float("nan")

        return mean_score

    # Map the high-level inner_metric name to a sklearn cross_val_score
    # scoring string + the Optuna direction.  ``mlogloss`` is a v1
    # fallback: the v1 path used ``f1_macro`` hard-coded (because some
    # models like SVC with ``probability=False`` don't expose
    # ``predict_proba`` for ``neg_log_loss``), and the v1 default is
    # meant to be a one-line rollback, not a behaviour change.
    if scoring in ("mlogloss", "neg_log_loss"):
        _SKLEARN_SCORING = "f1_macro"
        _direction = "maximize"
    elif scoring in ("f1_macro", "macro_f1"):
        _SKLEARN_SCORING = "f1_macro"
        _direction = "maximize"
    elif scoring == "accuracy":
        _SKLEARN_SCORING = "accuracy"
        _direction = "maximize"
    elif scoring == "balanced_accuracy":
        _SKLEARN_SCORING = "balanced_accuracy"
        _direction = "maximize"
    else:
        _SKLEARN_SCORING = scoring
        _direction = "maximize"

    # Create study with in-memory storage
    sampler = TPESampler(seed=seed)
    storage = optuna.storages.InMemoryStorage()
    study = optuna.create_study(
        direction=_direction,
        sampler=sampler,
        storage=storage,
    )
    
    # Sequential Optuna trials — parallelism happens inside cross_val_score
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(
        objective,
        n_trials=n_trials,
        n_jobs=1,
        show_progress_bar=verbose,
    )

    # Reconstruct params from best trial (to avoid extra Optuna-tracked params).
    # Guard against empty studies (all trials failed): the previous behaviour
    # was a misleading ``ValueError: No trials are completed yet.`` from
    # ``study.best_trial`` that hid the per-trial root cause.  Surface a
    # clear error that points the user at the .err log instead.
    n_complete = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    if n_complete == 0:
        n_total = len(study.trials)
        raise RuntimeError(
            f"All {n_total} Optuna trials failed for {model_name}/{encoding}; "
            f"see previous warnings in the .err log for the per-trial root cause. "
            f"Falling back to default hyperparameters is not yet implemented."
        )
    best_params = get_hyperparameter_space(model_name, study.best_trial, encoding, n_features=n_feats)

    # Free Optuna study and all trial objects (including cloned C++ models)
    del study, storage, sampler
    gc.collect()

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


# =============================================================================
# SPECIES TRANSFER CROSS-VALIDATION
# =============================================================================

def species_transfer_cv(
    X: np.ndarray,
    y: np.ndarray,
    species: np.ndarray,
    model_name: str,
    encoding: str = 'ordinal',
    dataset_name: str = 'unknown',
    n_outer_folds: int = 5,
    n_inner_folds: int = 5,
    seeds: list[int] = None,
    n_trials: int = 50,
    n_jobs: int = 1,
    verbose: int = 1,
    feature_names: Optional[list[str]] = None,
    compute_feature_importance: bool = False,
    save_models: bool = False,
    output_dir: Optional[str | Path] = None,
    groups: Optional[np.ndarray] = None,
    fit_kwargs_fn: Optional[Callable] = None,
    inner_metric: str = "mlogloss",
) -> tuple[SpeciesTransferResult, Optional[dict[str, FeatureImportanceResult]]]:
    """
    Species transfer cross-validation experiment.
    
    Tests three training conditions on the same human test folds:
    1. Human-only: Train on human data only
    2. Mouse-only: Train on mouse data only (cross-species transfer)
    3. Mixed: Train on human + mouse data (augmentation hypothesis)
    
    The key insight is that all three conditions are evaluated on identical
    human test samples, enabling fair paired comparison.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    y : np.ndarray
        Labels (n_samples,)
    species : np.ndarray
        Species labels ('human' or 'mouse') for each sample
    model_name : str
        Model to evaluate (e.g., 'random_forest', 'lightgbm')
    encoding : str
        Encoding type (affects HP ranges)
    dataset_name : str
        Name of dataset for logging
    n_outer_folds : int
        Number of outer CV folds (on human data)
    n_inner_folds : int
        Number of inner CV folds for HP optimization
    seeds : list[int]
        Random seeds for CV splits (default: 10 seeds)
    n_trials : int
        Number of Optuna trials per fold
    n_jobs : int
        Parallel jobs (-1 for all cores)
    verbose : int
        Verbosity level
    feature_names : list[str], optional
        Feature names for importance analysis
    compute_feature_importance : bool
        Whether to compute feature importance
    save_models : bool
        Whether to save trained models to disk
    output_dir : str or Path, optional
        Directory to save models (required if save_models=True)
    groups : np.ndarray, optional
        Group keys for StratifiedGroupKFold.  When provided, the outer
        CV is performed with ``StratifiedGroupKFold`` (e.g. for the v2
        ``--cv-splitter stratified_group_position`` knob).  When ``None``,
        the v1 plain ``StratifiedKFold`` is used.  Defaults to ``None``.
    fit_kwargs_fn : callable, optional
        ``(X, y) -> dict`` of extra kwargs passed to ``model.fit(...)``
        on the training split of every condition.  Used by the v2
        ``--imbalance inverse`` knob to thread ``sample_weight`` into
        the fit.  ``None`` = v1 default (no class weighting).  Caller
        is responsible for catching the ``TypeError`` for models that
        don't accept ``sample_weight``.
    inner_metric : str
        One of ``'mlogloss'`` (v1 default), ``'macro_f1'`` (v2 default),
        ``'accuracy'``, ``'balanced_accuracy'``.  The Optuna inner
        objective.  Translated to a sklearn ``cross_val_score`` scoring
        string.  ``'mlogloss'`` is mapped to ``'f1_macro'`` for
        backwards-compat because the original (v1) hard-coded behaviour
        used ``f1_macro`` and the v1 path is meant to be a one-line
        rollback, not a behaviour change.

    Returns
    -------
    tuple[SpeciesTransferResult, Optional[dict[str, FeatureImportanceResult]]]
        A tuple of (species_transfer_result, importance_dict).
        importance_dict maps condition name to FeatureImportanceResult;
        None if importance was not computed.
    """
    if seeds is None:
        seeds = SPECIES_TRANSFER_SEEDS  # Default to 10 seeds
    
    if not OPTUNA_AVAILABLE:
        raise ImportError("Optuna required for species transfer CV. Install with: pip install optuna")
    
    # Validate species array
    if not isinstance(species, np.ndarray):
        species = np.array(species)
    
    # Identify human and mouse indices
    human_mask = species == 'human'
    mouse_mask = species == 'mouse'
    
    human_indices = np.where(human_mask)[0]
    mouse_indices = np.where(mouse_mask)[0]
    
    n_human = len(human_indices)
    n_mouse = len(mouse_indices)
    n_features = X.shape[1]
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"SPECIES TRANSFER EXPERIMENT")
        print(f"{'='*70}")
        print(f"Model: {model_name}")
        print(f"Encoding: {encoding}")
        print(f"Dataset: {dataset_name}")
        print(f"Human samples: {n_human}")
        print(f"Mouse samples: {n_mouse}")
        print(f"Features: {n_features}")
        print(f"Seeds: {len(seeds)}")
        print(f"Outer folds: {n_outer_folds}")
        print(f"Inner folds: {n_inner_folds}")
        print(f"{'='*70}\n")
    
    # Get model configuration
    model_config = AVAILABLE_MODELS.get(model_name)
    needs_scaling = model_config.requires_scaling if model_config else True
    
    # ---- Feature importance analyzers (one per condition) ----
    condition_analyzers: dict[str, Optional[FeatureImportanceAnalyzer]] = {
        'human_only': None, 'mouse_only': None, 'mixed': None,
    }
    if compute_feature_importance and feature_names is not None:
        for cond in condition_analyzers:
            condition_analyzers[cond] = FeatureImportanceAnalyzer(
                method='shap' if is_tree_model(model_name) else 'builtin',
            )
    
    # ---- Model save directory ----
    model_save_dir: Optional[Path] = None
    if save_models and output_dir is not None:
        model_save_dir = Path(output_dir) / 'models' / f'{model_name}_{encoding}_{dataset_name}'
        model_save_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract human and mouse data
    X_human = X[human_indices]
    y_human = y[human_indices]
    X_mouse = X[mouse_indices]
    y_mouse = y[mouse_indices]
    
    # ---- Decide parallelism strategy ─────────────────────────────
    # When feature importance is NOT needed, seeds are independent
    # and can be run in parallel, giving up to len(seeds)× speedup.
    can_parallel_seeds = not compute_feature_importance
    if can_parallel_seeds and n_jobs > 1 and len(seeds) > 1:
        n_parallel_seeds = min(len(seeds), n_jobs)
        n_jobs_inner = max(1, n_jobs // n_parallel_seeds)
        if verbose:
            print(f"  Parallel seeds: {n_parallel_seeds} "
                  f"(inner n_jobs={n_jobs_inner})")
        raw = Parallel(n_jobs=n_parallel_seeds)(
            delayed(_process_single_seed)(
                seed=seed,
                X_human=X_human,
                y_human=y_human,
                X_mouse=X_mouse,
                y_mouse=y_mouse,
                human_indices=human_indices,
                model_name=model_name,
                encoding=encoding,
                n_outer_folds=n_outer_folds,
                n_inner_folds=n_inner_folds,
                n_trials=n_trials,
                n_jobs=n_jobs_inner,
                needs_scaling=needs_scaling,
                verbose=max(0, verbose - 1),
                feature_names=feature_names,
                save_models=save_models,
                model_save_dir=model_save_dir,
                groups=groups,
                fit_kwargs_fn=fit_kwargs_fn,
                inner_metric=inner_metric,
            )
            for seed in seeds
        )
        seed_results = list(raw)
    else:
        # Sequential path (original behaviour) — needed when
        # FeatureImportanceAnalyzer accumulates across seeds.
        n_jobs_inner = n_jobs
        seed_results = []
        for seed in (tqdm(seeds, desc="Seeds") if verbose else seeds):
            sr = _process_single_seed(
                seed=seed,
                X_human=X_human,
                y_human=y_human,
                X_mouse=X_mouse,
                y_mouse=y_mouse,
                human_indices=human_indices,
                model_name=model_name,
                encoding=encoding,
                n_outer_folds=n_outer_folds,
                n_inner_folds=n_inner_folds,
                n_trials=n_trials,
                n_jobs=n_jobs_inner,
                needs_scaling=needs_scaling,
                verbose=verbose > 1,
                feature_names=feature_names,
                save_models=save_models,
                model_save_dir=model_save_dir,
                importance_analyzers=condition_analyzers,
                groups=groups,
                fit_kwargs_fn=fit_kwargs_fn,
                inner_metric=inner_metric,
            )
            seed_results.append(sr)
            if verbose:
                print(f"  Seed {seed}: Human-only={sr.human_only_f1:.4f}, "
                      f"Mouse-only={sr.mouse_only_f1:.4f}, "
                      f"Mixed={sr.mixed_f1:.4f}")
    
    # Aggregate across seeds
    human_only_scores = [sr.human_only_f1 for sr in seed_results]
    mouse_only_scores = [sr.mouse_only_f1 for sr in seed_results]
    mixed_scores = [sr.mixed_f1 for sr in seed_results]
    
    result = SpeciesTransferResult(
        model_name=model_name,
        encoding=encoding,
        dataset_name=dataset_name,
        seed_results=seed_results,
        human_only_mean_f1=np.mean(human_only_scores),
        human_only_std_f1=np.std(human_only_scores),
        mouse_only_mean_f1=np.mean(mouse_only_scores),
        mouse_only_std_f1=np.std(mouse_only_scores),
        mixed_mean_f1=np.mean(mixed_scores),
        mixed_std_f1=np.std(mixed_scores),
        human_only_per_seed_f1=human_only_scores,
        mouse_only_per_seed_f1=mouse_only_scores,
        mixed_per_seed_f1=mixed_scores,
        n_human_samples=n_human,
        n_mouse_samples=n_mouse,
        n_features=n_features,
        n_outer_folds=n_outer_folds,
        n_inner_folds=n_inner_folds,
        n_seeds=len(seeds),
    )
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"SPECIES TRANSFER RESULTS")
        print(f"{'='*70}")
        print(f"Human-only:  {result.human_only_mean_f1:.4f} ± {result.human_only_std_f1:.4f}")
        print(f"Mouse-only:  {result.mouse_only_mean_f1:.4f} ± {result.mouse_only_std_f1:.4f}")
        print(f"Mixed:       {result.mixed_mean_f1:.4f} ± {result.mixed_std_f1:.4f}")
        print(f"{'='*70}\n")
    
    # Aggregate feature importance per condition
    importance_dict: Optional[dict[str, FeatureImportanceResult]] = None
    if any(a is not None for a in condition_analyzers.values()):
        importance_dict = {}
        for cond, analyzer in condition_analyzers.items():
            if analyzer is not None and analyzer._fold_importances:
                try:
                    importance_dict[cond] = analyzer.aggregate(
                        model_name=model_name, encoding=encoding,
                    )
                except Exception as e:
                    if verbose:
                        print(f"  Warning: importance aggregation failed for {cond}: {e}")
    
    return (result, importance_dict)


# ── Per-seed worker (extracted for parallel dispatch) ─────────────────
def _process_single_seed(
    seed: int,
    X_human: np.ndarray,
    y_human: np.ndarray,
    X_mouse: np.ndarray,
    y_mouse: np.ndarray,
    human_indices: np.ndarray,
    model_name: str,
    encoding: str,
    n_outer_folds: int,
    n_inner_folds: int,
    n_trials: int,
    n_jobs: int,
    needs_scaling: bool,
    verbose: bool = False,
    feature_names: Optional[list[str]] = None,
    save_models: bool = False,
    model_save_dir: Optional[Path] = None,
    importance_analyzers: Optional[dict[str, Optional[FeatureImportanceAnalyzer]]] = None,
    groups: Optional[np.ndarray] = None,
    fit_kwargs_fn: Optional[Callable] = None,
    inner_metric: str = "mlogloss",
) -> SpeciesTransferSeedResult:
    """Run all outer folds × conditions for a single seed.

    When called from the parallel (no-importance) path,
    ``importance_analyzers`` is ``None`` and no importance data
    is accumulated.  When called sequentially with importance,
    the shared ``importance_analyzers`` dict is passed in so
    that ``add_fold_result`` is called in-order.
    """
    fold_results: list[SpeciesTransferFoldResult] = []

    # Pick outer CV splitter: StratifiedGroupKFold if `groups` is
    # provided (e.g. v2 --cv-splitter stratified_group_position), else
    # the v1 plain StratifiedKFold.  ``groups`` is indexed against the
    # *full* dataset (not just the human subset), so we slice it to
    # ``human_indices`` before handing it to ``split(...)``.
    if groups is not None:
        outer_cv = StratifiedGroupKFold(
            n_splits=n_outer_folds, shuffle=True, random_state=seed
        )
        human_groups = groups[human_indices]
        fold_splits = outer_cv.split(X_human, y_human, groups=human_groups)
    else:
        outer_cv = StratifiedKFold(
            n_splits=n_outer_folds, shuffle=True, random_state=seed
        )
        fold_splits = outer_cv.split(X_human, y_human)

    for fold_idx, (human_train_idx, human_test_idx) in enumerate(fold_splits):
        X_test = X_human[human_test_idx]
        y_test = y_human[human_test_idx]
        test_original_indices = human_indices[human_test_idx]

        if verbose:
            print(f"\n  Seed {seed}, Fold {fold_idx}: "
                  f"{len(human_test_idx)} human test samples")

        # ===== CONDITION 1: Human-only =====
        X_train_human = X_human[human_train_idx]
        y_train_human = y_human[human_train_idx]

        imp_human = (importance_analyzers or {}).get('human_only')
        human_only_result = _train_and_evaluate_condition(
            X_train=X_train_human, y_train=y_train_human,
            X_test=X_test, y_test=y_test,
            model_name=model_name, encoding=encoding,
            condition='human_only', fold_idx=fold_idx,
            test_indices=test_original_indices,
            n_inner_folds=n_inner_folds, n_trials=n_trials,
            seed=seed, n_jobs=n_jobs,
            needs_scaling=needs_scaling, verbose=verbose,
            importance_analyzer=imp_human,
            feature_names=feature_names,
            save_models=save_models, model_save_dir=model_save_dir,
            fit_kwargs_fn=fit_kwargs_fn,
            inner_metric=inner_metric,
        )

        # ===== CONDITION 2: Mouse-only =====
        imp_mouse = (importance_analyzers or {}).get('mouse_only')
        mouse_only_result = _train_and_evaluate_condition(
            X_train=X_mouse, y_train=y_mouse,
            X_test=X_test, y_test=y_test,
            model_name=model_name, encoding=encoding,
            condition='mouse_only', fold_idx=fold_idx,
            test_indices=test_original_indices,
            n_inner_folds=n_inner_folds, n_trials=n_trials,
            seed=seed, n_jobs=n_jobs,
            needs_scaling=needs_scaling, verbose=verbose,
            importance_analyzer=imp_mouse,
            feature_names=feature_names,
            save_models=save_models, model_save_dir=model_save_dir,
            fit_kwargs_fn=fit_kwargs_fn,
            inner_metric=inner_metric,
        )

        # ===== CONDITION 3: Mixed (Human train + ALL Mouse) =====
        X_train_mixed = np.vstack([X_train_human, X_mouse])
        y_train_mixed = np.concatenate([y_train_human, y_mouse])

        imp_mixed = (importance_analyzers or {}).get('mixed')
        mixed_result = _train_and_evaluate_condition(
            X_train=X_train_mixed, y_train=y_train_mixed,
            X_test=X_test, y_test=y_test,
            model_name=model_name, encoding=encoding,
            condition='mixed', fold_idx=fold_idx,
            test_indices=test_original_indices,
            n_inner_folds=n_inner_folds, n_trials=n_trials,
            seed=seed, n_jobs=n_jobs,
            needs_scaling=needs_scaling, verbose=verbose,
            importance_analyzer=imp_mixed,
            feature_names=feature_names,
            save_models=save_models, model_save_dir=model_save_dir,
            fit_kwargs_fn=fit_kwargs_fn,
            inner_metric=inner_metric,
        )

        fold_results.append(SpeciesTransferFoldResult(
            fold_idx=fold_idx,
            test_indices=test_original_indices,
            human_only=human_only_result,
            mouse_only=mouse_only_result,
            mixed=mixed_result,
        ))

    return _aggregate_species_transfer_seed(seed, fold_results)


def _train_and_evaluate_condition(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    encoding: str,
    condition: str,
    fold_idx: int,
    test_indices: np.ndarray,
    n_inner_folds: int,
    n_trials: int,
    seed: int,
    n_jobs: int,
    needs_scaling: bool,
    verbose: bool = False,
    importance_analyzer: Optional[FeatureImportanceAnalyzer] = None,
    feature_names: Optional[list[str]] = None,
    save_models: bool = False,
    model_save_dir: Optional[Path] = None,
    fit_kwargs_fn: Optional[Callable] = None,
    inner_metric: str = "mlogloss",
) -> ConditionFoldResult:
    """
    Train a model on given training data and evaluate on test data.
    
    This is a helper function for species_transfer_cv that handles
    one training condition (human-only, mouse-only, or mixed).
    """
    # Make copies to avoid modifying original data
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    # Scale if needed
    if needs_scaling:
        scaler = RobustScaler()
        X_train_scaled = scaler.fit_transform(X_train_scaled)
        X_test_scaled = scaler.transform(X_test_scaled)

    # y_train is already in {0, 1, 2} form (the convention used by
    # ``vep/features`` encoders and consumed by every model including
    # XGBoost); see the label-encoding note at the top of this file.

    # Distribute parallelism: avoid forking C++ models that segfault under fork()
    _NATIVE_THREAD_MODELS = {'catboost'}

    if model_name in _NATIVE_THREAD_MODELS:
        cv_n_jobs = 1
        model_threads = n_jobs
    else:
        cv_n_jobs = min(n_jobs, n_inner_folds)
        model_threads = max(1, n_jobs // cv_n_jobs)

    # Inner HP optimization
    best_params = _optimize_hyperparameters(
        X_train_scaled, y_train,
        model_name=model_name,
        encoding=encoding,
        n_folds=n_inner_folds,
        n_trials=n_trials,
        seed=seed,
        n_jobs=n_jobs,
        verbose=verbose,
        scoring=inner_metric,
        fit_kwargs_fn=fit_kwargs_fn,
    )

    # Train final model — use bounded thread count to avoid oversubscription
    model = get_model(model_name, params=best_params, random_state=seed, n_jobs=model_threads)
    # fit_kwargs_fn is the v2 --imbalance hook: it returns a dict of extra
    # kwargs (e.g. sample_weight) to pass to model.fit.  None = v1 default
    # (no class weighting).
    fit_kwargs: dict = {}
    if fit_kwargs_fn is not None:
        try:
            fit_kwargs = fit_kwargs_fn(X_train_scaled, y_train) or {}
        except TypeError as exc:
            # Some models don't accept sample_weight; the driver should warn.
            if verbose:
                print(f"    Warning: fit_kwargs_fn failed for {condition}: {exc}")
            fit_kwargs = {}
    # sklearn 1.5+ removed implicit ``sample_weight`` routing through
    # ``Pipeline.fit``; remap to the stepname__parameter syntax for
    # Pipeline models (KNN is the only Pipeline model in v2; see
    # ``_route_fit_kwargs_to_pipeline``).
    model.fit(
        X_train_scaled, y_train,
        **_route_fit_kwargs_to_pipeline(model, fit_kwargs),
    )
    
    # Predict on human test set
    y_pred = model.predict(X_test_scaled)
    fold_f1 = f1_score(y_test, y_pred, average='macro')
    
    # Optional: save model to disk
    saved_model_path: Optional[str] = None
    if save_models and model_save_dir is not None:
        model_file = model_save_dir / f'{condition}_seed{seed}_fold{fold_idx}.joblib'
        joblib_dump(model, model_file)
        saved_model_path = str(model_file)
    
    # Optional: compute feature importance
    if importance_analyzer is not None:
        try:
            importance_analyzer.add_fold_result(model, X_test_scaled, feature_names, y_test=y_test)
        except Exception as e:
            if verbose:
                print(f"    Warning: feature importance failed for {condition} fold {fold_idx}: {e}")
    
    if verbose:
        print(f"    {condition}: F1={fold_f1:.4f} (train={len(y_train)}, test={len(y_test)})")
    
    # Free model and scaler to release C++ memory pools (CatBoost/XGBoost/LightGBM)
    del model
    if needs_scaling:
        del scaler
    del X_train_scaled, X_test_scaled
    gc.collect()
    
    # v2 plumbing: compute per-class F1 (canonical {loss, nne, gof} order)
    # so the --per-class-report step can emit delta_f1_LoF / NnE / GoF.
    from sklearn.metrics import f1_score as _f1
    try:
        _per_class = _f1(
            y_test, y_pred, average=None, labels=[-1, 0, 1], zero_division=0
        ).tolist()
    except Exception:
        _per_class = [float("nan"), float("nan"), float("nan")]

    return ConditionFoldResult(
        fold_idx=fold_idx,
        condition=condition,
        train_indices=np.array([]),  # Not tracking full train indices for memory
        test_indices=test_indices,
        y_true=y_test,
        y_pred=y_pred,
        f1_score=fold_f1,
        best_params=best_params,
        n_train_samples=len(y_train),
        model_path=saved_model_path,
        per_class_f1=_per_class,
    )


def _aggregate_species_transfer_seed(
    seed: int,
    fold_results: list[SpeciesTransferFoldResult],
) -> SpeciesTransferSeedResult:
    """Aggregate fold results for a single seed in species transfer experiment."""

    # Extract per-condition results
    human_only_f1s = [fr.human_only.f1_score for fr in fold_results]
    mouse_only_f1s = [fr.mouse_only.f1_score for fr in fold_results]
    mixed_f1s = [fr.mixed.f1_score for fr in fold_results]

    # Aggregate predictions for confusion matrices
    human_only_y_true = np.concatenate([fr.human_only.y_true for fr in fold_results])
    human_only_y_pred = np.concatenate([fr.human_only.y_pred for fr in fold_results])

    mouse_only_y_true = np.concatenate([fr.mouse_only.y_true for fr in fold_results])
    mouse_only_y_pred = np.concatenate([fr.mouse_only.y_pred for fr in fold_results])

    mixed_y_true = np.concatenate([fr.mixed.y_true for fr in fold_results])
    mixed_y_pred = np.concatenate([fr.mixed.y_pred for fr in fold_results])

    # v2 plumbing: per-fold per-class F1 (canonical {loss, nne, gof})
    # so the --per-class-report step can pair V4 (human_only) and V5
    # (mixed) cells by (seed, fold) and emit the 3-tuple deltas.
    human_only_per_fold_per_class_f1 = [
        list(fr.human_only.per_class_f1) for fr in fold_results
    ]
    mouse_only_per_fold_per_class_f1 = [
        list(fr.mouse_only.per_class_f1) for fr in fold_results
    ]
    mixed_per_fold_per_class_f1 = [
        list(fr.mixed.per_class_f1) for fr in fold_results
    ]

    return SpeciesTransferSeedResult(
        seed=seed,
        fold_results=fold_results,
        human_only_f1=np.mean(human_only_f1s),
        human_only_std=np.std(human_only_f1s),
        mouse_only_f1=np.mean(mouse_only_f1s),
        mouse_only_std=np.std(mouse_only_f1s),
        mixed_f1=np.mean(mixed_f1s),
        mixed_std=np.std(mixed_f1s),
        human_only_confusion=confusion_matrix(human_only_y_true, human_only_y_pred),
        mouse_only_confusion=confusion_matrix(mouse_only_y_true, mouse_only_y_pred),
        mixed_confusion=confusion_matrix(mixed_y_true, mixed_y_pred),
        human_only_report=classification_report(human_only_y_true, human_only_y_pred, output_dict=True, zero_division=0),
        mouse_only_report=classification_report(mouse_only_y_true, mouse_only_y_pred, output_dict=True, zero_division=0),
        mixed_report=classification_report(mixed_y_true, mixed_y_pred, output_dict=True, zero_division=0),
        human_only_per_fold_per_class_f1=human_only_per_fold_per_class_f1,
        mouse_only_per_fold_per_class_f1=mouse_only_per_fold_per_class_f1,
        mixed_per_fold_per_class_f1=mixed_per_fold_per_class_f1,
    )


# =============================================================================
# HYPERPARAMETER SAVING
# =============================================================================

def save_hyperparameters(
    result: NestedCVResult | SpeciesTransferResult,
    output_path: str | Path,
) -> None:
    """
    Save per-fold best hyperparameters to a standalone JSON file.

    Parameters
    ----------
    result : NestedCVResult or SpeciesTransferResult
        Completed cross-validation result whose ``FoldResult``
        (or ``ConditionFoldResult``) objects carry ``best_params``.
    output_path : str or Path
        Destination JSON file path.
    """
    if not isinstance(result, (NestedCVResult, SpeciesTransferResult)):
        raise TypeError(
            f"result is {type(result)}, but expected NestedCVResult or SpeciesTransferResult"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data: dict = {
        'model_name': result.model_name,
        'encoding': result.encoding,
        'dataset_name': result.dataset_name,
        'timestamp': result.timestamp,
        'seeds': {},
    }

    if isinstance(result, NestedCVResult):
        data['overall_mean_f1'] = result.overall_mean_f1
        data['overall_std_f1'] = result.overall_std_f1
        data['per_seed_f1'] = result.per_seed_f1

        for sr in result.seed_results:
            seed_key = str(sr.seed)
            folds: dict = {}
            for fr in sr.fold_results:
                folds[f'fold_{fr.fold_idx}'] = {
                    'best_params': fr.best_params,
                    'f1_score': fr.f1_score,
                }
            data['seeds'][seed_key] = {
                'mean_f1': sr.mean_f1,
                'std_f1': sr.std_f1,
                'classification_report': sr.classification_report,
                'folds': folds,
            }

    elif isinstance(result, SpeciesTransferResult):
        data['human_only_mean_f1'] = result.human_only_mean_f1
        data['human_only_std_f1'] = result.human_only_std_f1
        data['mouse_only_mean_f1'] = result.mouse_only_mean_f1
        data['mouse_only_std_f1'] = result.mouse_only_std_f1
        data['mixed_mean_f1'] = result.mixed_mean_f1
        data['mixed_std_f1'] = result.mixed_std_f1

        for sr in result.seed_results:
            seed_key = str(sr.seed)
            folds: dict = {}
            for fr in sr.fold_results:
                folds[f'fold_{fr.fold_idx}'] = {
                    'human_only': {
                        'best_params': fr.human_only.best_params,
                        'f1_score': fr.human_only.f1_score,
                    },
                    'mouse_only': {
                        'best_params': fr.mouse_only.best_params,
                        'f1_score': fr.mouse_only.f1_score,
                    },
                    'mixed': {
                        'best_params': fr.mixed.best_params,
                        'f1_score': fr.mixed.f1_score,
                    },
                }
            data['seeds'][seed_key] = {
                'human_only_f1': sr.human_only_f1,
                'human_only_std': sr.human_only_std,
                'mouse_only_f1': sr.mouse_only_f1,
                'mouse_only_std': sr.mouse_only_std,
                'mixed_f1': sr.mixed_f1,
                'mixed_std': sr.mixed_std,
                'human_only_report': sr.human_only_report,
                'mouse_only_report': sr.mouse_only_report,
                'mixed_report': sr.mixed_report,
                'folds': folds,
            }

    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
