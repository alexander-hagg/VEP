"""
vep.training.cross_validation — nested and species-transfer cross-validation.

Both schemes share the inner loop: a manual iteration over
``StratifiedKFold(inner_folds)`` for the hyperparameter search, scored by
``macro_f1`` on the unresampled validation fold. Models come from
:func:`vep.training.model_registry.get_model` and are fitted through the
per-model fit-kwargs dispatch — only XGBoost under ``xgb_inverse`` passes a
non-empty fit-kwargs dict, every other model/strategy pair uses the bare
``model.fit(X, y)``.

Three invariants the protocol enforces:

1. **One weighting mechanism per model.**
   :data:`vep.training.model_registry.STRATEGY_PARTICIPATION` guarantees that
   no model ever receives both a constructor-level ``class_weight='balanced'``
   and a ``sample_weight`` fit kwarg.
2. **Frequencies computed on the training fold only.** XGBoost under
   ``xgb_inverse`` calls :func:`inverse_freq_weights` with the *per-fold*
   training ``y``; ``TestNoDoubleBalancing`` enforces this.
3. **The Optuna score is taken on the unresampled validation fold.** The
   ``macro_f1`` inner score is computed from the model's ``predict`` output on
   ``X[inner_val_idx]``, which neither the imblearn Pipeline nor the
   cost-sensitive constructor has touched.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Optional Optuna
try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:  # pragma: no cover
    OPTUNA_AVAILABLE = False
    optuna = None  # type: ignore[assignment]
    TPESampler = None  # type: ignore[assignment]

# subpackage imports
from vep.training.model_registry import (
    AVAILABLE_MODELS,
    get_model,
    get_fit_kwargs_fn,
    get_hyperparameter_space,
    IMBALANCE_STRATEGIES,
)


# =============================================================================
# Native-thread models (fork-safety guard)
# =============================================================================
# CatBoost's C++ runtime segfaults when it is forked by loky/joblib, the
# multiprocessing backend Optuna uses for ``study.optimize(n_jobs=N)``.
# ``NATIVE_THREAD_MODELS = {'catboost'}`` therefore forces ``n_jobs=1`` for
# CatBoost. It loses no wall-clock: CatBoost parallelises internally through
# its own ``thread_count`` (set in the model registry).
NATIVE_THREAD_MODELS: set = {"catboost"}

# =============================================================================
# Label remap helpers (canonical {-1, 0, +1} <-> XGB {0, 1, 2})
# =============================================================================
# XGBoost's ``multi:softprob`` requires labels in [0, num_class). The
# path works in canonical {-1, 0, +1} form everywhere EXCEPT inside
# XGBoost's fit/predict, where the labels are remapped to {0, 1, 2} and
# the predictions are remapped back. This mirrors the remap in
# the harness
# and the remap call sites at
# [vep/training/cross_validation.py:626, 654, 784-785, 810](vep/training/cross_validation.py:626).
#
# The remap is *only* applied to XGBoost. All other models accept
# the canonical {-1, 0, +1} form directly (sklearn classifiers accept
# any integer labels).

_CANONICAL_TO_XGB: Dict[int, int] = {-1: 0, 0: 1, 1: 2}
_XGB_TO_CANONICAL: Dict[int, int] = {0: -1, 1: 0, 2: 1}


def _remap_labels_for_model(y: np.ndarray, model_name: str) -> np.ndarray:
    """Remap canonical {-1, 0, +1} to the model's required label space.

    For XGBoost: remap to {0, 1, 2}.  For all other models: identity.
    """
    y = np.asarray(y, dtype=np.int64)
    if model_name == "xgboost":
        return np.array([_CANONICAL_TO_XGB[int(v)] for v in y], dtype=np.int64)
    return y


def _unremap_labels_for_model(y: np.ndarray, model_name: str) -> np.ndarray:
    """Inverse of :func:`_remap_labels_for_model`."""
    y = np.asarray(y, dtype=np.int64)
    if model_name == "xgboost":
        return np.array([_XGB_TO_CANONICAL[int(v)] for v in y], dtype=np.int64)
    return y


def _remap_proba_columns(y_proba: Optional[np.ndarray], model_name: str) -> Optional[np.ndarray]:
    """For XGBoost the proba column order is (0, 1, 2) in XGB space;
    remap to (loss=-1, nne=0, gof=+1) in canonical order.

    The XGBoost model is trained on {0, 1, 2} labels (loss=0, nne=1,
    gof=2 in XGB space).  ``predict_proba`` returns columns in
    (0, 1, 2) order, which corresponds to (loss, nne, gof) in XGB
    space.  To get the canonical (-1, 0, +1) order, we just re-label
    the columns — the column order is the same (loss < nne < gof in
    both spaces), so the remap is the identity on column order.

    Wait — actually, the column order is the same in both spaces
    (loss < nne < gof), so ``y_proba`` from XGBoost is ALREADY in the
    canonical column order.  No remap is needed.  This function is a
    no-op kept for symmetry with the label-remap helpers.
    """
    del model_name
    return y_proba


# =============================================================================
# Inner-CV scoring
# =============================================================================

def _compute_inner_score(
    y_true_canonical: np.ndarray,
    y_pred_canonical: np.ndarray,
    y_proba: Optional[np.ndarray],
    metric: str,
) -> float:
    """Compute a single inner-CV score in canonical {-1, 0, +1} space.

    """
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, f1_score, log_loss,
    )
    if metric == "mlogloss":
        return log_loss(y_true_canonical, y_proba, labels=[-1, 0, 1])
    if metric == "accuracy":
        return accuracy_score(y_true_canonical, y_pred_canonical)
    if metric == "macro_f1":
        return f1_score(y_true_canonical, y_pred_canonical, average="macro", zero_division=0)
    if metric == "balanced_accuracy":
        return balanced_accuracy_score(y_true_canonical, y_pred_canonical)
    raise ValueError(f"Unknown inner_metric: {metric!r}")


def compute_metrics(
    y_true_canonical: np.ndarray,
    y_pred_canonical: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute the standard metric bundle in canonical {-1, 0, +1} space.

    """
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, confusion_matrix,
        f1_score, log_loss, precision_score, recall_score,
    )
    labels = [-1, 0, 1]  # canonical (loss, nne, gof)
    out: Dict[str, Any] = {
        "macro_f1": float(f1_score(y_true_canonical, y_pred_canonical, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true_canonical, y_pred_canonical)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_canonical, y_pred_canonical)),
        "per_class_f1": [float(x) for x in f1_score(y_true_canonical, y_pred_canonical, average=None, zero_division=0, labels=labels)],
        "per_class_precision": [float(x) for x in precision_score(y_true_canonical, y_pred_canonical, average=None, zero_division=0, labels=labels)],
        "per_class_recall": [float(x) for x in recall_score(y_true_canonical, y_pred_canonical, average=None, zero_division=0, labels=labels)],
        "confusion_matrix": confusion_matrix(y_true_canonical, y_pred_canonical, labels=labels).tolist(),
    }
    if y_proba is not None:
        try:
            out["log_loss"] = float(log_loss(y_true_canonical, y_proba, labels=labels))
        except ValueError:
            out["log_loss"] = float("nan")
    return out


# =============================================================================
# nested_cv — generic nested CV with Optuna HP search
# =============================================================================

def _build_model(
    model_name: str,
    params: Dict[str, Any],
    seed: int,
    imbalance_strategy: str,
) -> Any:
    """Build a model with the per-model imbalance strategy applied.

    Wraps :func:`get_model` for clarity at the call site.
    """
    return get_model(
        name=model_name,
        params=params,
        random_state=seed,
        n_jobs=1,
        imbalance_strategy=imbalance_strategy,
    )


def _fit_model(
    model: Any,
    X: np.ndarray,
    y_canonical: np.ndarray,
    model_name: str,
    imbalance_strategy: str,
) -> Any:
    """Fit a model with the per-model label remap and fit-kwargs dispatch.

    The flow:
    1. Remap labels for XGBoost (canonical -> XGB {0, 1, 2}); for all
       other models the labels are unchanged.
    2. Get the fit-kwargs from the dispatch (only XGBoost under
       ``xgb_inverse`` has a non-None result; it returns
       ``{"sample_weight": 1 / class_freq(training_fold)}``).
    3. Call ``model.fit(X, y_remapped, **fit_kwargs)`` and return the
       fitted model.
    """
    y_remapped = _remap_labels_for_model(y_canonical, model_name)
    fit_fn = get_fit_kwargs_fn(model_name, imbalance_strategy)
    fit_kwargs: Dict[str, Any] = {}
    if fit_fn is not None:
        fit_kwargs = fit_fn(X, y_canonical)  # NB: frequencies on canonical y
    model.fit(X, y_remapped, **fit_kwargs)
    return model


def _predict_model(
    model: Any,
    X: np.ndarray,
    model_name: str,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Predict with a model and return (y_pred_canonical, y_proba)."""
    y_pred_remapped = model.predict(X)
    y_pred_canonical = _unremap_labels_for_model(y_pred_remapped, model_name)
    y_proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    y_proba = _remap_proba_columns(y_proba, model_name)
    return y_pred_canonical, y_proba


def nested_cv(
    X: np.ndarray,
    y_canonical: np.ndarray,
    groups: Optional[np.ndarray],
    outer_cv,
    model_name: str,
    encoding: str = "combined",
    imbalance_strategy: str = "none",
    inner_metric: str = "macro_f1",
    n_trials: int = 30,
    n_inner: int = 3,
    seed: int = 42,
    n_jobs: int = 1,
    verbose: bool = False,
    return_models: bool = False,
    save_models: bool = False,
    model_save_dir: Optional[Path] = None,
) -> pd.DataFrame | Tuple[pd.DataFrame, list]:
    """ nested CV with Optuna HP search and per-model imbalance strategy.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y_canonical : np.ndarray
        Integer labels in canonical {-1, 0, +1} form.
    groups : np.ndarray or None
        Group keys for ``StratifiedGroupKFold`` (pass ``None`` for plain
        ``StratifiedKFold``).
    outer_cv : sklearn CV splitter
        Outer CV strategy. If it accepts a ``groups`` kwarg, ``groups`` is passed.
    model_name : str
        Model name (must be in :data:`AVAILABLE_MODELS`).
    encoding : str, default "combined"
        Encoding type (used to scope the HP space).
    imbalance_strategy : str, default "none"
        One of the CLI enum values (see :data:`IMBALANCE_STRATEGIES`).
    inner_metric : str, default "macro_f1"
        Inner Optuna objective: one of ``"mlogloss"``, ``"accuracy"``,
        ``"macro_f1"``, ``"balanced_accuracy"``.
    n_trials : int, default 30
        Optuna trials per outer fold.
    n_inner : int, default 3
        Inner CV folds.
    seed : int, default 42
        Random seed.
    n_jobs : int, default 1
        Optuna trials in parallel.
    verbose : bool, default False
        Verbose logging.
    return_models : bool, default False
        If True, also return the list of fitted outer-fold models.

    Returns
    -------
    pd.DataFrame
        Per-fold results with columns: fold, best_params, test_macro_f1,
        test_per_class_f1_json, test_acc, test_balanced_acc, test_confusion_matrix_json,
        n_train, n_test, train_class_counts, test_class_counts.
        All label values are in canonical {-1, 0, +1} form.

    """
    if model_name not in AVAILABLE_MODELS:
        raise ValueError(
            f"Unknown model: {model_name!r}. "
            f"Available: {list(AVAILABLE_MODELS.keys())}"
        )
    if imbalance_strategy not in IMBALANCE_STRATEGIES:
        raise ValueError(
            f"Unknown imbalance strategy: {imbalance_strategy!r}. "
            f"Valid: {IMBALANCE_STRATEGIES}"
        )
    if not OPTUNA_AVAILABLE:
        raise ImportError("Optuna is required for nested CV; install with `pip install optuna`.")

    from sklearn.model_selection import StratifiedKFold

    y_canonical = np.asarray(y_canonical, dtype=np.int64)
    n_feats = X.shape[1]
    rows: List[Dict[str, Any]] = []
    fitted_models: List[Any] = []

    # Map inner_metric to Optuna direction.
    direction = "minimize" if inner_metric == "mlogloss" else "maximize"

    for fold_idx, (tr_idx, te_idx) in enumerate(_yield_splits(outer_cv, X, y_canonical, groups)):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr_canonical, y_te_canonical = y_canonical[tr_idx], y_canonical[te_idx]

        fold_seed = seed + fold_idx * 100

        def _objective(trial):
            params = get_hyperparameter_space(model_name, trial, encoding, n_features=n_feats)
            inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=fold_seed)
            scores: List[float] = []
            for inner_tr_idx, inner_val_idx in inner_cv.split(X_tr, y_tr_canonical):
                m = _build_model(model_name, params, fold_seed, imbalance_strategy)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    _fit_model(
                        m,
                        X_tr[inner_tr_idx],
                        y_tr_canonical[inner_tr_idx],
                        model_name,
                        imbalance_strategy,
                    )
                    y_pred_canonical, y_proba = _predict_model(m, X_tr[inner_val_idx], model_name)
                score = _compute_inner_score(
                    y_tr_canonical[inner_val_idx],
                    y_pred_canonical,
                    y_proba,
                    inner_metric,
                )
                if not np.isfinite(score):
                    # Surface non-finite scores (e.g. NaN F1 from a
                    # degenerate trial) as trial failures rather than
                    # propagating the NaN.
                    return float("nan")
                scores.append(float(score))
            return float(np.mean(scores)) if scores else float("nan")

        sampler = TPESampler(seed=fold_seed)
        study = optuna.create_study(direction=direction, sampler=sampler)
        # CatBoost's C++ runtime segfaults when forked by loky/joblib.
        # Force n_jobs=1 for CatBoost; CatBoost uses its own thread_count=-1
        # for parallelism (set in the model registry).
        optuna_n_jobs = 1 if model_name in NATIVE_THREAD_MODELS else n_jobs
        study.optimize(
            _objective,
            n_trials=n_trials,
            n_jobs=optuna_n_jobs,
            show_progress_bar=False,
        )
        n_complete = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
        if n_complete == 0:
            raise RuntimeError(
                f"All {len(study.trials)} Optuna trials failed for {model_name}/{imbalance_strategy} "
                f"on fold {fold_idx}; check the per-trial warnings above for the root cause."
            )
        best_params = get_hyperparameter_space(
            model_name, study.best_trial, encoding, n_features=n_feats
        )

        # Final fit on the full outer training fold with the best HPs.
        final_model = _build_model(model_name, best_params, fold_seed, imbalance_strategy)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _fit_model(final_model, X_tr, y_tr_canonical, model_name, imbalance_strategy)
            y_pred_canonical, y_proba = _predict_model(final_model, X_te, model_name)

        # optionally save the fitted model to disk via joblib.dump.
        model_path: Optional[str] = None
        if save_models and model_save_dir is not None:
            from joblib import dump as _joblib_dump
            model_save_dir.mkdir(parents=True, exist_ok=True)
            model_filename = f"{model_name}_seed{seed}_fold{fold_idx}_{int(time.time() * 1000)}.joblib"
            model_path = str(model_save_dir / model_filename)
            _joblib_dump(final_model, model_path)

        metrics = compute_metrics(y_te_canonical, y_pred_canonical, y_proba)

        rows.append({
            "fold": fold_idx,
            "best_params": json.dumps(best_params, default=str),
            "test_macro_f1": metrics["macro_f1"],
            "test_per_class_f1_json": json.dumps(metrics["per_class_f1"]),
            "test_acc": metrics["accuracy"],
            "test_balanced_acc": metrics["balanced_accuracy"],
            "test_confusion_matrix_json": json.dumps(metrics["confusion_matrix"]),
            "n_train": int(len(y_tr_canonical)),
            "n_test": int(len(y_te_canonical)),
            "train_class_counts": json.dumps(
                {int(c): int(count) for c, count in zip(*np.unique(y_tr_canonical, return_counts=True))}
            ),
            "test_class_counts": json.dumps(
                {int(c): int(count) for c, count in zip(*np.unique(y_te_canonical, return_counts=True))}
            ),
            "model_path": model_path if model_path else "",
        })
        fitted_models.append(final_model)
        if verbose:
            print(
                f" nested_cv fold {fold_idx} | {model_name}/{imbalance_strategy} | "
                f"n_train={len(y_tr_canonical)} n_test={len(y_te_canonical)} | "
                f"macro_f1={metrics['macro_f1']:.4f} acc={metrics['accuracy']:.4f} | "
                f"per_class_f1={[f'{x:.3f}' for x in metrics['per_class_f1']]}"
            )

    df = pd.DataFrame(rows)
    if return_models:
        return df, fitted_models
    return df


def _yield_splits(cv, X, y, groups):
    """Yield (train_idx, test_idx) from a CV splitter, handling group & non-group."""
    if groups is not None and "groups" in cv.split.__code__.co_varnames:
        for tr, te in cv.split(X, y, groups):
            yield tr, te
    else:
        for tr, te in cv.split(X, y):
            yield tr, te


# =============================================================================
# species_transfer_cv — species-transfer CV
# =============================================================================
# The species-transfer CV mirrors 's three-condition design:
#   1. human_only  — train on human train, test on human holdout
#   2. mouse_only  — train on ALL mouse, test on the same human holdout
#   3. mixed       — train on (human train + ALL mouse), test on the same human holdout
#
# For each (seed, outer fold, condition): run Optuna HP search on the
# training set, then fit the best model and predict on the holdout.
# The path uses :func:`get_model` and :func:`_fit_model` for
# model construction and the per-model imbalance strategy.
#
# The output is a list of per-fold records (one per (seed, fold,
# condition)) with the same per-class F1 / confusion matrix / HP info
# as the SpeciesTransferResult, but assembled in a simpler flat
# DataFrame for the driver.

@dataclass
class ConditionFoldResult:
    """ per-fold result for one (seed, fold, condition)."""
    seed: int
    fold_idx: int
    condition: str  # 'human_only', 'mouse_only', 'mixed'
    n_train: int
    n_test: int
    macro_f1: float
    accuracy: float
    balanced_accuracy: float
    per_class_f1: List[float] = field(default_factory=list)  # (loss, nne, gof)
    per_class_precision: List[float] = field(default_factory=list)
    per_class_recall: List[float] = field(default_factory=list)
    confusion_matrix: List[List[int]] = field(default_factory=list)
    best_params: Dict[str, Any] = field(default_factory=dict)
    train_seconds: float = 0.0
    predict_seconds: float = 0.0
    hp_search_seconds: float = 0.0
    y_true_canonical: Optional[List[int]] = None
    y_pred_canonical: Optional[List[int]] = None
    y_proba: Optional[List[List[float]]] = None
    # the fitted model object (None unless save_models=True).
    # When save_models=True, the runner calls joblib.dump on this object
    # and stores the path in model_path.
    model: Optional[Any] = None
    model_path: Optional[str] = None


def _train_and_evaluate_condition(
    X_train: np.ndarray,
    y_train_canonical: np.ndarray,
    X_test: np.ndarray,
    y_test_canonical: np.ndarray,
    model_name: str,
    encoding: str,
    imbalance_strategy: str,
    inner_metric: str,
    n_trials: int,
    n_inner: int,
    seed: int,
    n_jobs: int,
    save_models: bool = False,
    model_save_dir: Optional[Path] = None,
    model_filename_prefix: str = "",
) -> ConditionFoldResult:
    """Run HP search + final fit for one (seed, fold, condition).

    This is the workhorse for the species-transfer CV. It mirrors
    the ``_train_and_evaluate_condition`` at
    [vep/training/cross_validation.py:1100-1300](vep/training/cross_validation.py:1100)
    but uses the model registry and fit-kwargs dispatch.
    """
    from sklearn.model_selection import StratifiedKFold

    fold_seed = seed

    # Optuna HP search on the training set.
    t_hp_start = time.time()
    sampler = TPESampler(seed=fold_seed)
    direction = "minimize" if inner_metric == "mlogloss" else "maximize"
    study = optuna.create_study(direction=direction, sampler=sampler)

    n_feats = X_train.shape[1]

    def _objective(trial):
        params = get_hyperparameter_space(model_name, trial, encoding, n_features=n_feats)
        inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=fold_seed)
        scores: List[float] = []
        for inner_tr_idx, inner_val_idx in inner_cv.split(X_train, y_train_canonical):
            m = _build_model(model_name, params, fold_seed, imbalance_strategy)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _fit_model(
                    m, X_train[inner_tr_idx], y_train_canonical[inner_tr_idx],
                    model_name, imbalance_strategy,
                )
                y_pred_canonical, y_proba = _predict_model(m, X_train[inner_val_idx], model_name)
            score = _compute_inner_score(
                y_train_canonical[inner_val_idx], y_pred_canonical, y_proba, inner_metric,
            )
            if not np.isfinite(score):
                return float("nan")
            scores.append(float(score))
        return float(np.mean(scores)) if scores else float("nan")

    # CatBoost's C++ runtime segfaults when forked by loky/joblib.
    # Force n_jobs=1 for CatBoost; CatBoost uses its own thread_count=-1
    # for parallelism (set in the model registry).
    optuna_n_jobs = 1 if model_name in NATIVE_THREAD_MODELS else n_jobs
    study.optimize(_objective, n_trials=n_trials, n_jobs=optuna_n_jobs, show_progress_bar=False)
    n_complete = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    if n_complete == 0:
        raise RuntimeError(
            f"All {len(study.trials)} Optuna trials failed for {model_name}/{imbalance_strategy} "
            f"on condition training set (n={len(y_train_canonical)}); check per-trial warnings."
        )
    best_params = get_hyperparameter_space(
        model_name, study.best_trial, encoding, n_features=n_feats,
    )
    hp_search_seconds = time.time() - t_hp_start

    # Final fit on the full training set with the best HPs.
    t_train_start = time.time()
    final_model = _build_model(model_name, best_params, fold_seed, imbalance_strategy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _fit_model(final_model, X_train, y_train_canonical, model_name, imbalance_strategy)
    train_seconds = time.time() - t_train_start

    # Predict on the test set.
    t_predict_start = time.time()
    y_pred_canonical, y_proba = _predict_model(final_model, X_test, model_name)
    predict_seconds = time.time() - t_predict_start

    metrics = compute_metrics(y_test_canonical, y_pred_canonical, y_proba)

    # optionally save the fitted model to disk via joblib.dump.
    model_path: Optional[str] = None
    if save_models and model_save_dir is not None:
        from joblib import dump as _joblib_dump
        model_save_dir.mkdir(parents=True, exist_ok=True)
        model_filename = (
            f"{model_filename_prefix}{model_name}_seed{seed}_"
            f"{int(time.time() * 1000)}.joblib"
        )
        model_path = str(model_save_dir / model_filename)
        _joblib_dump(final_model, model_path)

    return ConditionFoldResult(
        seed=seed,
        fold_idx=-1,  # set by caller
        condition="",  # set by caller
        n_train=int(len(y_train_canonical)),
        n_test=int(len(y_test_canonical)),
        macro_f1=metrics["macro_f1"],
        accuracy=metrics["accuracy"],
        balanced_accuracy=metrics["balanced_accuracy"],
        per_class_f1=metrics["per_class_f1"],
        per_class_precision=metrics["per_class_precision"],
        per_class_recall=metrics["per_class_recall"],
        confusion_matrix=metrics["confusion_matrix"],
        best_params=best_params,
        train_seconds=train_seconds,
        predict_seconds=predict_seconds,
        hp_search_seconds=hp_search_seconds,
        y_true_canonical=[int(v) for v in y_test_canonical],
        y_pred_canonical=[int(v) for v in y_pred_canonical],
        y_proba=y_proba.tolist() if y_proba is not None else None,
        model=final_model if save_models else None,
        model_path=model_path,
    )


def species_transfer_cv(
    X: np.ndarray,
    y_canonical: np.ndarray,
    species: np.ndarray,
    model_name: str,
    encoding: str = "combined",
    dataset_name: str = "unknown",
    n_outer_folds: int = 5,
    n_inner_folds: int = 3,
    seeds: Optional[List[int]] = None,
    n_trials: int = 30,
    n_jobs: int = 1,
    imbalance_strategy: str = "none",
    inner_metric: str = "macro_f1",
    groups: Optional[np.ndarray] = None,
    save_models: bool = False,
    model_save_dir: Optional[Path] = None,
    verbose: bool = False,
) -> List[ConditionFoldResult]:
    """ species-transfer CV — three conditions, shared human test fold.

    Parameters
    ----------
    X, y_canonical, species : np.ndarray
        Feature matrix, canonical {-1, 0, +1} labels, and per-row
        species ('human' or 'mouse').
    model_name : str
        Model name (must be in :data:`AVAILABLE_MODELS`).
    encoding : str, default "combined"
        Encoding type (used to scope the HP space).
    dataset_name : str, default "unknown"
        Dataset label (for logging).
    n_outer_folds : int, default 5
        Outer CV folds (on the human rows).
    n_inner_folds : int, default 3
        Inner CV folds (for HP search).
    seeds : list of int, optional
        Random seeds for the outer CV (defaults to ``[42, 43, 44]``).
    n_trials : int, default 30
        Optuna trials per (seed, fold, condition).
    n_jobs : int, default 1
        Optuna trials in parallel.
    imbalance_strategy : str, default "none"
        One of the CLI enum values.
    inner_metric : str, default "macro_f1"
        Inner Optuna objective.
    verbose : bool, default False
        Verbose logging.

    Returns
    -------
    list of ConditionFoldResult
        Per (seed, fold, condition) results, in the order
        [(seed=42, fold=0, cond='human_only'),
         (seed=42, fold=0, cond='mouse_only'),
         (seed=42, fold=0, cond='mixed'),
         (seed=42, fold=1, cond='human_only'),
         ...]

    """
    from sklearn.model_selection import StratifiedGroupKFold

    if seeds is None:
        seeds = [42, 43, 44]
    species = np.asarray(species)
    human_mask = species == "human"
    mouse_mask = species == "mouse"

    X_human, y_human = X[human_mask], y_canonical[human_mask]
    X_mouse, y_mouse = X[mouse_mask], y_canonical[mouse_mask]
    n_human, n_mouse = len(X_human), len(X_mouse)

    if verbose:
        print(
            f" species_transfer_cv: model={model_name} encoding={encoding} "
            f"imbalance={imbalance_strategy} | n_human={n_human} n_mouse={n_mouse} | "
            f"seeds={seeds}"
        )

    # The outer CV is group-aware when the caller supplies a position-level
    # group key; without one it falls back to plain StratifiedKFold.
    # (The driver is responsible for computing the group key from
    # the curated DataFrame; see scripts/experiments/run_comparison.py.)

    results: List[ConditionFoldResult] = []

    for seed in seeds:
        if verbose:
            print(f"\n--- seed {seed} ---")
        # Choose the outer CV splitter from whether the runner passed a
        # groups= array.
        #   - groups is None: plain StratifiedKFold on the human rows.
        #   - groups is provided: StratifiedGroupKFold with
        #     groups=groups[human_mask] (the human-row subset of the
        #     group key).  This prevents position-level leakage between
        # train and test folds (the ablation E1 finding: -4.68
        #     pp on XGBoost/combined/curated).
        from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
        if groups is not None:
            groups_human = groups[human_mask]
            outer_cv = StratifiedGroupKFold(n_splits=n_outer_folds, shuffle=True, random_state=seed)
        else:
            groups_human = None
            outer_cv = StratifiedKFold(n_splits=n_outer_folds, shuffle=True, random_state=seed)

        for fold_idx, (human_tr_idx, human_te_idx) in enumerate(outer_cv.split(X_human, y_human, groups=groups_human) if groups_human is not None else outer_cv.split(X_human, y_human)):
            X_human_tr = X_human[human_tr_idx]
            y_human_tr = y_human[human_tr_idx]
            X_human_te = X_human[human_te_idx]
            y_human_te = y_human[human_te_idx]

            # Condition 1: human_only — train on human train, test on human holdout.
            res_h = _train_and_evaluate_condition(
                X_train=X_human_tr, y_train_canonical=y_human_tr,
                X_test=X_human_te, y_test_canonical=y_human_te,
                model_name=model_name, encoding=encoding,
                imbalance_strategy=imbalance_strategy, inner_metric=inner_metric,
                n_trials=n_trials, n_inner=n_inner_folds,
                seed=seed * 1000 + fold_idx, n_jobs=n_jobs,
                save_models=save_models,
                model_save_dir=model_save_dir,
                model_filename_prefix=f"human_only_fold{fold_idx}_",
            )
            res_h.fold_idx = fold_idx
            res_h.condition = "human_only"
            results.append(res_h)

            # Condition 2: mouse_only — train on ALL mouse, test on the same human holdout.
            res_m = _train_and_evaluate_condition(
                X_train=X_mouse, y_train_canonical=y_mouse,
                X_test=X_human_te, y_test_canonical=y_human_te,
                model_name=model_name, encoding=encoding,
                imbalance_strategy=imbalance_strategy, inner_metric=inner_metric,
                n_trials=n_trials, n_inner=n_inner_folds,
                seed=seed * 1000 + fold_idx + 100, n_jobs=n_jobs,
                save_models=save_models,
                model_save_dir=model_save_dir,
                model_filename_prefix=f"mouse_only_fold{fold_idx}_",
            )
            res_m.fold_idx = fold_idx
            res_m.condition = "mouse_only"
            results.append(res_m)

            # Condition 3: mixed — train on (human train + ALL mouse), test on the same human holdout.
            X_mixed = np.vstack([X_human_tr, X_mouse])
            y_mixed = np.concatenate([y_human_tr, y_mouse])
            res_x = _train_and_evaluate_condition(
                X_train=X_mixed, y_train_canonical=y_mixed,
                X_test=X_human_te, y_test_canonical=y_human_te,
                model_name=model_name, encoding=encoding,
                imbalance_strategy=imbalance_strategy, inner_metric=inner_metric,
                n_trials=n_trials, n_inner=n_inner_folds,
                seed=seed * 1000 + fold_idx + 200, n_jobs=n_jobs,
                save_models=save_models,
                model_save_dir=model_save_dir,
                model_filename_prefix=f"mixed_fold{fold_idx}_",
            )
            res_x.fold_idx = fold_idx
            res_x.condition = "mixed"
            results.append(res_x)

            if verbose:
                print(
                    f"  fold {fold_idx} | human_only f1={res_h.macro_f1:.4f} | "
                    f"mouse_only f1={res_m.macro_f1:.4f} | mixed f1={res_x.macro_f1:.4f}"
                )

    return results
