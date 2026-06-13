"""
common.py -- Shared utilities for the zooimprovement experiment suite.

This module is the *single* contract that every experiment script depends on.
Do not re-implement data loading, group-key construction, encoding, XGBoost
HP search, nested CV, or metrics inside an experiment script -- call the
functions defined here.

Public surface (see README §Shared protocol):
    CuratedFilterConfig, filter_curated, load_curated
    make_position_group_key, make_pmid_group_key, make_full_group_key
    encode_combined, labels_from_dataframe
    encode_labels, decode_xgb_predictions         # canonical <-> XGB
    LABEL_MAPPING, XGB_LABEL_MAPPING              # the two label spaces
    LABEL_MAPPING_VERSION
    xgb_search_space, xgb_inner_objective, make_xgb_classifier
    nested_cv_xgb, nested_cv_classifier
    compute_metrics, per_class_table
    save_run
    set_seed, get_logger, parse_common_args, parse_seeds, resolve_quick

`parse_common_args` exposes the standard CLI flags.  Every experiment
script also honours a ``ZOO_N_JOBS`` environment variable as a fallback
for ``--n-jobs`` (the CLI flag wins); ``nested_cv_xgb``, ``hp_search``,
and the per-experiment per-fold HP-search helpers thread ``n_jobs``
through to ``study.optimize(n_jobs=...)``.

Optional dependencies (SHAP, imbalanced-learn) are imported lazily inside the
functions that need them. The README documents this.
"""

from __future__ import annotations

# =============================================================================
# Standard library
# =============================================================================
import argparse
import hashlib
import json
import logging
import random
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

# =============================================================================
# Third-party
# =============================================================================
import numpy as np
import pandas as pd

# =============================================================================
# Project setup
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# =============================================================================
# Optional dependencies -- imported lazily where used
# =============================================================================
SHAP_AVAILABLE = False
IMBLEARN_AVAILABLE = False
XGBOOST_AVAILABLE = False
OPTUNA_AVAILABLE = False

try:
    import shap  # noqa: F401
    SHAP_AVAILABLE = True
except ImportError:
    pass

try:
    from imblearn.over_sampling import SMOTE, SMOTENC  # noqa: F401
    from imblearn.combine import SMOTETomek  # noqa: F401
    from imblearn.under_sampling import TomekLinks  # noqa: F401
    IMBLEARN_AVAILABLE = True
except ImportError:
    pass

try:
    import xgboost as xgb  # noqa: F401
    XGBOOST_AVAILABLE = True
except ImportError:
    pass

try:
    import optuna  # noqa: F401
    from optuna.samplers import TPESampler  # noqa: F401
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    pass

# =============================================================================
# VEP package imports -- used by the encoding helpers
# =============================================================================
from vep.data.loader import CURATED_MUTATION_FILE, load_mutation_data  # noqa: E402
from vep.features.noah_original import CombinedFeatureEncoder  # noqa: E402

# =============================================================================
# Label encoding (per spec §shared common.py API)
#
# Two label spaces are in use:
#
#   CANONICAL (user-facing)  :  signed {-1, 0, +1}
#       loss-of-function  = -1
#       no-net-effect     =  0
#       gain-of-function  = +1
#     Rationale: the canonical -1/0/+1 makes the directional / sign-aware
#     interpretation of the effect immediately visible.  0 is the neutral
#     class, -1 is deleterious, +1 is activatory.
#
#   XGBOOST (internal)       :  {0, 1, 2}  (required by xgboost >= 1.6
#                                  because multi:softprob requires labels in
#                                  [0, num_class)).
#       loss-of-function  = 0
#       no-net-effect     = 1
#       gain-of-function  = 2
#
#   The class order is the same in both spaces (loss < nne < gof), so the
#   column index of a per-class probability from model.predict_proba() is
#   identical in both spaces.  The only thing that changes is the *integer*
#   label of the ground-truth y / the predicted argmax.
#
#   The experiment scripts work entirely in canonical space.  `common.py`
#   does the canonical -> XGB remap immediately before every `xgb.fit` call
#   and the XGB -> canonical remap immediately after every `model.predict`
#   call, so no raw 0/1/2 XGBoost label ever leaves this module.
#
#   Remap API (versioned, unit-tested, single point of truth):
#       encode_labels(y_canonical)              -> y_xgb
#       decode_xgb_predictions(y_xgb)           -> y_canonical
#       labels_from_dataframe(df)               -> y_canonical
#
#   Version: v2.0.0  (switched from {gof=0, lof=1, nne=2} to signed
#   canonical {-1, 0, +1}; the XGB internal mapping has the same class
#   order as before so XGBoost HPs are unchanged).
# =============================================================================
LABEL_MAPPING_VERSION = "v2.0.0"

# Canonical (user-facing) mapping -- what every report, metric, confusion
# matrix, and CSV column uses.
LABEL_MAPPING: dict[str, int] = {
    "loss-of-function": -1,
    "no-net-effect":    0,
    "gain-of-function": 1,
}
INV_LABEL_MAPPING: dict[int, str] = {v: k for k, v in LABEL_MAPPING.items()}

# XGBoost-internal mapping -- required by `multi:softprob` which only accepts
# labels in [0, num_class).  This is the ONLY label space XGBoost ever sees.
XGB_LABEL_MAPPING: dict[str, int] = {
    "loss-of-function": 0,
    "no-net-effect":    1,
    "gain-of-function": 2,
}
INV_XGB_LABEL_MAPPING: dict[int, str] = {v: k for k, v in XGB_LABEL_MAPPING.items()}

# Class order, used everywhere we need a deterministic (loss, nne, gof)
# axis -- e.g. the rows/columns of a confusion matrix, the iteration order
# of per_class_table, the labels= argument to f1_score / log_loss, etc.
CANONICAL_LABEL_ORDER: tuple[int, ...] = (-1, 0, 1)   # (loss, nne, gof)
XGB_LABEL_ORDER:       tuple[int, ...] = (0, 1, 2)    # (loss, nne, gof) -- same axis, different integers

# Back-compat alias: LABEL_NAMES is the inverse of LABEL_MAPPING, i.e. it
# maps canonical int -> class string.  Kept as a public name so callers that
# already wrote `C.LABEL_NAMES[int(y_pred[i])]` keep working.
LABEL_NAMES: dict[int, str] = dict(INV_LABEL_MAPPING)
LABEL_NAME_BY_INT: dict[int, str] = dict(INV_LABEL_MAPPING)

NUM_CLASSES = 3
ALL_LABEL_KEYS = ("loss-of-function", "no-net-effect", "gain-of-function")


def _validate_canonical(y: np.ndarray) -> None:
    """Raise if `y` contains values outside the canonical {-1, 0, 1} space."""
    y_int = np.asarray(y).astype(int)
    allowed = set(CANONICAL_LABEL_ORDER)
    actual = set(np.unique(y_int).tolist())
    extra = actual - allowed
    if extra:
        raise ValueError(
            f"Canonical y contains non-canonical values: {sorted(extra)}. "
            f"Allowed: {sorted(allowed)}."
        )


def _validate_xgb(y: np.ndarray) -> None:
    """Raise if `y` contains values outside the XGBoost {0, 1, 2} space."""
    y_int = np.asarray(y).astype(int)
    allowed = set(XGB_LABEL_ORDER)
    actual = set(np.unique(y_int).tolist())
    extra = actual - allowed
    if extra:
        raise ValueError(
            f"XGBoost y contains non-XGB values: {sorted(extra)}. "
            f"Allowed: {sorted(allowed)}."
        )


def encode_labels(y_canonical: np.ndarray) -> np.ndarray:
    """Map canonical {-1, 0, +1} labels to XGBoost {0, 1, 2} labels.

    This is the *only* function in the suite that performs the
    canonical -> XGB remap.  It is called inside `nested_cv_xgb` and
    `xgb_inner_objective` immediately before every `xgb.fit`, and inside
    `make_oversample_fn` so that SMOTE sees a valid class space.

    The class order is the same in both spaces (loss < nne < gof), so
    the mapping is the simple translation y_xgb = y_canonical + 1.

    Parameters
    ----------
    y_canonical : np.ndarray
        Integer labels in {-1, 0, 1}.  Any other value raises ValueError.

    Returns
    -------
    np.ndarray
        Integer labels in {0, 1, 2}.

    Version: v2.0.0
    """
    y_canonical = np.asarray(y_canonical, dtype=np.int64)
    _validate_canonical(y_canonical)
    return (y_canonical + 1).astype(np.int64)


def decode_xgb_predictions(y_xgb: np.ndarray) -> np.ndarray:
    """Map XGBoost {0, 1, 2} labels to canonical {-1, 0, +1} labels.

    Inverse of `encode_labels`.  Called inside `nested_cv_xgb` and
    `xgb_inner_objective` immediately after every `model.predict` so
    that no raw 0/1/2 XGBoost label leaks into the per-fold results
    DataFrame, the `predictions.csv`, or any other saved artefact.

    Parameters
    ----------
    y_xgb : np.ndarray
        Integer labels in {0, 1, 2}.  Any other value raises ValueError.

    Returns
    -------
    np.ndarray
        Integer labels in {-1, 0, 1}.

    Version: v2.0.0
    """
    y_xgb = np.asarray(y_xgb, dtype=np.int64)
    _validate_xgb(y_xgb)
    return (y_xgb - 1).astype(np.int64)


def labels_from_dataframe(df: pd.DataFrame) -> np.ndarray:
    """Map the 'effect' column to canonical {-1, 0, 1} integer labels.

    Per spec: loss-of-function = -1, no-net-effect = 0, gain-of-function = 1.
    Unmapped values become -99 (a sentinel the caller is expected to filter).
    This is the only way an experiment script should obtain y from a
    DataFrame; `encode_combined` is the high-level wrapper.
    """
    effects = df["effect"].astype(str).str.lower().str.strip()
    return effects.map(LABEL_MAPPING).fillna(-99).astype(np.int64).values


# =============================================================================
# Logger -- every experiment script logs to its own file via save_run, but
# they also stream to stdout via this logger.
# =============================================================================
_logger = logging.getLogger("zooimprovement")
if not _logger.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(message)s",
                                      datefmt="%H:%M:%S"))
    _logger.addHandler(_h)
    _logger.setLevel(logging.INFO)
    _logger.propagate = False


def get_logger() -> logging.Logger:
    return _logger


# =============================================================================
# Randomness
# =============================================================================

def set_seed(seed: int = 42) -> None:
    """Seed Python and NumPy. XGBoost/sklearn take random_state explicitly."""
    random.seed(seed)
    np.random.seed(seed)


# =============================================================================
# CLI
# =============================================================================

def parse_common_args(description: str) -> argparse.Namespace:
    """Standard CLI flags shared by every experiment script."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--seeds", default="42,43,44",
                   help="Comma-separated random seeds (default: 42,43,44).")
    p.add_argument("--n-trials", type=int, default=30,
                   help="Optuna trials per inner HP search (default: 30).")
    p.add_argument("--outer-folds", type=int, default=5,
                   help="Outer CV folds (default: 5).")
    p.add_argument("--inner-folds", type=int, default=3,
                   help="Inner CV folds (default: 3).")
    p.add_argument("--quick", action="store_true",
                   help="Quick mode: 1 seed * 3 trials * 3-fold outer * 2-fold inner.")
    p.add_argument("--out-dir", type=str, default=None,
                   help="Output directory (default: results/zooimprovement/<script_name>).")
    p.add_argument("--filter-version", type=str, default="v1.0.0",
                   help="Curated filter version stamp (default: v1.0.0).")
    p.add_argument("--n-jobs", type=int, default=1,
                   help=("Number of Optuna trials to run in parallel. Pass to "
                         "study.optimize(n_jobs=...). For a 16-core laptop, "
                         "--n-jobs 8 is a good default (leaves headroom for "
                         "XGBoost threads). Default: 1 (sequential)."))
    p.add_argument("--verbose", action="store_true", help="Verbose logging.")
    return p.parse_args()


def resolve_quick(args: argparse.Namespace) -> argparse.Namespace:
    """If --quick is set, override the expensive knobs to a fast regime."""
    if args.quick:
        args.seeds = "42"
        args.n_trials = 3
        args.outer_folds = 3
        args.inner_folds = 2
    return args


def parse_seeds(seeds_arg: str) -> list[int]:
    """Parse a comma-separated seed string into a list of ints."""
    return [int(s.strip()) for s in seeds_arg.split(",") if s.strip()]


# =============================================================================
# Curated filter
# =============================================================================

@dataclass(frozen=True)
class CuratedFilterConfig:
    """Configuration for the curated filter.

    All four `require_*` flags are applied as AND conditions. The `version`
    string is a free-form stamp that travels with the filter; it is recorded
    in logs and result files so the exact filter logic is reproducible.

    version: v1.0.0  (initial release)
    """
    require_use_y: bool = True
    require_correct_y: bool = False
    require_used_in_paper: bool = False
    require_substitution_only: bool = False
    version: str = "v1.0.0"


def filter_curated(df: pd.DataFrame,
                   cfg: CuratedFilterConfig = CuratedFilterConfig()) -> pd.DataFrame:
    """Apply the curated filter to a dataframe loaded by the vep loader.

    The input dataframe must already have the standardized column names
    produced by ``vep.data.loader._load_curated_format``:
        use_flag, is_correct, used_in_paper, modification_type

    Filter rules (all applied as AND; the order is fixed):
        1. require_use_y            -> use_flag in {'Y', 'y'}
        2. require_correct_y        -> is_correct in {'Y', 'y', True}
        3. require_used_in_paper    -> used_in_paper is True
        4. require_substitution_only -> modification_type == 'substitution'

    The function is deterministic: same input + cfg always gives the same
    output. Row order is preserved (with a reset_index at the end).

    version: v1.0.0
    """
    out = df.copy()

    if cfg.require_use_y and "use_flag" in out.columns:
        out = out[out["use_flag"].astype(str).str.upper() == "Y"]

    if cfg.require_correct_y and "is_correct" in out.columns:
        out = out[out["is_correct"].astype(str).str.upper() == "Y"]

    if cfg.require_used_in_paper and "used_in_paper" in out.columns:
        out = out[out["used_in_paper"] == True]  # noqa: E712

    if cfg.require_substitution_only and "modification_type" in out.columns:
        out = out[out["modification_type"].astype(str).str.lower() == "substitution"]

    return out.reset_index(drop=True)


def load_curated(csv_path: Optional[Path] = None,
                 cfg: CuratedFilterConfig = CuratedFilterConfig()) -> pd.DataFrame:
    """Load the curated CSV and apply ``filter_curated``.

    This is the *only* way experiment scripts should read the dataset.
    ``csv_path`` is ignored if None; the vep loader uses the hard-coded
    path ``data/VEP Revised data 08062026 KL.csv`` for the ``curated`` source.
    """
    del csv_path  # the vep loader hard-codes the path
    df = load_mutation_data(source="curated")
    return filter_curated(df, cfg)


# =============================================================================
# Group keys
# =============================================================================

def _stable_hash(*parts: Any) -> str:
    """Stable SHA-1 of a tuple of parts."""
    s = "|".join(str(p) for p in parts)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def make_position_group_key(df: pd.DataFrame) -> np.ndarray:
    """Group key = (species, subunit, position) hashed together."""
    keys = (
        df["species"].astype(str) + "|" +
        df["protein_subunit"].astype(str) + "|" +
        df["mutation_position"].astype(str)
    )
    return np.array([_stable_hash(k) for k in keys.values])


def make_pmid_group_key(df: pd.DataFrame) -> np.ndarray:
    """Group key = PMID (as string)."""
    return df["pmid"].astype(str).values


def make_full_group_key(df: pd.DataFrame) -> np.ndarray:
    """Group key = (species, subunit, position, PMID) hashed together."""
    keys = (
        df["species"].astype(str) + "|" +
        df["protein_subunit"].astype(str) + "|" +
        df["mutation_position"].astype(str) + "|" +
        df["pmid"].astype(str)
    )
    return np.array([_stable_hash(k) for k in keys.values])


def make_position_only_key(df: pd.DataFrame) -> np.ndarray:
    """Group key = mutation_position (the bare column, no hashing)."""
    return df["mutation_position"].astype(str).values


# =============================================================================
# Encoding
# =============================================================================

def encode_combined(df: pd.DataFrame,
                    add_modification_type: bool = False) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Encode a dataframe with the 'combined' encoding from the active vep package.

    The vep call is:
        from vep.features.noah_original import CombinedFeatureEncoder
        enc = CombinedFeatureEncoder()
        X = enc.fit_transform(df)
        feature_names = list(enc.get_feature_names_out())

    The label encoding for y is the *canonical* signed mapping
    (loss=-1, nne=0, gof=+1) computed by `labels_from_dataframe` -- this
    differs from `enc.get_labels()` (which uses the vep default of
    loss=0, nne=1, gof=2).  The canonical -> XGB remap is performed
    inside `nested_cv_xgb` and `xgb_inner_objective` immediately before
    each `xgb.fit` call.

    If add_modification_type=True, one-hot columns for modification_type
    (substitution, stop, frameshift, deletion, del) are appended to X.
    """
    encoder = CombinedFeatureEncoder()
    X = encoder.fit_transform(df)
    feature_names: list[str] = list(encoder.get_feature_names_out())

    if add_modification_type:
        mod_types = ("substitution", "stop", "frameshift", "deletion", "del")
        for mt in mod_types:
            col = (df["modification_type"].astype(str).str.lower() == mt).astype(np.float32).values.reshape(-1, 1)
            X = np.hstack([X, col])
            feature_names.append(f"mod_type_{mt}")

    y = labels_from_dataframe(df)
    return X, y, feature_names


def detect_nan_in_X(X: np.ndarray) -> int:
    """Return the number of NaN cells in X. Used by E6 to detect the bug."""
    if hasattr(X, "toarray"):
        X = X.toarray()
    return int(np.isnan(X).sum())


# =============================================================================
# XGBoost search space
# =============================================================================

XGB_FIXED_PARAMS: dict[str, Any] = {
    "objective": "multi:softprob",
    "num_class": NUM_CLASSES,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "n_jobs": -1,
    "verbosity": 0,
}


def xgb_search_space(trial) -> dict:
    """Baseline XGBoost search space. Used by every experiment that tunes HPs.

    Per spec: this is the *only* HP space used across all experiments. The
    recommendation-specific knobs are applied *outside* the search space
    (e.g. via ``fit_kwargs_fn`` for sample weights, or via ``preprocess_fn``
    for oversampling).
    """
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 3e-1, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def make_xgb_classifier(params: dict, seed: int = 42,
                        early_stopping_rounds: int = 30) -> "xgb.XGBClassifier":
    """Create an XGBClassifier with the baseline fixed params + the suggested HPs.

    The fixed params implement the spec's `objective`, `num_class`,
    `eval_metric`, `tree_method`, `n_jobs`, `random_state`, and `verbosity`.

    `early_stopping_rounds` is a *constructor* parameter in XGBoost >= 2.0.
    We default it to 30 per the spec; callers that don't need early stopping
    can pass 0 to disable it.
    """
    if not XGBOOST_AVAILABLE:
        raise ImportError("xgboost is not installed; install with `pip install xgboost`")
    import xgboost as xgb
    cfg = dict(XGB_FIXED_PARAMS)
    cfg["random_state"] = seed
    cfg["early_stopping_rounds"] = early_stopping_rounds
    cfg.update(params)
    return xgb.XGBClassifier(**cfg)


# =============================================================================
# Inner scoring
# =============================================================================

def _direction_for(metric: str) -> str:
    return "minimize" if metric == "mlogloss" else "maximize"


def _compute_inner_score(y_true, y_pred, y_proba, metric: str) -> float:
    """Compute a single inner-CV score in canonical space.

    `y_true` and `y_pred` are canonical {-1, 0, 1} labels.
    `y_proba` is the raw output of `model.predict_proba()` -- its columns
    are in the (loss, nne, gof) order, which matches the canonical axis.
    """
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, f1_score, log_loss,
    )
    if metric == "mlogloss":
        return log_loss(y_true, y_proba, labels=list(CANONICAL_LABEL_ORDER))
    if metric == "accuracy":
        return accuracy_score(y_true, y_pred)
    if metric == "macro_f1":
        return f1_score(y_true, y_pred, average="macro")
    if metric == "balanced_accuracy":
        return balanced_accuracy_score(y_true, y_pred)
    raise ValueError(f"Unknown inner_metric: {metric!r}")


# =============================================================================
# Nested CV -- the workhorse
# =============================================================================

def _yield_splits(cv, X, y, groups):
    """Yield (train_idx, test_idx) from a CV splitter, handling group & non-group."""
    if groups is not None and "groups" in cv.split.__code__.co_varnames:
        for tr, te in cv.split(X, y, groups):
            yield tr, te
    else:
        for tr, te in cv.split(X, y):
            yield tr, te


def xgb_inner_objective(
    trial,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    inner_folds: int,
    seed: int,
    inner_metric: str = "mlogloss",
    preprocess_fn: Optional[Callable] = None,
    fit_kwargs_fn: Optional[Callable] = None,
) -> float:
    """Optuna inner objective: inner CV with the suggested HPs, mean inner score.

    `y_tr` is in *canonical* {-1, 0, 1} form.  This function remaps to XGB
    {0, 1, 2} immediately before fitting and remaps the predictions back
    to canonical before scoring -- so `_compute_inner_score` (and therefore
    `log_loss`, `f1_score`, etc.) always operates in canonical space.
    """
    from sklearn.model_selection import StratifiedKFold
    from sklearn.base import clone

    # Canonical -> XGB (the only place this remap is allowed).
    y_tr_xgb = encode_labels(y_tr)

    params = xgb_search_space(trial)
    base_model = make_xgb_classifier(params, seed=seed)

    inner_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    scores: list[float] = []

    for tr_idx, val_idx in inner_cv.split(X_tr, y_tr_xgb):
        X_in_tr, X_in_val = X_tr[tr_idx], X_tr[val_idx]
        y_in_tr_xgb, y_in_val_xgb = y_tr_xgb[tr_idx], y_tr_xgb[val_idx]
        # Keep canonical references for the inner score.
        y_in_val_canonical = y_tr[val_idx]

        if preprocess_fn is not None:
            X_in_tr, y_in_tr_xgb = preprocess_fn(X_in_tr, y_in_tr_xgb)

        m = clone(base_model)
        kwargs: dict[str, Any] = {
            "eval_set": [(X_in_val, y_in_val_xgb)],
            "verbose": False,
        }
        if fit_kwargs_fn is not None:
            kwargs.update(fit_kwargs_fn(X_in_tr, y_in_tr_xgb))
        m.fit(X_in_tr, y_in_tr_xgb, **kwargs)

        y_pred_xgb = m.predict(X_in_val)
        y_proba = m.predict_proba(X_in_val)
        y_pred_canonical = decode_xgb_predictions(y_pred_xgb)
        scores.append(_compute_inner_score(y_in_val_canonical, y_pred_canonical,
                                           y_proba, inner_metric))

    return float(np.mean(scores))


def nested_cv_xgb(
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    outer_cv,
    inner_cv,
    n_trials: int = 30,
    seed: int = 42,
    n_jobs: int = 1,
    inner_metric: str = "mlogloss",
    preprocess_fn: Optional[Callable] = None,
    fit_kwargs_fn: Optional[Callable] = None,
    return_models: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list]:
    """Nested CV with XGBoost + Optuna HP search.

    `y` is in *canonical* {-1, 0, 1} form.  This function remaps to XGB
    {0, 1, 2} for model fitting and remaps predictions back to canonical
    for reporting -- so all metrics, confusion matrices, and CSV columns
    are in the canonical space.  Experiment scripts never touch XGB labels.

    Parameters
    ----------
    X, y : np.ndarray
        Feature matrix and integer-encoded labels (canonical {-1, 0, 1}).
    groups : np.ndarray or None
        Group keys for StratifiedGroupKFold; pass None for plain StratifiedKFold.
    outer_cv : sklearn CV splitter
        The outer CV strategy. If it accepts a `groups` kwarg, `groups` is passed.
    inner_cv : sklearn CV splitter OR int
        Inner CV strategy. If an int, it is used as `n_splits` for a fresh
        StratifiedKFold (groups ignored at the inner level for simplicity).
    n_trials : int
        Optuna trials per outer fold.
    seed : int
        Random seed.
    n_jobs : int
        Number of Optuna trials to run in parallel.  Passed to
        ``study.optimize(n_jobs=n_jobs)``.  ``n_jobs=1`` is sequential
        (the safe default).  ``n_jobs>1`` parallelises the *trials*
        across processes; XGBoost itself uses ``n_jobs=-1`` *inside*
        each trial (see ``XGB_FIXED_PARAMS``), so the total parallelism
        is roughly ``n_jobs * XGB_threads`` -- on a 16-core laptop, keep
        this at ~8 and let XGBoost use the remaining cores per trial.
    inner_metric : str
        One of 'mlogloss', 'accuracy', 'macro_f1', 'balanced_accuracy'.
    preprocess_fn : callable, optional
        ``(X, y) -> (X', y')`` applied to the *training* split of every
        outer and inner fold before fitting.  `y` is in *XGB* space when
        this is called (we have already remapped).  Used by E3 (SMOTENC)
        and E5 (scaling).
    fit_kwargs_fn : callable, optional
        ``(X, y) -> dict`` of extra kwargs passed to ``model.fit()`` on the
        training split.  `y` is in *XGB* space when this is called.  Used
        by E3 V1/V2 (sample_weight).
    return_models : bool
        If True, also return the list of fitted outer-fold models.

    Returns
    -------
    pd.DataFrame
        Per-fold results with columns: fold, best_params, test_macro_f1,
        test_per_class_f1_json, test_acc, test_balanced_acc,
        test_confusion_matrix_json, best_iteration, n_train, n_test,
        train_class_counts, test_class_counts.
        All label values are in canonical {-1, 0, 1} form.
    """
    from sklearn.model_selection import StratifiedKFold, train_test_split

    if isinstance(inner_cv, int):
        inner_cv_obj = StratifiedKFold(n_splits=inner_cv, shuffle=True, random_state=seed)
    else:
        inner_cv_obj = inner_cv

    # Note: `y` is in canonical {-1, 0, 1} form throughout this function.
    # The canonical -> XGB remap is done by `xgb_inner_objective` for the
    # inner HP search and by us, locally, for the final early-stopping
    # refit.  No raw XGB label ever leaves the model boundary.

    rows: list[dict] = []
    fitted_models: list = []

    for fold_idx, (tr_idx, te_idx) in enumerate(_yield_splits(outer_cv, X, y, groups)):
        X_tr_raw, X_te = X[tr_idx], X[te_idx]
        y_tr_raw, y_te = y[tr_idx], y[te_idx]  # both canonical

        direction = _direction_for(inner_metric)
        sampler = TPESampler(seed=seed + fold_idx * 100)
        # NOTE: `n_jobs` is a kwarg of `study.optimize`, NOT of
        # `optuna.create_study` -- `create_study` does not accept it
        # (passing it raises `TypeError: create_study() got an unexpected
        # keyword argument 'n_jobs'`).  See:
        #   https://optuna.readthedocs.io/en/stable/reference/study.html
        study = optuna.create_study(direction=direction, sampler=sampler)

        def _objective(trial):
            return xgb_inner_objective(
                trial, X_tr_raw, y_tr_raw,             # canonical
                inner_folds=inner_cv_obj.n_splits,
                seed=seed + fold_idx * 100,
                inner_metric=inner_metric,
                preprocess_fn=preprocess_fn,
                fit_kwargs_fn=fit_kwargs_fn,
            )

        # `n_jobs` parallelises Optuna trials across processes.  XGBoost
        # itself uses `n_jobs=-1` per trial (see XGB_FIXED_PARAMS), so
        # keep `n_jobs` modest (~8 on a 16-core laptop) to avoid
        # oversubscription.
        study.optimize(
            _objective,
            n_trials=n_trials,
            n_jobs=n_jobs,
            show_progress_bar=False,
        )
        best_params = study.best_params

        # Apply preprocess_fn to the outer train (y in canonical here).
        X_tr_final, y_tr_final = X_tr_raw, y_tr_raw
        if preprocess_fn is not None:
            X_tr_final, y_tr_final = preprocess_fn(X_tr_final, y_tr_final)

        # Now remap to XGB for the final fit (XGBoost requires 0/1/2).
        y_tr_final_xgb = encode_labels(y_tr_final)
        y_te_xgb = encode_labels(y_te)

        X_es_tr, X_es_val, y_es_tr_xgb, y_es_val_xgb = train_test_split(
            X_tr_final, y_tr_final_xgb,
            test_size=0.2,
            stratify=y_tr_final_xgb,
            random_state=seed + fold_idx * 100,
        )

        final_model = make_xgb_classifier(best_params, seed=seed + fold_idx * 100)
        es_kwargs: dict[str, Any] = {
            "eval_set": [(X_es_val, y_es_val_xgb)],
            "verbose": False,
        }
        if fit_kwargs_fn is not None:
            # Compute weights on the actual data being fit (X_es_tr), not on
            # the full outer train (X_tr_final) -- otherwise the weight array
            # length does not match the batch size.  `y` here is XGB.
            es_kwargs.update(fit_kwargs_fn(X_es_tr, y_es_tr_xgb))
        final_model.fit(X_es_tr, y_es_tr_xgb, **es_kwargs)
        best_iteration = getattr(final_model, "best_iteration", None)

        y_pred_xgb = final_model.predict(X_te)
        y_proba = final_model.predict_proba(X_te)
        # XGB -> canonical for reporting.
        y_pred_canonical = decode_xgb_predictions(y_pred_xgb)
        metrics = compute_metrics(y_te, y_pred_canonical, y_proba)

        rows.append({
            "fold": fold_idx,
            "best_params": json.dumps(best_params, default=str),
            "test_macro_f1": metrics["macro_f1"],
            "test_per_class_f1_json": json.dumps(metrics["per_class_f1"]),
            "test_acc": metrics["accuracy"],
            "test_balanced_acc": metrics["balanced_accuracy"],
            "test_confusion_matrix_json": json.dumps(metrics["confusion_matrix"]),
            "best_iteration": int(best_iteration) if best_iteration is not None else -1,
            "n_train": int(len(y_tr_final)),
            "n_test": int(len(y_te)),
            "train_class_counts": json.dumps(
                {INV_LABEL_MAPPING[int(c)]: int(count)
                 for c, count in zip(*np.unique(y_tr_final, return_counts=True))}
            ),
            "test_class_counts": json.dumps(
                {INV_LABEL_MAPPING[int(c)]: int(count)
                 for c, count in zip(*np.unique(y_te, return_counts=True))}
            ),
        })
        fitted_models.append(final_model)
        _logger.info("  fold %d | n_train=%d n_test=%d | macro_f1=%.4f acc=%.4f | best_iter=%s",
                     fold_idx, len(y_tr_final), len(y_te),
                     metrics["macro_f1"], metrics["accuracy"], best_iteration)

    df = pd.DataFrame(rows)
    if return_models:
        return df, fitted_models
    return df


def nested_cv_classifier(
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    outer_cv,
    model_factory: Callable[[], Any],
    fit_kwargs_fn: Optional[Callable] = None,
    return_models: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list]:
    """Nested CV for an arbitrary sklearn-compatible classifier (no HP search).

    `y` is in *canonical* {-1, 0, 1} form.  This function remaps to XGB
    {0, 1, 2} for model fitting and remaps predictions back to canonical,
    so a model that requires 0/1/2 (e.g. XGBoost) and a model that
    doesn't (e.g. DummyClassifier, LogisticRegression) can both be driven
    by the same canonical-y interface.  For the non-XGBoost models the
    XGB remap is harmless -- the integer values are just a 1-to-1
    transformation of the canonical labels.

    Parameters
    ----------
    X, y : np.ndarray
        Feature matrix and integer-encoded labels (canonical {-1, 0, 1}).
    groups : np.ndarray or None
        Group keys for StratifiedGroupKFold; pass None for plain StratifiedKFold.
    outer_cv : sklearn CV splitter
        The outer CV strategy. If it accepts a `groups` kwarg, `groups` is passed.
    model_factory : callable
        Zero-arg callable that returns a fresh (unfit) estimator.
    fit_kwargs_fn : callable, optional
        ``(X, y) -> dict`` of extra kwargs passed to ``model.fit()`` on the
        training split.  `y` is in *XGB* space when this is called.
    return_models : bool
        If True, also return the list of fitted outer-fold models.

    Returns
    -------
    pd.DataFrame
        Per-fold results; all label values are in canonical {-1, 0, 1} form.
    """
    rows: list[dict] = []
    fitted_models: list = []

    # `y` is in canonical {-1, 0, 1} form.  We remap to XGB {0, 1, 2}
    # before fit so the XGBoost variant in E10 (V4) works without
    # changes; for the other variants (DummyClassifier, LogisticRegression)
    # the remap is a 1-to-1 integer transform and is semantically a no-op.
    # Predictions are decoded back to canonical before compute_metrics.

    y_xgb = encode_labels(y)

    for fold_idx, (tr_idx, te_idx) in enumerate(_yield_splits(outer_cv, X, y_xgb, groups)):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr_xgb, y_te_xgb = y_xgb[tr_idx], y_xgb[te_idx]

        model = model_factory()
        kwargs: dict[str, Any] = {}
        if fit_kwargs_fn is not None:
            kwargs.update(fit_kwargs_fn(X_tr, y_tr_xgb))
        model.fit(X_tr, y_tr_xgb, **kwargs)

        y_pred_xgb = model.predict(X_te)
        y_pred_canonical = decode_xgb_predictions(y_pred_xgb)
        y_proba = model.predict_proba(X_te) if hasattr(model, "predict_proba") else None
        y_te_canonical = y[te_idx]
        metrics = compute_metrics(y_te_canonical, y_pred_canonical, y_proba)

        rows.append({
            "fold": fold_idx,
            "test_macro_f1": metrics["macro_f1"],
            "test_per_class_f1_json": json.dumps(metrics["per_class_f1"]),
            "test_acc": metrics["accuracy"],
            "test_balanced_acc": metrics["balanced_accuracy"],
            "test_confusion_matrix_json": json.dumps(metrics["confusion_matrix"]),
            "n_train": int(len(y_tr_xgb)),
            "n_test": int(len(y_te_canonical)),
        })
        fitted_models.append(model)
        _logger.info("  fold %d | n_train=%d n_test=%d | macro_f1=%.4f acc=%.4f",
                     fold_idx, len(y_tr_xgb), len(y_te_canonical),
                     metrics["macro_f1"], metrics["accuracy"])

    df = pd.DataFrame(rows)
    if return_models:
        return df, fitted_models
    return df


# =============================================================================
# Metrics
# =============================================================================

def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Compute the standard zooimprovement metric bundle in canonical space.

    `y_true` and `y_pred` are canonical {-1, 0, 1} labels.  `y_proba` is
    the raw output of `model.predict_proba()` -- its columns are in the
    (loss, nne, gof) order, which matches the canonical axis.

    The returned `per_class_*` lists and `confusion_matrix` are ordered
    along the (loss, nne, gof) axis (i.e. the canonical label order).
    """
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, confusion_matrix,
        f1_score, log_loss, precision_score, recall_score,
    )
    labels = list(CANONICAL_LABEL_ORDER)
    out: dict[str, Any] = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class_f1": [float(x) for x in f1_score(y_true, y_pred, average=None, zero_division=0, labels=labels)],
        "per_class_precision": [float(x) for x in precision_score(y_true, y_pred, average=None, zero_division=0, labels=labels)],
        "per_class_recall": [float(x) for x in recall_score(y_true, y_pred, average=None, zero_division=0, labels=labels)],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if y_proba is not None:
        try:
            out["log_loss"] = float(log_loss(y_true, y_proba, labels=labels))
        except ValueError:
            out["log_loss"] = float("nan")
    return out


def per_class_table(y_true, y_pred) -> pd.DataFrame:
    """Return a per-class precision/recall/F1/support table, labelled.

    Rows are ordered along the (loss, nne, gof) axis.
    """
    m = compute_metrics(y_true, y_pred)
    rows = []
    for i, label_int in enumerate(CANONICAL_LABEL_ORDER):
        name = LABEL_NAMES[label_int]
        rows.append({
            "class": name,
            "label_int": int(label_int),
            "precision": m["per_class_precision"][i],
            "recall": m["per_class_recall"][i],
            "f1": m["per_class_f1"][i],
            "support": int(np.sum(np.asarray(y_true) == label_int)),
        })
    return pd.DataFrame(rows)


# =============================================================================
# IO
# =============================================================================

def validate_predictions(predictions: pd.DataFrame) -> None:
    """Sanity check: predictions dataframe must use canonical labels only.

    Looks for the columns emitted by E9 (and any other script that uses
    `C.LABEL_NAMES`): `pred_label` and `true_label`.  If they are present,
    their unique values must be a subset of {-1, 0, 1}.  Raises
    ValueError if raw XGBoost 0/1/2 labels are found -- this catches
    regressions where `decode_xgb_predictions` is forgotten.
    """
    if not isinstance(predictions, pd.DataFrame) or predictions.empty:
        return
    for col in ("pred_label", "true_label"):
        if col in predictions.columns:
            values = set(int(v) for v in np.unique(predictions[col].astype(int)).tolist())
            allowed = set(CANONICAL_LABEL_ORDER)
            extra = values - allowed
            if extra:
                raise ValueError(
                    f"Column '{col}' in predictions contains non-canonical labels: "
                    f"{sorted(extra)}. Allowed: {sorted(allowed)}. "
                    f"Apply common.decode_xgb_predictions() before saving."
                )


def save_run(out_dir: Path,
             results_df: pd.DataFrame,
             summary: dict,
             predictions: pd.DataFrame,
             hps: pd.DataFrame,
             log_text: str,
             figures: Optional[dict[str, "Path"]] = None) -> None:
    """Persist one experiment's outputs to ``out_dir``.

    Validates `predictions` for canonical labels before writing; see
    `validate_predictions`.
    """
    validate_predictions(predictions)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)

    results_df.to_csv(out_dir / "results.csv", index=False)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    hps.to_csv(out_dir / "hps.csv", index=False)
    with open(out_dir / "log.txt", "w") as f:
        f.write(log_text)

    if figures:
        for name, src in figures.items():
            src = Path(src)
            if src.exists():
                dst = out_dir / "figures" / src.name
                try:
                    import shutil
                    shutil.copy2(src, dst)
                except Exception:
                    pass


def default_out_dir(script_name: str, override: Optional[str] = None) -> Path:
    """Resolve the default output directory under results/zooimprovement/."""
    if override:
        return Path(override)
    return PROJECT_ROOT / "results" / "zooimprovement" / script_name


# =============================================================================
# Convenience: standard XGBoost outer CV (used by E1, E2, E3, E5, E6, E7)
# =============================================================================

def make_outer_cv(group_strategy: str, outer_folds: int, seed: int):
    """Build the outer CV splitter for E1..E7 according to the group strategy.

    group_strategy in {
        'plain',                  # StratifiedKFold, no groups
        'position',               # StratifiedGroupKFold, groups=position
        'position_ssp',           # StratifiedGroupKFold, groups=(species, subunit, position)
        'pmid',                   # StratifiedGroupKFold, groups=pmid
        'full',                   # StratifiedGroupKFold, groups=(species, subunit, position, pmid)
    }
    """
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    if group_strategy == "plain":
        return StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    if group_strategy in ("position", "position_ssp", "pmid", "full"):
        return StratifiedGroupKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    raise ValueError(f"Unknown group_strategy: {group_strategy!r}")


def select_groups(df: pd.DataFrame, group_strategy: str) -> Optional[np.ndarray]:
    """Pick the right group array for a given group_strategy."""
    if group_strategy == "plain":
        return None
    if group_strategy == "position":
        return make_position_only_key(df)
    if group_strategy == "position_ssp":
        return make_position_group_key(df)
    if group_strategy == "pmid":
        return make_pmid_group_key(df)
    if group_strategy == "full":
        return make_full_group_key(df)
    raise ValueError(f"Unknown group_strategy: {group_strategy!r}")


# =============================================================================
# Convenience: pytest wrapper for E2
# =============================================================================

def run_pytest(test_path: Path) -> tuple[int, str]:
    """Run the common tests via pytest; return (returncode, output)."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(test_path), "-q", "--tb=short"],
        capture_output=True, text=True,
    )
    return proc.returncode, proc.stdout + "\n" + proc.stderr


# =============================================================================
# Convenience: sample-weight helpers for E3
# =============================================================================

def inverse_freq_weights(y: np.ndarray, power: float = 1.0) -> np.ndarray:
    """Return sample weights proportional to (1 / class_freq) ** power.

    `y` can be in either label space (canonical or XGB); the function only
    uses the class frequencies, not the actual integer values.
    """
    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    freq = dict(zip(classes.tolist(), counts.tolist()))
    n = len(y)
    weights = np.zeros(n, dtype=np.float64)
    for c in classes:
        mask = (y == c)
        if power == 0.0:
            weights[mask] = 1.0
        else:
            weights[mask] = (1.0 / freq[int(c)]) ** power
    weights = weights / max(weights.mean(), 1e-12)
    return weights


def make_sample_weight_fn(strategy: str) -> Optional[Callable]:
    """Return a fit_kwargs_fn that builds sample weights according to ``strategy``.

    The returned callable receives `(X, y)` where `y` is in *XGB* space
    (the `nested_cv_xgb` and `nested_cv_classifier` remap canonical -> XGB
    before invoking this function).
    """
    if strategy == "none":
        return None
    if strategy == "inverse":
        return lambda X, y: {"sample_weight": inverse_freq_weights(y, power=1.0)}
    if strategy == "sqrt":
        return lambda X, y: {"sample_weight": inverse_freq_weights(y, power=0.5)}
    raise ValueError(f"Unknown sample_weight strategy: {strategy!r}")


def make_oversample_fn(strategy: str, cat_indices: Sequence[int], seed: int = 42):
    """Return a preprocess_fn that oversamples the training split.

    The returned callable receives `(X, y)` where `y` is in *XGB* space
    (the `nested_cv_xgb` remap canonical -> XGB before invoking this
    function); SMOTE/SMOTENC require labels in [0, num_class), which is
    exactly what the XGB space provides.

    strategy in {'smotenc', 'smote_tomek'}. Requires imblearn.
    """
    if not IMBLEARN_AVAILABLE:
        raise ImportError("imbalanced-learn is not installed; install with `pip install imbalanced-learn`")
    if strategy == "smotenc":
        from imblearn.over_sampling import SMOTENC
        def fn(X, y):
            sm = SMOTENC(categorical_features=list(cat_indices), random_state=seed, k_neighbors=3)
            return sm.fit_resample(X, y)
        return fn
    if strategy == "smote_tomek":
        from imblearn.combine import SMOTETomek
        from imblearn.over_sampling import SMOTENC
        from imblearn.over_sampling import SMOTE
        def fn(X, y):
            if len(cat_indices) > 0:
                sm = SMOTETomek(
                    smote=SMOTENC(categorical_features=list(cat_indices),
                                  random_state=seed, k_neighbors=3),
                    random_state=seed,
                )
            else:
                sm = SMOTETomek(smote=SMOTE(random_state=seed), random_state=seed)
            return sm.fit_resample(X, y)
        return fn
    raise ValueError(f"Unknown oversample strategy: {strategy!r}")


# =============================================================================
# Convenience: BLOSUM62 + Grantham tables (for E10)
# =============================================================================

BLOSUM62_MATRIX: dict[tuple[str, str], int] = {
    ('A','A'): 4,('A','R'):-1,('A','N'):-2,('A','D'):-2,('A','C'): 0,('A','Q'):-1,('A','E'):-1,('A','G'): 0,('A','H'):-2,('A','I'):-1,
    ('A','L'):-1,('A','K'):-1,('A','M'):-1,('A','F'):-2,('A','P'):-1,('A','S'): 1,('A','T'): 0,('A','W'):-3,('A','Y'):-2,('A','V'): 0,
    ('R','A'):-1,('R','R'): 5,('R','N'): 0,('R','D'):-2,('R','C'):-3,('R','Q'): 1,('R','E'): 0,('R','G'):-2,('R','H'): 0,('R','I'):-3,
    ('R','L'):-2,('R','K'): 2,('R','M'):-1,('R','F'):-3,('R','P'):-2,('R','S'):-1,('R','T'):-1,('R','W'):-3,('R','Y'):-2,('R','V'):-3,
    ('N','A'):-2,('N','R'): 0,('N','N'): 6,('N','D'): 1,('N','C'):-3,('N','Q'): 0,('N','E'): 0,('N','G'): 0,('N','H'): 1,('N','I'):-3,
    ('N','L'):-3,('N','K'): 0,('N','M'):-2,('N','F'):-3,('N','P'):-2,('N','S'): 1,('N','T'): 0,('N','W'):-4,('N','Y'):-2,('N','V'):-3,
    ('D','A'):-2,('D','R'):-2,('D','N'): 1,('D','D'): 6,('D','C'):-3,('D','Q'): 0,('D','E'): 2,('D','G'):-1,('D','H'):-1,('D','I'):-3,
    ('D','L'):-4,('D','K'):-1,('D','M'):-3,('D','F'):-3,('D','P'):-1,('D','S'): 0,('D','T'):-1,('D','W'):-4,('D','Y'):-3,('D','V'):-3,
    ('C','A'): 0,('C','R'):-3,('C','N'):-3,('C','D'):-3,('C','C'): 9,('C','Q'):-3,('C','E'):-4,('C','G'):-3,('C','H'):-3,('C','I'):-1,
    ('C','L'):-1,('C','K'):-3,('C','M'):-1,('C','F'):-2,('C','P'):-3,('C','S'):-1,('C','T'):-1,('C','W'):-2,('C','Y'):-2,('C','V'):-1,
    ('Q','A'):-1,('Q','R'): 1,('Q','N'): 0,('Q','D'): 0,('Q','C'):-3,('Q','Q'): 5,('Q','E'): 2,('Q','G'):-2,('Q','H'): 0,('Q','I'):-3,
    ('Q','L'):-2,('Q','K'): 1,('Q','M'): 0,('Q','F'):-3,('Q','P'):-1,('Q','S'): 0,('Q','T'):-1,('Q','W'):-2,('Q','Y'):-1,('Q','V'):-2,
    ('E','A'):-1,('E','R'): 0,('E','N'): 0,('E','D'): 2,('E','C'):-4,('E','Q'): 2,('E','E'): 5,('E','G'):-2,('E','H'): 0,('E','I'):-3,
    ('E','L'):-3,('E','K'): 1,('E','M'):-2,('E','F'):-3,('E','P'):-1,('E','S'): 0,('E','T'):-1,('E','W'):-3,('E','Y'):-2,('E','V'):-2,
    ('G','A'): 0,('G','R'):-2,('G','N'): 0,('G','D'):-1,('G','C'):-3,('G','Q'):-2,('G','E'):-2,('G','G'): 6,('G','H'):-2,('G','I'):-4,
    ('G','L'):-4,('G','K'):-2,('G','M'):-3,('G','F'):-3,('G','P'):-2,('G','S'): 0,('G','T'):-2,('G','W'):-2,('G','Y'):-3,('G','V'):-3,
    ('H','A'):-2,('H','R'): 0,('H','N'): 1,('H','D'):-1,('H','C'):-3,('H','Q'): 0,('H','E'): 0,('H','G'):-2,('H','H'): 8,('H','I'):-3,
    ('H','L'):-3,('H','K'):-1,('H','M'):-2,('H','F'):-1,('H','P'):-2,('H','S'):-1,('H','T'):-2,('H','W'):-2,('H','Y'): 2,('H','V'):-3,
    ('I','A'):-1,('I','R'):-3,('I','N'):-3,('I','D'):-3,('I','C'):-1,('I','Q'):-3,('I','E'):-3,('I','G'):-4,('I','H'):-3,('I','I'): 4,
    ('I','L'): 2,('I','K'):-3,('I','M'): 1,('I','F'): 0,('I','P'):-3,('I','S'):-2,('I','T'):-1,('I','W'):-3,('I','Y'):-1,('I','V'): 3,
    ('L','A'):-1,('L','R'):-2,('L','N'):-3,('L','D'):-4,('L','C'):-1,('L','Q'):-2,('L','E'):-3,('L','G'):-4,('L','H'):-3,('L','I'): 2,
    ('L','L'): 4,('L','K'):-2,('L','M'): 2,('L','F'): 0,('L','P'):-3,('L','S'):-2,('L','T'):-1,('L','W'):-2,('L','Y'):-1,('L','V'): 1,
    ('K','A'):-1,('K','R'): 2,('K','N'): 0,('K','D'):-1,('K','C'):-3,('K','Q'): 1,('K','E'): 1,('K','G'):-2,('K','H'):-1,('K','I'):-3,
    ('K','L'):-2,('K','K'): 5,('K','M'):-1,('K','F'):-3,('K','P'):-1,('K','S'): 0,('K','T'):-1,('K','W'):-3,('K','Y'):-2,('K','V'):-2,
    ('M','A'):-1,('M','R'):-1,('M','N'):-2,('M','D'):-3,('M','C'):-1,('M','Q'): 0,('M','E'):-2,('M','G'):-3,('M','H'):-2,('M','I'): 1,
    ('M','L'): 2,('M','K'):-1,('M','M'): 5,('M','F'): 0,('M','P'):-2,('M','S'):-1,('M','T'):-1,('M','W'):-1,('M','Y'):-1,('M','V'): 1,
    ('F','A'):-2,('F','R'):-3,('F','N'):-3,('F','D'):-3,('F','C'):-2,('F','Q'):-3,('F','E'):-3,('F','G'):-3,('F','H'):-1,('F','I'): 0,
    ('F','L'): 0,('F','K'):-3,('F','M'): 0,('F','F'): 6,('F','P'):-4,('F','S'):-2,('F','T'):-2,('F','W'): 1,('F','Y'): 3,('F','V'):-1,
    ('P','A'):-1,('P','R'):-2,('P','N'):-2,('P','D'):-1,('P','C'):-3,('P','Q'):-1,('P','E'):-1,('P','G'):-2,('P','H'):-2,('P','I'):-3,
    ('P','L'):-3,('P','K'):-1,('P','M'):-2,('P','F'):-4,('P','S'):-1,('P','T'):-1,('P','W'):-4,('P','Y'):-3,('P','V'):-2,('P','P'): 7,
    ('S','A'): 1,('S','R'):-1,('S','N'): 1,('S','D'): 0,('S','C'):-1,('S','Q'): 0,('S','E'): 0,('S','G'): 0,('S','H'):-1,('S','I'):-2,
    ('S','L'):-2,('S','K'): 0,('S','M'):-1,('S','F'):-2,('S','P'):-1,('S','S'): 4,('S','T'): 1,('S','W'):-3,('S','Y'):-2,('S','V'):-2,
    ('T','A'): 0,('T','R'):-1,('T','N'): 0,('T','D'):-1,('T','C'):-1,('T','Q'):-1,('T','E'):-1,('T','G'):-2,('T','H'):-2,('T','I'):-1,
    ('T','L'):-1,('T','K'):-1,('T','M'):-1,('T','F'):-2,('T','P'):-1,('T','S'): 1,('T','T'): 5,('T','W'):-2,('T','Y'):-2,('T','V'): 0,
    ('W','A'):-3,('W','R'):-3,('W','N'):-4,('W','D'):-4,('W','C'):-2,('W','Q'):-2,('W','E'):-3,('W','G'):-2,('W','H'):-2,('W','I'):-3,
    ('W','L'):-2,('W','K'):-3,('W','M'):-1,('W','F'): 1,('W','P'):-4,('W','S'):-3,('W','T'):-2,('W','W'):11,('W','Y'): 2,('W','V'):-3,
    ('Y','A'):-2,('Y','R'):-2,('Y','N'):-2,('Y','D'):-3,('Y','C'):-2,('Y','Q'):-1,('Y','E'):-2,('Y','G'):-3,('Y','H'): 2,('Y','I'):-1,
    ('Y','L'):-1,('Y','K'):-2,('Y','M'):-1,('Y','F'): 3,('Y','P'):-3,('Y','S'):-2,('Y','T'):-2,('Y','W'): 2,('Y','Y'): 7,('Y','V'):-1,
    ('V','A'): 0,('V','R'):-3,('V','N'):-3,('V','D'):-3,('V','C'):-1,('V','Q'):-2,('V','E'):-2,('V','G'):-3,('V','H'):-3,('V','I'): 3,
    ('V','L'): 1,('V','K'):-2,('V','M'): 1,('V','F'):-1,('V','P'):-2,('V','S'):-2,('V','T'): 0,('V','W'):-3,('V','Y'):-1,('V','V'): 4,
}


_GRANTHAM_ROWS: list[tuple[str, int, int, int]] = [
    ('S',  3,  9, 32), ('R',  7, 10, 124), ('L',  4,  4, 111), ('P',  3,  5, 32.5),
    ('T',  3,  8, 61),  ('A',  1,  5, 31),  ('V',  3,  3, 84),  ('G',  0,  6, 3),
    ('I',  4,  4, 111),('F',  7,  2, 132), ('Y',  7,  6, 136), ('C',  2,  6, 55),
    ('H',  6,  8, 81), ('Q',  4,  7, 85),  ('N',  2, 10, 56),  ('K',  5, 10, 119),
    ('D',  1, 12, 54), ('E',  1, 12, 83),  ('M',  4,  5, 105), ('W', 10,  5, 170),
]
_GRANTHAM_AA: list[str] = [r[0] for r in _GRANTHAM_ROWS]
_GRANTHAM_C:  list[int] = [r[1] for r in _GRANTHAM_ROWS]
_GRANTHAM_P:  list[int] = [r[2] for r in _GRANTHAM_ROWS]
_GRANTHAM_V:  list[int] = [r[3] for r in _GRANTHAM_ROWS]


def _grantham_matrix() -> dict[tuple[str, str], float]:
    """Build the 20x20 Grantham distance matrix (computed once)."""
    import math
    n = len(_GRANTHAM_AA)
    M = {}
    for i in range(n):
        for j in range(n):
            a1, a2 = _GRANTHAM_AA[i], _GRANTHAM_AA[j]
            dc = abs(_GRANTHAM_C[i] - _GRANTHAM_C[j])
            dp = abs(_GRANTHAM_P[i] - _GRANTHAM_P[j])
            dv = abs(_GRANTHAM_V[i] - _GRANTHAM_V[j])
            d = math.sqrt(1.833 * dc * dc + 0.1018 * dp * dp + 0.000399 * dv * dv)
            M[(a1, a2)] = d
    return M


GRANTHAM_MATRIX: dict[tuple[str, str], float] = _grantham_matrix()


def blosum62_score(wt: str, mut: str) -> float:
    """Return the BLOSUM62 substitution score of (wt, mut). 0 if either is missing."""
    if not wt or not mut:
        return 0.0
    wt = str(wt).upper().strip()
    mut = str(mut).upper().strip()
    return float(BLOSUM62_MATRIX.get((wt, mut), 0))


def grantham_distance(wt: str, mut: str) -> float:
    """Return the Grantham distance between wt and mut. 0 if either is missing."""
    if not wt or not mut:
        return 0.0
    wt = str(wt).upper().strip()
    mut = str(mut).upper().strip()
    return float(GRANTHAM_MATRIX.get((wt, mut), 0.0))


def featurise_blosum62(df: pd.DataFrame) -> np.ndarray:
    """Return a (N, 1) feature matrix: BLOSUM62(wt_aa, mut_aa)."""
    scores = np.array([blosum62_score(w, m) for w, m in zip(df["wildtype_aa"], df["variant_aa"])],
                      dtype=np.float32).reshape(-1, 1)
    return scores


def featurise_grantham(df: pd.DataFrame) -> np.ndarray:
    """Return a (N, 1) feature matrix: Grantham(wt_aa, mut_aa)."""
    scores = np.array([grantham_distance(w, m) for w, m in zip(df["wildtype_aa"], df["variant_aa"])],
                      dtype=np.float32).reshape(-1, 1)
    return scores


# =============================================================================
# Categorical-feature indices for the 'combined' encoding
# =============================================================================

def combined_categorical_indices(n_features: int) -> list[int]:
    """Return the indices of one-hot (categorical) features in the combined matrix.

    Heuristic: the last 5 columns are subunit_onehot (*3) + species_onehot (*2).
    """
    if n_features < 5:
        return []
    return list(range(n_features - 5, n_features))
