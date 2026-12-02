"""Helper library for the NnE species-transfer hypothesis notebook.

This module deliberately reuses the *existing* v3 artifacts:

* ``results.csv`` — per-(model, condition, seed, fold) metrics, including
  per-class F1/precision/recall and the 3x3 confusion matrix.
* ``hps.csv`` — the best hyperparameters selected by Optuna for each cell.
* ``models/*.joblib`` — the fitted outer-fold models (when ``--save-models``
  was used).

Only the cheap models (LR, GNB, KNN, RF) are ever retrained, and only with
*fixed* hyperparameters taken from ``hps.csv`` (no Optuna), so the notebook
runs in minutes rather than hours.

All paths are relative to the repository root.  The notebook should be run
from the repository root (or from ``scripts/analysis``); the module resolves
the root itself.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# The structural features depend on PDB_ID, which is read at import time by
# vep.config.  The no-physchem runs in this repo were produced with 6BQN.
os.environ.setdefault("PDB_ID", "6BQN")

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vep.data.loader import load_mutation_data
from vep.training.v3.runner import _encode_features_v3, _select_groups_v3
from vep.training.v3.cross_validation import (
    _build_v3_model,
    _fit_v3_model,
    _predict_v3_model,
    compute_metrics_v3,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PDB_ID = "6BQN"
DEFAULT_TAG = "v3_hpc_no_physchem"
RESULTS_ROOT = PROJECT_ROOT / "results" / "zooimprovement_hpc_v3" / "species_transfer" / PDB_ID

LABELS = [-1, 0, 1]  # canonical (LoF, NnE, GoF)
CLASS_NAMES = {-1: "LoF", 0: "NnE", 1: "GoF"}
NNE_IDX = 1  # index of NnE in the canonical label order

# Cheap models used for the causal retraining tests (H1, H7).
CHEAP_MODELS = ["logistic_regression", "gaussian_nb", "knn", "random_forest"]

# Condition seed offsets used by species_transfer_cv_v3.
CONDITION_OFFSET = {"human_only": 0, "mouse_only": 100, "mixed": 200}

# Canonical palettes (shared with the main notebook).
COND_COLORS = {"human_only": "#4C72B0", "mouse_only": "#DD8452", "mixed": "#55A868"}
COND_LABELS = {"human_only": "Human-only", "mouse_only": "Mouse-only", "mixed": "Mixed"}
COND_ORDER = ["human_only", "mouse_only", "mixed"]
NEUTRAL = ["#8172B3", "#937860", "#DA8BC3", "#8C8C8C"]
CLASS_COLORS = {
    "loss-of-function": "#C44E52",
    "no-net-effect": "#8172B3",
    "gain-of-function": "#4C72B0",
}
SPECIES_COLORS = {"human": "#4C72B0", "mouse": "#DD8452"}

# ---------------------------------------------------------------------------
# Feature-group logic (copied from run_species_transfer_no_physchem.py)
# ---------------------------------------------------------------------------

_PHYSIO_PATTERNS = [
    "hydrophob", "polarity", "volume", "molecular_weight",
    "charge", "isoelectric", "aromaticity", "secondary_structure",
    "bulkiness", "flexibility", "net_charge",
    "helix_propensity", "sheet_propensity",
]


def drop_physicochemical(
    X: np.ndarray, feature_names: Sequence[str]
) -> Tuple[np.ndarray, List[str]]:
    """Drop the physicochemical columns, mirroring the no-physchem run."""
    drop = {
        i for i, n in enumerate(feature_names)
        if any(p in n.lower() for p in _PHYSIO_PATTERNS)
    }
    keep = np.array([i not in drop for i in range(X.shape[1])])
    return X[:, keep], [n for i, n in enumerate(feature_names) if keep[i]]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_no_physchem_data(pdb_id: str = PDB_ID) -> Dict[str, Any]:
    """Load the curated data and reproduce the no-physchem feature matrix.

    Returns a dict with ``df`` (valid rows only), ``X``, ``y``, ``species``,
    ``groups``, and ``feature_names``.
    """
    os.environ["PDB_ID"] = pdb_id
    df = load_mutation_data(source="curated", use_flag_filter=True)

    X_full, y, feature_names_full = _encode_features_v3(df, encoding="combined")
    X, feature_names = drop_physicochemical(X_full, feature_names_full)

    species = df["species"].astype(str).values
    groups_full = _select_groups_v3(df, "position_ssp")

    valid = y != -99
    X = X[valid]
    y = y[valid]
    species = species[valid]
    groups = groups_full[valid] if groups_full is not None else None
    df_valid = df.loc[valid].reset_index(drop=True)

    return {
        "df": df_valid,
        "X": X,
        "y": y,
        "species": species,
        "groups": groups,
        "feature_names": feature_names,
    }


def human_arrays(data: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Return (X_human, y_human, groups_human)."""
    mask = data["species"] == "human"
    g = data["groups"][mask] if data["groups"] is not None else None
    return data["X"][mask], data["y"][mask], g


def mouse_arrays(data: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (X_mouse, y_mouse)."""
    mask = data["species"] == "mouse"
    return data["X"][mask], data["y"][mask]


def outer_splits(data: Dict[str, Any], outer_seed: int, n_splits: int = 5):
    """Reproduce the outer StratifiedGroupKFold splits for one outer seed."""
    from sklearn.model_selection import StratifiedGroupKFold

    X_h, y_h, g_h = human_arrays(data)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=outer_seed)
    return list(cv.split(X_h, y_h, groups=g_h))


# ---------------------------------------------------------------------------
# Existing results
# ---------------------------------------------------------------------------

def load_results(tag: str = DEFAULT_TAG) -> pd.DataFrame:
    """Load and parse all ``results.csv`` files for a tag."""
    dirs = sorted(glob.glob(str(RESULTS_ROOT / f"{tag}_seeds*")))
    frames = []
    for d in dirs:
        p = Path(d) / "results.csv"
        if p.exists():
            t = pd.read_csv(p)
            t["run_dir"] = d
            frames.append(t)
    if not frames:
        raise FileNotFoundError(f"No results.csv found under {RESULTS_ROOT}/{tag}_seeds*")

    res = pd.concat(frames, ignore_index=True)
    res["outer_seed"] = res["seed"] // 1000
    for col in ("per_class_f1", "per_class_precision", "per_class_recall", "confusion_matrix"):
        res[col] = res[col].apply(json.loads)
    res["best_params"] = res["best_params"].apply(json.loads)
    return res


def per_class_summary(res: pd.DataFrame, class_idx: int = NNE_IDX) -> pd.DataFrame:
    """Mean/std per-class metrics and predicted-class rate per model/condition."""
    rows = []
    for (model, condition), g in res.groupby(["model", "condition"]):
        f1 = np.array([x[class_idx] for x in g["per_class_f1"]], dtype=float)
        prec = np.array([x[class_idx] for x in g["per_class_precision"]], dtype=float)
        rec = np.array([x[class_idx] for x in g["per_class_recall"]], dtype=float)
        cms = np.array([np.asarray(x, dtype=float) for x in g["confusion_matrix"]])
        pred_rate = cms[:, :, class_idx].sum(axis=1) / cms.sum(axis=(1, 2))
        rows.append({
            "model": model,
            "condition": condition,
            "n_runs": len(g),
            "f1_mean": f1.mean(),
            "f1_std": f1.std(ddof=1) if len(f1) > 1 else 0.0,
            "precision_mean": prec.mean(),
            "recall_mean": rec.mean(),
            "pred_rate_mean": pred_rate.mean(),
        })
    return pd.DataFrame(rows).sort_values(["model", "condition"]).reset_index(drop=True)


def condition_pivot(summary: pd.DataFrame, value: str = "f1_mean") -> pd.DataFrame:
    """Pivot a per-class summary to model x condition."""
    return summary.pivot(index="model", columns="condition", values=value)


# ---------------------------------------------------------------------------
# H3: feature-distribution comparison
# ---------------------------------------------------------------------------

def _rbf_mmd(X: np.ndarray, Y: np.ndarray, gamma: Optional[float] = None) -> float:
    """Unbiased-ish RBF MMD^2 estimate (median-heuristic gamma)."""
    from sklearn.metrics.pairwise import rbf_kernel

    if gamma is None:
        Z = np.vstack([X, Y])
        d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
        med = np.median(d2[d2 > 0])
        gamma = 1.0 / med if med > 0 else 1.0
    Kxx = rbf_kernel(X, X, gamma=gamma)
    Kyy = rbf_kernel(Y, Y, gamma=gamma)
    Kxy = rbf_kernel(X, Y, gamma=gamma)
    return float(Kxx.mean() + Kyy.mean() - 2.0 * Kxy.mean())


def distribution_stats(data: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per-feature KS statistics and an MMD summary for human vs mouse NnE.

    Returns ``(ks_df, mmd_df)``.
    """
    from scipy.stats import ks_2samp

    X, y, species = data["X"], data["y"], data["species"]
    human_nne = (species == "human") & (y == 0)
    mouse_nne = (species == "mouse") & (y == 0)
    human_other = (species == "human") & (y != 0)
    mouse_other = (species == "mouse") & (y != 0)

    rows = []
    for j, name in enumerate(data["feature_names"]):
        stat, p = ks_2samp(X[human_nne, j], X[mouse_nne, j])
        rows.append({"feature": name, "ks_stat": stat, "ks_p": p})
    ks_df = pd.DataFrame(rows).sort_values("ks_stat", ascending=False).reset_index(drop=True)

    mmd_rows = []
    for label, a, b in [
        ("human_NnE vs mouse_NnE", human_nne, mouse_nne),
        ("human_NnE vs human_nonNnE", human_nne, human_other),
        ("mouse_NnE vs mouse_nonNnE", mouse_nne, mouse_other),
        ("human_all vs mouse_all", species == "human", species == "mouse"),
    ]:
        mmd_rows.append({
            "comparison": label,
            "n_a": int(a.sum()),
            "n_b": int(b.sum()),
            "mmd2": _rbf_mmd(X[a], X[b]),
        })
    return ks_df, pd.DataFrame(mmd_rows)


# ---------------------------------------------------------------------------
# H4: hyperparameter comparison
# ---------------------------------------------------------------------------

def hp_comparison(res: pd.DataFrame) -> pd.DataFrame:
    """Compare best HPs across conditions for each (model, outer_seed, fold)."""
    rows = []
    for (model, outer_seed, fold), g in res.groupby(["model", "outer_seed", "fold"]):
        by_cond = {r["condition"]: r["best_params"] for _, r in g.iterrows()}
        if not {"human_only", "mouse_only", "mixed"}.issubset(by_cond):
            continue
        rows.append({
            "model": model,
            "outer_seed": outer_seed,
            "fold": fold,
            "human_vs_mouse_same": by_cond["human_only"] == by_cond["mouse_only"],
            "human_vs_mixed_same": by_cond["human_only"] == by_cond["mixed"],
            "mouse_vs_mixed_same": by_cond["mouse_only"] == by_cond["mixed"],
            "human_params": by_cond["human_only"],
            "mouse_params": by_cond["mouse_only"],
            "mixed_params": by_cond["mixed"],
        })
    return pd.DataFrame(rows)


def f1_variance_decomposition(res: pd.DataFrame, class_idx: int = NNE_IDX) -> pd.DataFrame:
    """Within-condition vs between-condition variance of per-class F1."""
    rows = []
    for model, g in res.groupby("model"):
        cond_means = {}
        cond_vars = {}
        for condition, gc in g.groupby("condition"):
            vals = np.array([x[class_idx] for x in gc["per_class_f1"]], dtype=float)
            cond_means[condition] = vals.mean()
            cond_vars[condition] = vals.var(ddof=1) if len(vals) > 1 else 0.0
        if len(cond_means) < 2:
            continue
        rows.append({
            "model": model,
            "mean_human": cond_means.get("human_only", np.nan),
            "mean_mouse": cond_means.get("mouse_only", np.nan),
            "mean_mixed": cond_means.get("mixed", np.nan),
            "within_std_mean": float(np.sqrt(np.mean(list(cond_vars.values())))),
            "between_range": float(max(cond_means.values()) - min(cond_means.values())),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# H5: label conflicts
# ---------------------------------------------------------------------------

def load_conflicts() -> pd.DataFrame:
    """Load the pre-curation within-identity conflicting annotations.

    NOTE: this file (``data/processed/conflicting_annotations.csv``) is derived
    from the pre-curation data and is NOT the dataset used by the main
    experiment.  Use :func:`curated_conflicts` for the curated dataset.
    """
    p = PROJECT_ROOT / "data" / "provenance" / "conflicting_annotations.csv"
    return pd.read_csv(p, sep=";")


# Mutation identity columns used to detect conflicting effect labels.
CONFLICT_ID_COLS = [
    "species", "protein_subunit", "mutation_position", "wildtype_aa", "variant_aa",
]


def curated_conflicts(data: Dict[str, Any]) -> pd.DataFrame:
    """Conflicting effect labels within the curated dataset actually used.

    Returns the rows whose mutation identity (species, subunit, position,
    wildtype, variant) carries more than one distinct ``effect`` label.
    """
    df = data["df"]
    counts = df.groupby(CONFLICT_ID_COLS)["effect"].nunique()
    conflicting = counts[counts > 1].index
    if len(conflicting) == 0:
        return df.iloc[0:0].copy()
    return (
        df.set_index(CONFLICT_ID_COLS)
        .loc[conflicting]
        .reset_index()
    )


def conflict_summary(conflicts: pd.DataFrame) -> pd.DataFrame:
    """Count conflicts by species and effect."""
    return (
        conflicts.groupby(["species", "effect"])
        .size()
        .reset_index(name="n_conflicts")
        .sort_values(["species", "n_conflicts"], ascending=[True, False])
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# H6: near-duplicate clustering
# ---------------------------------------------------------------------------

def mouse_nne_clusters(data: Dict[str, Any]) -> pd.DataFrame:
    """Cluster mouse NnE rows by (subunit, position) and by PMID."""
    df, y, species = data["df"], data["y"], data["species"]
    mask = (species == "mouse") & (y == 0)
    sub = df.loc[mask].copy()
    by_pos = sub.groupby(["protein_subunit", "mutation_position"]).size()
    by_pmid = sub.groupby("pmid").size()
    return pd.DataFrame({
        "grouping": ["subunit+position", "pmid"],
        "n_rows": [len(sub), len(sub)],
        "n_clusters": [len(by_pos), len(by_pmid)],
        "effective_n_ratio": [len(by_pos) / len(sub), len(by_pmid) / len(sub)],
    })


# ---------------------------------------------------------------------------
# Saved-model prediction (H2/H5/H6 without retraining)
# ---------------------------------------------------------------------------

def find_model_file(
    run_dir: str, condition: str, fold: int, model: str, seed: int
) -> Optional[str]:
    """Find the saved joblib for one (condition, fold, model, seed) cell."""
    pattern = f"{condition}_fold{fold}_{model}_seed{seed}_*.joblib"
    files = sorted(glob.glob(str(Path(run_dir) / "models" / pattern)))
    return files[-1] if files else None


def predict_saved_models(
    data: Dict[str, Any],
    res: pd.DataFrame,
    models: Optional[Sequence[str]] = None,
    outer_seeds: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """Load saved models and produce per-sample predictions on human test folds.

    Returns a long DataFrame with one row per (model, condition, outer_seed,
    fold, test sample).
    """
    import joblib

    if models is None:
        models = sorted(res["model"].unique())
    if outer_seeds is None:
        outer_seeds = sorted(res["outer_seed"].unique())[:3]

    X_h, y_h, _ = human_arrays(data)
    split_cache: Dict[int, list] = {}
    rows = []

    subset = res[res["model"].isin(models) & res["outer_seed"].isin(outer_seeds)]
    for _, r in subset.iterrows():
        outer_seed = int(r["outer_seed"])
        fold = int(r["fold"])
        if outer_seed not in split_cache:
            split_cache[outer_seed] = outer_splits(data, outer_seed)
        _, te = split_cache[outer_seed][fold]

        mf = find_model_file(
            r["run_dir"], r["condition"], fold, r["model"], int(r["seed"])
        )
        if mf is None:
            continue
        try:
            model = joblib.load(mf)
            y_pred, y_proba = _predict_v3_model(model, X_h[te], r["model"])
        except Exception as exc:  # pragma: no cover - version mismatch fallback
            warnings.warn(
                f"Could not load/predict {mf} ({type(exc).__name__}: {exc}); "
                "skipping this cell. Use the fixed-HP retraining cells for a "
                "version-independent result."
            )
            continue

        for i, sample_idx in enumerate(te):
            row = {
                "model": r["model"],
                "condition": r["condition"],
                "outer_seed": outer_seed,
                "fold": fold,
                "sample_idx": int(sample_idx),
                "y_true": int(y_h[sample_idx]),
                "y_pred": int(y_pred[i]),
            }
            if y_proba is not None:
                row["p_lof"] = float(y_proba[i, 0])
                row["p_nne"] = float(y_proba[i, 1])
                row["p_gof"] = float(y_proba[i, 2])
            else:
                row["p_lof"] = row["p_nne"] = row["p_gof"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# Global NnE prevalences used as the "source" prior for each condition.
SOURCE_NNE_PRIOR = {
    "human_only": 26 / 71,
    "mouse_only": 112 / 225,
    "mixed": (26 + 112) / (71 + 225),
}


def prior_correction(
    preds: pd.DataFrame,
    target_prior: float = 26 / 71,
) -> pd.DataFrame:
    """Prior-shift simulation on the saved-model probabilities (no retraining).

    For each condition, the three class probabilities are re-weighted by
    ``target_prior / source_prior`` (source priors are the global training
    prevalences) and renormalised.  The corrected prediction is the argmax.
    This is a diagnostic, not a replacement for proper calibration.
    """
    out = preds.copy()
    for (model, condition), g in out.groupby(["model", "condition"]):
        src_prior = SOURCE_NNE_PRIOR.get(condition, target_prior)
        if src_prior <= 0:
            continue
        scale = np.array([1.0, target_prior / src_prior, 1.0])
        P = g[["p_lof", "p_nne", "p_gof"]].to_numpy(dtype=float) * scale
        P = P / P.sum(axis=1, keepdims=True)
        out.loc[g.index, "p_nne_corrected"] = P[:, 1]
        out.loc[g.index, "y_pred_corrected"] = np.array(LABELS)[P.argmax(axis=1)]
    return out


# ---------------------------------------------------------------------------
# Fixed-HP retraining (H1, H7)
# ---------------------------------------------------------------------------

def get_best_params(
    res: pd.DataFrame, model: str, condition: str, seed: int, fold: int
) -> Optional[Dict[str, Any]]:
    """Look up the Optuna best params for one cell."""
    row = res[
        (res["model"] == model)
        & (res["condition"] == condition)
        & (res["seed"] == seed)
        & (res["fold"] == fold)
    ]
    if row.empty:
        return None
    return row.iloc[0]["best_params"]


def train_fixed_hp(
    model_name: str,
    params: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    imbalance: str = "cost_sensitive",
) -> Dict[str, Any]:
    """Fit one model with fixed HPs and return its metric bundle."""
    model = _build_v3_model(model_name, params, seed, imbalance)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _fit_v3_model(model, X_train, y_train, model_name, imbalance)
        y_pred, y_proba = _predict_v3_model(model, X_test, model_name)
    metrics = compute_metrics_v3(y_test, y_pred, y_proba)
    metrics["y_pred"] = y_pred
    metrics["y_proba"] = y_proba
    return metrics


def _condition_seed(outer_seed: int, fold: int, condition: str) -> int:
    return outer_seed * 1000 + fold + CONDITION_OFFSET[condition]


def species_ablation(
    data: Dict[str, Any],
    res: pd.DataFrame,
    models: Sequence[str] = CHEAP_MODELS,
    outer_seeds: Optional[Sequence[int]] = None,
    conditions: Sequence[str] = ("mouse_only", "mixed"),
) -> pd.DataFrame:
    """H1: retrain cheap models with and without the species indicator features.

    HPs are held fixed at the values selected in the original run, so the
    only change is the feature set.
    """
    if outer_seeds is None:
        outer_seeds = sorted(res["outer_seed"].unique())[:3]

    species_cols = [
        i for i, n in enumerate(data["feature_names"]) if "species_" in n.lower()
    ]
    X_abl = np.delete(data["X"], species_cols, axis=1)

    X_h, y_h, _ = human_arrays(data)
    X_m, y_m = mouse_arrays(data)
    X_h_abl = np.delete(X_h, species_cols, axis=1)
    X_m_abl = np.delete(X_m, species_cols, axis=1)

    rows = []
    for model in models:
        for outer_seed in outer_seeds:
            splits = outer_splits(data, outer_seed)
            for fold, (tr, te) in enumerate(splits):
                for condition in conditions:
                    seed = _condition_seed(outer_seed, fold, condition)
                    params = get_best_params(res, model, condition, seed, fold)
                    if params is None:
                        continue
                    for variant, Xh, Xm in [
                        ("with_species", X_h, X_m),
                        ("no_species", X_h_abl, X_m_abl),
                    ]:
                        if condition == "mouse_only":
                            X_tr, y_tr = Xm, y_m
                        else:
                            X_tr = np.vstack([Xh[tr], Xm])
                            y_tr = np.concatenate([y_h[tr], y_m])
                        metrics = train_fixed_hp(
                            model, params, X_tr, y_tr, Xh[te], y_h[te], seed
                        )
                        rows.append({
                            "model": model,
                            "condition": condition,
                            "variant": variant,
                            "outer_seed": outer_seed,
                            "fold": fold,
                            "nne_f1": metrics["per_class_f1"][NNE_IDX],
                            "nne_precision": metrics["per_class_precision"][NNE_IDX],
                            "nne_recall": metrics["per_class_recall"][NNE_IDX],
                        })
    return pd.DataFrame(rows)


def human_nne_only(
    data: Dict[str, Any],
    res: pd.DataFrame,
    models: Sequence[str] = CHEAP_MODELS,
    outer_seeds: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """H7: train on mouse + human NnE only, vs the full mixed training set.

    HPs are taken from the original ``mixed`` run and held fixed.
    """
    if outer_seeds is None:
        outer_seeds = sorted(res["outer_seed"].unique())[:3]

    X_h, y_h, _ = human_arrays(data)
    X_m, y_m = mouse_arrays(data)

    rows = []
    for model in models:
        for outer_seed in outer_seeds:
            splits = outer_splits(data, outer_seed)
            for fold, (tr, te) in enumerate(splits):
                seed = _condition_seed(outer_seed, fold, "mixed")
                params = get_best_params(res, model, "mixed", seed, fold)
                if params is None:
                    continue

                # Full mixed training set.
                X_mixed = np.vstack([X_h[tr], X_m])
                y_mixed = np.concatenate([y_h[tr], y_m])
                # Mouse + human NnE only.
                human_nne_tr = tr[y_h[tr] == 0]
                X_nne = np.vstack([X_h[human_nne_tr], X_m])
                y_nne = np.concatenate([y_h[human_nne_tr], y_m])

                for variant, X_tr, y_tr in [
                    ("mixed_full", X_mixed, y_mixed),
                    ("mouse_plus_human_nne", X_nne, y_nne),
                ]:
                    metrics = train_fixed_hp(
                        model, params, X_tr, y_tr, X_h[te], y_h[te], seed
                    )
                    rows.append({
                        "model": model,
                        "variant": variant,
                        "outer_seed": outer_seed,
                        "fold": fold,
                        "n_train": len(y_tr),
                        "nne_f1": metrics["per_class_f1"][NNE_IDX],
                        "nne_precision": metrics["per_class_precision"][NNE_IDX],
                        "nne_recall": metrics["per_class_recall"][NNE_IDX],
                    })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Convenience: run the cheap analyses in one call
# ---------------------------------------------------------------------------

def run_quick_analyses(
    tag: str = DEFAULT_TAG,
    n_seeds: int = 3,
    models: Sequence[str] = CHEAP_MODELS,
) -> Dict[str, Any]:
    """Run the analysis-only parts (H2-H6) and return a dict of results."""
    data = load_no_physchem_data()
    res = load_results(tag)
    outer_seeds = sorted(res["outer_seed"].unique())[:n_seeds]

    summary = per_class_summary(res)
    ks_df, mmd_df = distribution_stats(data)
    hp_df = hp_comparison(res)
    var_df = f1_variance_decomposition(res)
    conflicts = load_conflicts()
    conflict_df = conflict_summary(conflicts)
    clusters = mouse_nne_clusters(data)
    preds = predict_saved_models(data, res, models=models, outer_seeds=outer_seeds)

    return {
        "data": data,
        "res": res,
        "outer_seeds": outer_seeds,
        "summary": summary,
        "ks": ks_df,
        "mmd": mmd_df,
        "hp": hp_df,
        "variance": var_df,
        "conflicts": conflict_df,
        "clusters": clusters,
        "preds": preds,
    }


# ===========================================================================
# KNN / RF focused analyses (H1, H2, H3, H4, H7)
# ===========================================================================

def resample_to_prior(
    X: np.ndarray,
    y: np.ndarray,
    target_prior: float,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample (X, y) so that P(NnE) == target_prior.

    Classes that need more samples are oversampled with replacement; classes
    that need fewer are undersampled without replacement.  The total n is kept
    equal to the input n.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    n_nne = int(round(target_prior * n))
    n_other = n - n_nne
    nne = np.where(y == 0)[0]
    other = np.where(y != 0)[0]
    nne_idx = rng.choice(nne, size=n_nne, replace=n_nne > len(nne))
    other_idx = rng.choice(other, size=n_other, replace=n_other > len(other))
    idx = np.concatenate([nne_idx, other_idx])
    rng.shuffle(idx)
    return X[idx], y[idx]


def train_fixed_hp_resampled(
    model_name: str,
    params: Dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int,
    target_prior: float,
    imbalance: str = "cost_sensitive",
) -> Dict[str, Any]:
    """Fit with fixed HPs on a training set resampled to ``target_prior``."""
    X_rs, y_rs = resample_to_prior(X_train, y_train, target_prior, seed=seed)
    return train_fixed_hp(
        model_name, params, X_rs, y_rs, X_test, y_test, seed, imbalance=imbalance
    )


def feature_ablation(
    data: Dict[str, Any],
    res: pd.DataFrame,
    features_to_remove: Sequence[str],
    models: Sequence[str] = CHEAP_MODELS,
    outer_seeds: Optional[Sequence[int]] = None,
    conditions: Sequence[str] = ("mouse_only", "mixed"),
) -> pd.DataFrame:
    """Retrain with and without a set of named features, HPs held fixed."""
    if outer_seeds is None:
        outer_seeds = sorted(res["outer_seed"].unique())[:3]

    remove_idx = [
        i for i, n in enumerate(data["feature_names"]) if n in set(features_to_remove)
    ]
    X_h, y_h, _ = human_arrays(data)
    X_m, y_m = mouse_arrays(data)
    X_h_abl = np.delete(X_h, remove_idx, axis=1)
    X_m_abl = np.delete(X_m, remove_idx, axis=1)

    rows = []
    for model in models:
        for outer_seed in outer_seeds:
            splits = outer_splits(data, outer_seed)
            for fold, (tr, te) in enumerate(splits):
                for condition in conditions:
                    seed = _condition_seed(outer_seed, fold, condition)
                    params = get_best_params(res, model, condition, seed, fold)
                    if params is None:
                        continue
                    for variant, Xh, Xm in [
                        ("with_features", X_h, X_m),
                        ("no_features", X_h_abl, X_m_abl),
                    ]:
                        if condition == "mouse_only":
                            X_tr, y_tr = Xm, y_m
                        else:
                            X_tr = np.vstack([Xh[tr], Xm])
                            y_tr = np.concatenate([y_h[tr], y_m])
                        metrics = train_fixed_hp(
                            model, params, X_tr, y_tr, Xh[te], y_h[te], seed
                        )
                        rows.append({
                            "model": model,
                            "condition": condition,
                            "variant": variant,
                            "outer_seed": outer_seed,
                            "fold": fold,
                            "nne_f1": metrics["per_class_f1"][NNE_IDX],
                            "nne_precision": metrics["per_class_precision"][NNE_IDX],
                            "nne_recall": metrics["per_class_recall"][NNE_IDX],
                        })
    return pd.DataFrame(rows)


def hp_transfer(
    data: Dict[str, Any],
    res: pd.DataFrame,
    models: Sequence[str] = CHEAP_MODELS,
    outer_seeds: Optional[Sequence[int]] = None,
    source_condition: str = "human_only",
    target_conditions: Sequence[str] = ("mouse_only", "mixed"),
) -> pd.DataFrame:
    """Train target conditions with the HPs selected in ``source_condition``."""
    if outer_seeds is None:
        outer_seeds = sorted(res["outer_seed"].unique())[:3]

    X_h, y_h, _ = human_arrays(data)
    X_m, y_m = mouse_arrays(data)

    rows = []
    for model in models:
        for outer_seed in outer_seeds:
            splits = outer_splits(data, outer_seed)
            for fold, (tr, te) in enumerate(splits):
                src_seed = _condition_seed(outer_seed, fold, source_condition)
                params = get_best_params(res, model, source_condition, src_seed, fold)
                if params is None:
                    continue
                for condition in target_conditions:
                    seed = _condition_seed(outer_seed, fold, condition)
                    if condition == "mouse_only":
                        X_tr, y_tr = X_m, y_m
                    else:
                        X_tr = np.vstack([X_h[tr], X_m])
                        y_tr = np.concatenate([y_h[tr], y_m])
                    metrics = train_fixed_hp(
                        model, params, X_tr, y_tr, X_h[te], y_h[te], seed
                    )
                    rows.append({
                        "model": model,
                        "condition": condition,
                        "hp_source": source_condition,
                        "outer_seed": outer_seed,
                        "fold": fold,
                        "nne_f1": metrics["per_class_f1"][NNE_IDX],
                        "nne_precision": metrics["per_class_precision"][NNE_IDX],
                        "nne_recall": metrics["per_class_recall"][NNE_IDX],
                    })
    return pd.DataFrame(rows)


def species_separability(data: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Per-feature KS (human vs mouse) and species-classification accuracy."""
    from scipy.stats import ks_2samp
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    X, y, sp = data["X"], data["y"], data["species"]
    feat = np.array(data["feature_names"])
    human, mouse = sp == "human", sp == "mouse"

    rows = []
    for j, f in enumerate(feat):
        stat, p = ks_2samp(X[human, j], X[mouse, j])
        rows.append({"feature": f, "ks_human_vs_mouse": stat, "p": p})
    ks_df = pd.DataFrame(rows).sort_values(
        "ks_human_vs_mouse", ascending=False
    ).reset_index(drop=True)

    y_sp = (sp == "mouse").astype(int)
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
    acc = {
        "LR_all": float(cross_val_score(lr, X, y_sp, cv=cv).mean()),
        "RF_all": float(cross_val_score(rf, X, y_sp, cv=cv).mean()),
    }
    keep = ~np.isin(feat, ["eng_species_mouse", "eng_species_human"])
    acc["LR_no_species"] = float(cross_val_score(lr, X[:, keep], y_sp, cv=cv).mean())
    acc["RF_no_species"] = float(cross_val_score(rf, X[:, keep], y_sp, cv=cv).mean())
    return ks_df, acc
