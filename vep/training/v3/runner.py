"""
vep.training.v3.runner — v3 high-level orchestrators for the ablation
and species-transfer experiments.

This module is the v3 counterpart to
[scripts/experiments/run_ablation.py](../../../scripts/experiments/run_ablation.py:1)
and
[scripts/experiments/run_comparison.py](../../../scripts/experiments/run_comparison.py:1).
The v3 runners are thin orchestrators: they load the data, encode the
features, build the group keys, and call :func:`nested_cv_v3` or
:func:`species_transfer_cv_v3` from :mod:`vep.training.v3.cross_validation`.
They never import from ``vep.models.registry``,
``vep.training.cross_validation`` (v1/v2), or ``vep.training.runner`` (v1/v2).

The v3 path reuses the v1 data loading and feature-encoding utilities
(``vep.data.loader.load_mutation_data`` and
``vep.features.noah_original.CombinedFeatureEncoder``); these are pure
v1 utilities, not v2 logic, so reusing them keeps the v3 subpackage
100% self-contained without re-implementing data access.

The v3 path does NOT reuse ``scripts.zooimprovement.common`` (which
contains the v2 sample-weight helpers and the v1 group-key utilities)
to keep the v3 subpackage independent of the v1/v2 ZOOimprovement suite.

Output convention (v3):

* Ablation: ``results/zooimprovement_hpc_v3/ablation/{PDB_ID}/{tag}/``
* Species-transfer: ``results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/{tag}/``

For each (model, encoding) cell, the runner writes:

* ``results.csv`` — one row per (seed, fold), with per-class F1,
  macro-F1, accuracy, balanced accuracy, confusion matrix, and best HPs.
* ``hps.csv`` — one row per (seed, fold) with the best HPs in JSON form.
* ``summary.json`` — per-cell aggregate (mean ± std macro-F1, per-class
  F1 mean, the imbalance strategy used, etc.).
* ``log.txt`` — full stdout including the per-fold score, the imbalance
  dispatch, and any per-trial Optuna failures.

Version: v3.0.0  (created 2026-06-16; v1 of the v3 subpackage).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# v1 utilities (reused — pure data loading, no v2 logic)
from vep.data.loader import load_mutation_data
from vep.features.noah_original import CombinedFeatureEncoder

# v3 subpackage imports
from vep.training.v3.model_registry import (
    AVAILABLE_MODELS_V3,
    V3_IMBALANCE_STRATEGIES,
)
from vep.training.v3.cross_validation import (
    nested_cv_v3,
    species_transfer_cv_v3,
    V3ConditionFoldResult,
)


# =============================================================================
# Project path / env helpers
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]  # vep/training/v3 -> vep -> repo root
RESULTS_DIR = PROJECT_ROOT / "results"


# =============================================================================
# Label encoding (v3 canonical {-1, 0, +1})
# =============================================================================
# Mirrors the v1 canonical label encoding in
# [scripts/zooimprovement/common.py:152-167](scripts/zooimprovement/common.py:152)
# (the v3 path keeps the same canonical space).

V3_LABEL_MAPPING: Dict[str, int] = {
    "loss-of-function": -1,
    "no-net-effect": 0,
    "gain-of-function": 1,
}
V3_INV_LABEL_MAPPING: Dict[int, str] = {v: k for k, v in V3_LABEL_MAPPING.items()}
V3_LABEL_ORDER = (-1, 0, 1)  # (loss, nne, gof)


def _labels_from_dataframe_v3(df: pd.DataFrame) -> np.ndarray:
    """Map the 'effect' column to canonical {-1, 0, +1} integer labels."""
    effects = df["effect"].astype(str).str.lower().str.strip()
    return effects.map(V3_LABEL_MAPPING).fillna(-99).astype(np.int64).values


# =============================================================================
# Group key generation (v3 — re-implemented for subpackage independence)
# =============================================================================

def _stable_hash(*parts: Any) -> str:
    s = "|".join(str(p) for p in parts)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _make_position_only_key_v3(df: pd.DataFrame) -> np.ndarray:
    """Group key = mutation_position (the bare column, no hashing)."""
    return df["mutation_position"].astype(str).values


def _make_position_group_key_v3(df: pd.DataFrame) -> np.ndarray:
    """Group key = (species, subunit, position) hashed together."""
    keys = (
        df["species"].astype(str) + "|" +
        df["protein_subunit"].astype(str) + "|" +
        df["mutation_position"].astype(str)
    )
    return np.array([_stable_hash(k) for k in keys.values])


def _make_pmid_group_key_v3(df: pd.DataFrame) -> np.ndarray:
    """Group key = PMID (as string)."""
    return df["pmid"].astype(str).values


def _make_full_group_key_v3(df: pd.DataFrame) -> np.ndarray:
    """Group key = (species, subunit, position, PMID) hashed together."""
    keys = (
        df["species"].astype(str) + "|" +
        df["protein_subunit"].astype(str) + "|" +
        df["mutation_position"].astype(str) + "|" +
        df["pmid"].astype(str)
    )
    return np.array([_stable_hash(k) for k in keys.values])


def _select_groups_v3(df: pd.DataFrame, cv_splitter: str) -> Optional[np.ndarray]:
    """Pick the right group array for a given cv_splitter."""
    if cv_splitter == "plain":
        return None
    if cv_splitter == "position":
        return _make_position_only_key_v3(df)
    if cv_splitter == "position_ssp":
        return _make_position_group_key_v3(df)
    if cv_splitter == "pmid":
        return _make_pmid_group_key_v3(df)
    if cv_splitter == "full":
        return _make_full_group_key_v3(df)
    raise ValueError(f"Unknown cv_splitter: {cv_splitter!r}")


def _make_outer_cv_v3(cv_splitter: str, n_outer_folds: int, seed: int):
    """Build the v3 outer CV splitter."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    if cv_splitter == "plain":
        return StratifiedKFold(n_splits=n_outer_folds, shuffle=True, random_state=seed)
    if cv_splitter in ("position", "position_ssp", "pmid", "full"):
        return StratifiedGroupKFold(n_splits=n_outer_folds, shuffle=True, random_state=seed)
    raise ValueError(f"Unknown cv_splitter: {cv_splitter!r}")


# =============================================================================
# Feature encoding (v3 — supports all 4 encodings)
# =============================================================================

def _encode_features_v3(df: pd.DataFrame, encoding: str = "combined") -> tuple:
    """Encode the DataFrame for the v3 path.

    Supports ``"ordinal"``, ``"onehot"``, ``"fullseq"``, and ``"combined"``
    encodings.  For ``"fullseq"``, wildtype sequences are loaded lazily
    from :func:`vep.data.loader.load_wildtype_sequences`.

    Returns ``(X, y_canonical, feature_names)``.
    """
    if encoding == "combined":
        from vep.features.noah_original import CombinedFeatureEncoder
        encoder = CombinedFeatureEncoder()
        X = encoder.fit_transform(df)
        feature_names = list(encoder.get_feature_names_out())
    elif encoding == "ordinal":
        from vep.data.encoders import OrdinalEncoder
        encoder = OrdinalEncoder(scale=False)
        X = encoder.fit_transform(df)
        feature_names = encoder.feature_names  # 4 features
    elif encoding == "onehot":
        from vep.data.encoders import OneHotEncoder
        encoder = OneHotEncoder(scale=False)
        X = encoder.fit_transform(df)
        feature_names = [f"feat_{i}" for i in range(X.shape[1])]
    elif encoding == "fullseq":
        from vep.data.encoders import FullSequenceEncoder
        from vep.data.loader import load_wildtype_sequences
        wt_sequences = load_wildtype_sequences()
        encoder = FullSequenceEncoder(scale=False)
        X = encoder.fit_transform(df, wildtype_sequences=wt_sequences)
        feature_names = [f"seq_pos_{i}" for i in range(X.shape[1])]
    else:
        raise ValueError(
            f"Unknown encoding: {encoding!r}.  "
            f"Supported: 'ordinal', 'onehot', 'fullseq', 'combined'."
        )
    y = _labels_from_dataframe_v3(df)
    return X, y, feature_names


# =============================================================================
# Feature-group ablation helpers (v3 — for the combined encoding only)
# =============================================================================
# For the ``combined`` encoding, the feature groups are defined by
# pattern-matching the feature names.  This mirrors the v2 logic in
# [scripts/experiments/run_ablation.py:84-147](scripts/experiments/run_ablation.py:84).
# Only the ``combined`` encoding has named features with discernible groups;
# the other three encodings (ordinal, onehot, fullseq) produce opaque
# feature vectors and are not ablated.

V3_ABLATION_GROUP_NAMES = ["physicochemical", "structural", "sequential_evolutionary"]


def _build_v3_feature_groups(feature_names: list[str]) -> dict[str, list[int]]:
    """Map ablation group names to column indices for the ``combined`` encoding.

    Uses keyword patterns to assign each feature name to one of three groups:
    ``physicochemical``, ``structural``, or ``sequential_evolutionary``.

    Parameters
    ----------
    feature_names : list of str
        Feature names from :meth:`CombinedFeatureEncoder.get_feature_names_out`.

    Returns
    -------
    dict[str, list[int]]
        Mapping from group name to list of column indices.
    """
    groups: dict[str, list[int]] = {}

    # Physicochemical: any feature mentioning an amino-acid property.
    _PHYSIO_PATTERNS = [
        "hydrophob", "polarity", "volume", "molecular_weight",
        "charge", "isoelectric", "aromaticity", "secondary_structure",
        "bulkiness", "flexibility", "net_charge",
        "helix_propensity", "sheet_propensity",
    ]
    groups["physicochemical"] = [
        i for i, n in enumerate(feature_names)
        if any(p in n.lower() for p in _PHYSIO_PATTERNS)
    ]

    # Structural: features derived from the 3-D PDB structure.
    _STRUCT_PATTERNS = [
        "rsa", "bfactor", "b_factor", "dssp", "cbeta",
        "ss_dssp", "is_unmappable",
    ]
    groups["structural"] = [
        i for i, n in enumerate(feature_names)
        if any(p in n.lower() for p in _STRUCT_PATTERNS)
    ]

    # Sequential / evolutionary: sequence context, conservation, metadata.
    _SEQ_PATTERNS = [
        "blosum", "aligned_position", "position_normalized",
        "subunit_", "species_",
    ]
    groups["sequential_evolutionary"] = [
        i for i, n in enumerate(feature_names)
        if any(p in n.lower() for p in _SEQ_PATTERNS)
    ]

    # Warn about unassigned features.
    assigned = set()
    for idxs in groups.values():
        assigned.update(idxs)
    unassigned = [n for i, n in enumerate(feature_names) if i not in assigned]
    if unassigned:
        warnings.warn(
            f"{len(unassigned)} features could not be assigned to any ablation group: "
            f"{unassigned[:10]}{'...' if len(unassigned) > 10 else ''}"
        )

    return groups


# =============================================================================
# Output writers (v3 — re-implemented for subpackage independence)
# =============================================================================

def _save_run_v3(
    out_dir: Path,
    results_df: pd.DataFrame,
    summary: Dict[str, Any],
    predictions_df: Optional[pd.DataFrame],
    hps_df: pd.DataFrame,
    log_text: str,
    figures: Optional[Dict[str, Path]] = None,
) -> None:
    """Persist one v3 experiment's outputs to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)

    results_df.to_csv(out_dir / "results.csv", index=False)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    if predictions_df is not None and not predictions_df.empty:
        predictions_df.to_csv(out_dir / "predictions.csv", index=False)
    hps_df.to_csv(out_dir / "hps.csv", index=False)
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


# =============================================================================
# run_ablation_v3 — high-level orchestrator for the v3 ablation
# =============================================================================

def run_ablation_v3(
    models: Sequence[str],
    encodings: Sequence[str] = ("combined",),
    data_source: str = "curated",
    n_outer_folds: int = 5,
    n_inner_folds: int = 3,
    n_trials: int = 30,
    seeds: Optional[Sequence[int]] = None,
    n_jobs: int = 1,
    output_dir: Optional[Path] = None,
    verbose: int = 0,
    cv_splitter: str = "position_ssp",
    imbalance: str = "cost_sensitive",
    optuna_objective: str = "macro_f1",
    tag: str = "v3_default",
    save_models: bool = False,
) -> pd.DataFrame:
    """Run the v3 ablation over a ``(model, encoding)`` grid.

    For the ``"combined"`` encoding, this performs a leave-one-feature-group-out
    ablation with 7 conditions:

    * ``"full"`` — all features
    * ``"drop_physicochemical"``, ``"drop_structural"``,
      ``"drop_sequential_evolutionary"`` — drop one group at a time
    * ``"only_physicochemical"``, ``"only_structural"``,
      ``"only_sequential_evolutionary"`` — keep only one group

    For other encodings (``ordinal``, ``onehot``, ``fullseq``), only the
    ``"full"`` condition is run (no named feature groups to ablate).

    Parameters
    ----------
    models : sequence of str
        Model names (must be in :data:`AVAILABLE_MODELS_V3`).
    encodings : sequence of str, default ("combined",)
        Encoding names.  Supports ``"ordinal"``, ``"onehot"``,
        ``"fullseq"``, and ``"combined"``.
    data_source : str, default "curated"
        Data source for :func:`vep.data.loader.load_mutation_data`.
    n_outer_folds, n_inner_folds : int
        Outer / inner CV folds.
    n_trials : int
        Optuna trials per (seed, outer fold).
    seeds : sequence of int, optional
        Random seeds (default: ``[42, 43, 44]``).
    n_jobs : int
        Optuna trials in parallel.
    output_dir : Path, optional
        Output directory.  Default:
        ``results/zooimprovement_hpc_v3/ablation/{PDB_ID}/{tag}/``.
    verbose : int
        Verbosity (0 = quiet, 1 = per-fold, 2 = per-trial).
    cv_splitter : str
        Outer CV splitter: one of ``"plain"``, ``"position"``,
        ``"position_ssp"``, ``"pmid"``, ``"full"``.
    imbalance : str
        One of the v3 CLI enum values (see :data:`V3_IMBALANCE_STRATEGIES`).
    optuna_objective : str
        Inner Optuna objective: ``"macro_f1"``, ``"mlogloss"``,
        ``"accuracy"``, ``"balanced_accuracy"``.
    tag : str, default "v3_default"
        Tag for the output subfolder (allows multiple v3 runs).

    Returns
    -------
    pd.DataFrame
        Per-fold results (one row per (model, encoding, condition, seed, fold)).
        For ``combined``, there are 7 condition rows per (model, seed, fold)
        (14 rows with 2 outer folds).

    Version: v3.1.0
    """
    if seeds is None:
        seeds = [42, 43, 44]
    if imbalance not in V3_IMBALANCE_STRATEGIES:
        raise ValueError(
            f"Unknown v3 imbalance: {imbalance!r}. "
            f"Valid: {V3_IMBALANCE_STRATEGIES}"
        )

    # Resolve output directory.
    if output_dir is None:
        pdb_id = os.environ.get("PDB_ID", "6WTH_6BQN")
        output_dir = RESULTS_DIR / "zooimprovement_hpc_v3" / "ablation" / pdb_id / tag
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # v3.1.2: model save directory (only created if save_models=True).
    model_save_dir = output_dir / "models" if save_models else None

    # Load data.
    df = load_mutation_data(source=data_source, use_flag_filter=True)
    log_lines: List[str] = [
        f"v3 ablation | tag={tag} | imbalance={imbalance} | cv_splitter={cv_splitter} | "
        f"optuna_objective={optuna_objective} | data={data_source} (n={len(df)})",
        f"models: {list(models)}",
        f"encodings: {list(encodings)}",
        f"seeds: {list(seeds)} | n_outer_folds={n_outer_folds} | n_inner_folds={n_inner_folds} | "
        f"n_trials={n_trials} | n_jobs={n_jobs}",
        "",
    ]

    all_results: List[pd.DataFrame] = []
    cell_summaries: List[Dict[str, Any]] = []

    for encoding in encodings:
        X, y_canonical, feature_names = _encode_features_v3(df, encoding=encoding)
        groups = _select_groups_v3(df, cv_splitter)

        # ── Build ablation conditions ───────────────────────────────────
        # For the ``combined`` encoding, create 7 conditions: full + 3
        # drop_* + 3 only_*.  For other encodings, just use the full matrix.
        conditions: list[tuple[str, np.ndarray, list[str]]] = [("full", X, list(feature_names))]

        if encoding == "combined":
            group_idx = _build_v3_feature_groups(feature_names)
            if verbose >= 1:
                print(f"  Feature groups for {encoding}:")
                for g, idxs in group_idx.items():
                    print(f"    {g}: {len(idxs)} features")

            # Drop one group at a time.
            for group, idxs in group_idx.items():
                if len(idxs) == 0:
                    continue
                keep_mask = np.ones(X.shape[1], dtype=bool)
                keep_mask[idxs] = False
                X_abl = X[:, keep_mask]
                names_abl = [n for i, n in enumerate(feature_names) if keep_mask[i]]
                conditions.append((f"drop_{group}", X_abl, names_abl))

            # Keep only one group (drop the other two).
            for group in V3_ABLATION_GROUP_NAMES:
                keep_mask = np.zeros(X.shape[1], dtype=bool)
                for g, idxs in group_idx.items():
                    if g == group:
                        keep_mask[idxs] = True
                if keep_mask.sum() == 0:
                    continue
                X_abl = X[:, keep_mask]
                names_abl = [n for i, n in enumerate(feature_names) if keep_mask[i]]
                conditions.append((f"only_{group}", X_abl, names_abl))

        for model_name in models:
            for cond_name, X_cond, names_cond in conditions:
                cell_log = (
                    f"\n=== v3 ablation | model={model_name} | encoding={encoding} | "
                    f"condition={cond_name} | n_features={X_cond.shape[1]} | "
                    f"imbalance={imbalance} ==="
                )
                print(cell_log)
                log_lines.append(cell_log)

                cell_rows: List[pd.DataFrame] = []
                for seed in seeds:
                    outer_cv = _make_outer_cv_v3(cv_splitter, n_outer_folds, seed)
                    df_fold = nested_cv_v3(
                        X_cond, y_canonical, groups,
                        outer_cv=outer_cv,
                        model_name=model_name,
                        encoding=encoding,
                        imbalance_strategy=imbalance,
                        inner_metric=optuna_objective,
                        n_trials=n_trials,
                        n_inner=n_inner_folds,
                        seed=seed,
                        n_jobs=n_jobs,
                        verbose=(verbose >= 1),
                        save_models=save_models,
                        model_save_dir=model_save_dir,
                    )
                    df_fold.insert(0, "condition", cond_name)
                    df_fold.insert(0, "seed", seed)
                    df_fold.insert(0, "model", model_name)
                    df_fold.insert(0, "encoding", encoding)
                    df_fold.insert(0, "imbalance", imbalance)
                    cell_rows.append(df_fold)
                cell_df = pd.concat(cell_rows, ignore_index=True) if cell_rows else pd.DataFrame()
                all_results.append(cell_df)

                # Per-cell summary (grouped by condition).
                if not cell_df.empty:
                    mean_f1 = float(cell_df["test_macro_f1"].mean())
                    std_f1 = float(cell_df["test_macro_f1"].std(ddof=1)) if len(cell_df) > 1 else 0.0
                    per_class = []
                    for js in cell_df["test_per_class_f1_json"]:
                        per_class.append(json.loads(js))
                    per_class_mean = np.mean(per_class, axis=0) if per_class else [0, 0, 0]
                    cell_summary = {
                        "model": model_name,
                        "encoding": encoding,
                        "condition": cond_name,
                        "imbalance": imbalance,
                        "n_seeds": len(seeds),
                        "n_folds_per_seed": n_outer_folds,
                        "mean_macro_f1": mean_f1,
                        "std_macro_f1": std_f1,
                        "per_class_f1_mean": per_class_mean.tolist(),
                        "n_cells": len(cell_df),
                    }
                    cell_summaries.append(cell_summary)
                    cell_log = (
                        f"  → {model_name}/{encoding}/{cond_name}/{imbalance} | "
                        f"mean_macro_f1={mean_f1:.4f} ± {std_f1:.4f} | "
                        f"per_class_f1={[f'{x:.3f}' for x in per_class_mean]}"
                    )
                    print(cell_log)
                    log_lines.append(cell_log)

    results_df = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    hps_cols = ["model", "encoding", "imbalance", "seed", "fold", "best_params"]
    if "condition" in results_df.columns:
        hps_cols.insert(3, "condition")
    hps_df = (
        results_df[hps_cols]
        if not results_df.empty
        else pd.DataFrame()
    )
    predictions_df = pd.DataFrame()  # v3 ablation does not save per-row predictions in v3.0.0

    summary = {
        "tag": tag,
        "imbalance": imbalance,
        "cv_splitter": cv_splitter,
        "optuna_objective": optuna_objective,
        "n_seeds": len(seeds),
        "n_outer_folds": n_outer_folds,
        "n_inner_folds": n_inner_folds,
        "n_trials": n_trials,
        "n_jobs": n_jobs,
        "models": list(models),
        "encodings": list(encodings),
        "data_source": data_source,
        "v3_version": "v3.0.0",
        "cell_summaries": cell_summaries,
    }
    log_text = "\n".join(log_lines) + "\n"
    _save_run_v3(output_dir, results_df, summary, predictions_df, hps_df, log_text)
    print(f"\nSaved v3 ablation to {output_dir}")
    return results_df


# =============================================================================
# run_species_transfer_comparison_v3 — high-level orchestrator for the v3 species-transfer
# =============================================================================

def run_species_transfer_comparison_v3(
    models: Sequence[str],
    encodings: Sequence[str] = ("combined",),
    data_sources: Sequence[str] = ("curated",),
    n_outer_folds: int = 5,
    n_inner_folds: int = 3,
    n_trials: int = 30,
    seeds: Optional[Sequence[int]] = None,
    n_jobs: int = 1,
    output_dir: Optional[Path] = None,
    verbose: int = 0,
    cv_splitter: str = "position_ssp",
    imbalance: str = "cost_sensitive",
    optuna_objective: str = "macro_f1",
    per_class_report: bool = True,
    save_models: bool = False,
    tag: str = "v3_default",
) -> pd.DataFrame:
    """Run the v3 species-transfer comparison over a ``(model, encoding)`` grid.

    For each (model, encoding, seed, fold), runs the three v3 conditions
    (human_only, mouse_only, mixed) and returns the per-fold results
    plus the per-class 3-tuple (ΔF_LoF, ΔF_NnE, ΔF_GoF) and the
    per-class paired Wilcoxon p-value (V5 vs V4).

    Parameters
    ----------
    models, encodings, data_sources, n_outer_folds, n_inner_folds,
    n_trials, seeds, n_jobs, cv_splitter, imbalance, optuna_objective :
        See :func:`run_ablation_v3`.
    output_dir : Path, optional
        Default:
        ``results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/{tag}/``.
    verbose : int
        Verbosity.
    per_class_report : bool, default True
        If True, also compute the per-class 3-tuple (ΔF_LoF, ΔF_NnE,
        ΔF_GoF) and the per-class paired Wilcoxon p-value.
    save_models : bool, default False
        If True, save the fitted per-fold models to ``output_dir/models/``.
        v3.0.0 supports this for the species-transfer run only.
    tag : str, default "v3_default"
        Tag for the output subfolder.

    Returns
    -------
    pd.DataFrame
        Per (model, encoding, seed, fold, condition) results.

    Version: v3.0.0
    """
    if seeds is None:
        seeds = [42, 43, 44]
    if imbalance not in V3_IMBALANCE_STRATEGIES:
        raise ValueError(
            f"Unknown v3 imbalance: {imbalance!r}. "
            f"Valid: {V3_IMBALANCE_STRATEGIES}"
        )

    # Resolve output directory.
    if output_dir is None:
        pdb_id = os.environ.get("PDB_ID", "6WTH_6BQN")
        output_dir = RESULTS_DIR / "zooimprovement_hpc_v3" / "species_transfer" / pdb_id / tag
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # v3.1.2: model save directory (only created if save_models=True).
    model_save_dir = output_dir / "models" if save_models else None

    # Load data.
    df = load_mutation_data(source=data_sources[0], use_flag_filter=True)
    log_lines: List[str] = [
        f"v3 species-transfer | tag={tag} | imbalance={imbalance} | cv_splitter={cv_splitter} | "
        f"optuna_objective={optuna_objective} | data={data_sources[0]} (n={len(df)})",
        f"models: {list(models)}",
        f"encodings: {list(encodings)}",
        f"seeds: {list(seeds)} | n_outer_folds={n_outer_folds} | n_inner_folds={n_inner_folds} | "
        f"n_trials={n_trials} | n_jobs={n_jobs} | per_class_report={per_class_report}",
        "",
    ]

    # Build the species array from the curated data.
    species = df["species"].astype(str).values
    n_human = int((species == "human").sum())
    n_mouse = int((species == "mouse").sum())
    log_lines.append(f"n_human={n_human} n_mouse={n_mouse}")
    log_lines.append("")

    all_results: List[pd.DataFrame] = []
    cell_summaries: List[Dict[str, Any]] = []

    for encoding in encodings:
        X, y_canonical, feature_names = _encode_features_v3(df, encoding=encoding)
        # Sanity check: drop any rows with y == -99 (unmapped).
        valid_mask = y_canonical != -99
        if not valid_mask.all():
            n_dropped = int((~valid_mask).sum())
            log_lines.append(f"WARNING: dropping {n_dropped} rows with unmapped y in encoding {encoding}")
            X = X[valid_mask]
            y_canonical = y_canonical[valid_mask]
            species = species[valid_mask]

        for model_name in models:
            cell_log = (
                f"\n=== v3 species-transfer | model={model_name} | encoding={encoding} | "
                f"imbalance={imbalance} ==="
            )
            print(cell_log)
            log_lines.append(cell_log)

            t0 = time.time()
            # v3.1.0: build the group key for the species-transfer CV based
            # on the cv_splitter flag.  None when cv_splitter='plain' (the
            # v3.0.0 default; matches the v2 v-actual).  When cv_splitter
            # is one of {position, position_ssp, pmid, full}, the group
            # key is computed from the full DataFrame and passed to
            # species_transfer_cv_v3 so the outer CV uses
            # StratifiedGroupKFold (preventing position-level leakage).
            groups = _select_groups_v3(df, cv_splitter)
            cell_results = species_transfer_cv_v3(
                X, y_canonical, species,
                model_name=model_name,
                encoding=encoding,
                dataset_name=data_sources[0],
                n_outer_folds=n_outer_folds,
                n_inner_folds=n_inner_folds,
                seeds=list(seeds),
                n_trials=n_trials,
                n_jobs=n_jobs,
                imbalance_strategy=imbalance,
                inner_metric=optuna_objective,
                groups=groups,
                save_models=save_models,
                model_save_dir=model_save_dir,
                verbose=(verbose >= 1),
            )
            cell_elapsed = time.time() - t0
            log_lines.append(f"  cell elapsed: {cell_elapsed:.1f} s")

            # Flatten the per-(seed, fold, condition) results into a DataFrame.
            rows = []
            for r in cell_results:
                rows.append({
                    "model": model_name,
                    "encoding": encoding,
                    "imbalance": imbalance,
                    "seed": r.seed,
                    "fold": r.fold_idx,
                    "condition": r.condition,
                    "n_train": r.n_train,
                    "n_test": r.n_test,
                    "macro_f1": r.macro_f1,
                    "accuracy": r.accuracy,
                    "balanced_accuracy": r.balanced_accuracy,
                    "per_class_f1": r.per_class_f1,
                    "per_class_precision": r.per_class_precision,
                    "per_class_recall": r.per_class_recall,
                    "confusion_matrix": r.confusion_matrix,
                    "best_params": r.best_params,
                    "train_seconds": r.train_seconds,
                    "predict_seconds": r.predict_seconds,
                    "hp_search_seconds": r.hp_search_seconds,
                })
            cell_df = pd.DataFrame(rows)
            all_results.append(cell_df)

            # Per-class ΔF1 (V5 - V4) and per-class paired Wilcoxon p-value.
            if per_class_report and "condition" in cell_df.columns:
                v4 = cell_df[cell_df["condition"] == "human_only"].sort_values(["seed", "fold"])
                v5 = cell_df[cell_df["condition"] == "mixed"].sort_values(["seed", "fold"])
                if len(v4) == len(v5) and len(v4) > 0:
                    v4_pc = np.array([list(p) for p in v4["per_class_f1"].values])
                    v5_pc = np.array([list(p) for p in v5["per_class_f1"].values])
                    delta_pc = v5_pc - v4_pc  # shape (n_pairs, 3)
                    delta_pc_mean = delta_pc.mean(axis=0).tolist()
                    delta_pc_std = delta_pc.std(axis=0, ddof=1).tolist() if len(delta_pc) > 1 else [0, 0, 0]
                    # Paired Wilcoxon on each class.
                    try:
                        from scipy.stats import wilcoxon
                        wilcoxon_ps = []
                        for k in range(3):
                            if np.allclose(delta_pc[:, k], 0):
                                wilcoxon_ps.append(float("nan"))
                            else:
                                _, p = wilcoxon(delta_pc[:, k], zero_method="wilcox", alternative="two-sided")
                                wilcoxon_ps.append(float(p))
                    except ImportError:
                        wilcoxon_ps = [float("nan")] * 3

                    cell_summary = {
                        "model": model_name,
                        "encoding": encoding,
                        "imbalance": imbalance,
                        "n_pairs": int(len(delta_pc)),
                        "delta_per_class_f1_mean": delta_pc_mean,
                        "delta_per_class_f1_std": delta_pc_std,
                        "wilcoxon_per_class_p": wilcoxon_ps,
                    }
                    cell_summaries.append(cell_summary)
                    cell_log = (
                        f"  → {model_name}/{encoding}/{imbalance} | "
                        f"ΔF_per_class={[f'{x:+.3f}' for x in delta_pc_mean]} | "
                        f"Wilcoxon p={[f'{p:.3f}' if not np.isnan(p) else 'NA' for p in wilcoxon_ps]}"
                    )
                    print(cell_log)
                    log_lines.append(cell_log)

    results_df = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()

    # Per-class F1, confusion matrix, and best_params are lists/dicts —
    # serialise them to JSON strings for the CSV output.
    if not results_df.empty:
        for col in ("per_class_f1", "per_class_precision", "per_class_recall", "confusion_matrix"):
            if col in results_df.columns:
                results_df[col] = results_df[col].apply(lambda v: json.dumps(v, default=str))
        if "best_params" in results_df.columns:
            results_df["best_params"] = results_df["best_params"].apply(
                lambda v: json.dumps(v, default=str)
            )

    hps_df = (
        results_df[["model", "encoding", "imbalance", "seed", "fold", "condition", "best_params"]]
        if not results_df.empty
        else pd.DataFrame()
    )
    predictions_df = pd.DataFrame()  # v3 species-transfer does not save per-row predictions in v3.0.0

    summary = {
        "tag": tag,
        "imbalance": imbalance,
        "cv_splitter": cv_splitter,
        "optuna_objective": optuna_objective,
        "n_seeds": len(seeds),
        "n_outer_folds": n_outer_folds,
        "n_inner_folds": n_inner_folds,
        "n_trials": n_trials,
        "n_jobs": n_jobs,
        "n_human": n_human,
        "n_mouse": n_mouse,
        "models": list(models),
        "encodings": list(encodings),
        "data_source": data_sources[0],
        "per_class_report": per_class_report,
        "v3_version": "v3.0.0",
        "cell_summaries": cell_summaries,
    }
    log_text = "\n".join(log_lines) + "\n"
    _save_run_v3(output_dir, results_df, summary, predictions_df, hps_df, log_text)
    print(f"\nSaved v3 species-transfer to {output_dir}")
    return results_df
