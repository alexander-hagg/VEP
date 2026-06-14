#!/usr/bin/env python3
# %%
"""
Feature-group ablation for ENaC VEP species transfer experiments.

Performs leave-one-group-out ablation: for each feature group defined in
``FEATURE_GROUPS`` (config.py), drop that group's columns from the feature
matrix and re-run species-transfer CV.  Only applicable to encodings that
produce named features (``engineered``, ``engineered_original``, ``combined``).

Results are stored under ``results/ablation/``.

Usage
-----
    python scripts/run_ablation.py --help
    python scripts/run_ablation.py \
        --models catboost xgboost random_forest \
        --encodings engineered_original combined \
        --n-jobs 32 --verbose 1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from vep.config import (
    FEATURE_GROUPS,
    RESULTS_DIR,
    DEFAULT_SEEDS,
)
from vep.data import load_mutation_data, load_wildtype_sequences
from vep.training.cross_validation import species_transfer_cv
from vep.training.runner import _encode_features, _exp_suffix
from scripts.zooimprovement import common as zoo_common


# ── Feature-group mapping ────────────────────────────────────────────
# Each encoder produces a different feature set with different naming
# conventions.  We define *explicit* per-encoder group assignments so
# that every feature is accounted for.
#
# Groups (for leave-one-group-out ablation):
#   physicochemical   – intrinsic amino-acid properties (wt, variant, Δ)
#   structural        – features derived from the 3-D structure (PDB 6BQN)
#   sequential_evolutionary – sequence context, conservation, metadata
#
# ─── ``engineered`` (Alex's encoder, 37 features) ────────────────────
#   physicochemical (24): 8 AAIndex properties × {wt, mt, diff}
#     hydrophobicity, polarity, volume, molecular_weight, charge,
#     isoelectric_point, aromaticity, secondary_structure_preference
#   structural (5): rsa, bfactor, dssp_helix, dssp_sheet, dssp_coil
#   sequential_evolutionary (8): blosum_score, blosum_normalized,
#     position_normalized, subunit_{alpha,beta,gamma}, species_{mouse,human}
#
# ─── ``engineered_original`` (Noah's encoder, 31 features) ───────────
#   physicochemical (24): 5 properties × {wt, variant, Δ}
#     hydrophobicity, net_charge, molecular_weight, polarity, bulkiness
#     + 3 propensities × {wt, variant, Δ}
#     (flexibility, alpha_helix_propensity, beta_sheet_propensity)
#   structural (5): rsa, cbeta_density, b_factor, ss_dssp, is_unmappable
#   sequential_evolutionary (2): blosum62_score, aligned_position
#
# ── ``combined`` (50 deduplicated features) ──────────────────────────
#   Prefixed concatenation: eng_{engineered} + noah_{engineered_original}
#   18 duplicate eng_ features removed (see CombinedFeatureEncoder)
#   Physicochemical: 33  |  Structural: 8  |  Sequential/evolutionary: 9

ABLATION_GROUP_NAMES = ["physicochemical", "structural", "sequential_evolutionary"]

# ── Explicit feature → group maps per encoder ────────────────────────

_ENG_AA_PROPS = [
    "hydrophobicity", "polarity", "volume", "molecular_weight",
    "charge", "isoelectric_point", "aromaticity",
    "secondary_structure_preference",
]

_ENGINEERED_GROUPS: dict[str, list[str]] = {
    "physicochemical": [
        f"{prefix}_{prop}"
        for prefix in ("wt", "mt", "diff")
        for prop in _ENG_AA_PROPS
    ],  # 24 features
    "structural": [
        "rsa", "bfactor", "dssp_helix", "dssp_sheet", "dssp_coil",
    ],  # 5 features
    "sequential_evolutionary": [
        "blosum_score", "blosum_normalized", "position_normalized",
        "subunit_alpha", "subunit_beta", "subunit_gamma",
        "species_mouse", "species_human",
    ],  # 8 features
}

_NOAH_PHYSCHEM_PROPS = [
    "hydrophobicity", "net_charge", "molecular_weight", "polarity", "bulkiness",
]
_NOAH_PROPENSITY_PROPS = [
    "flexibility", "alpha_helix_propensity", "beta_sheet_propensity",
]

_NOAH_GROUPS: dict[str, list[str]] = {
    "physicochemical": (
        [f"wildtype_aa_{p}" for p in _NOAH_PHYSCHEM_PROPS]
        + [f"variant_aa_{p}" for p in _NOAH_PHYSCHEM_PROPS]
        + [f"aa_{p}_change" for p in _NOAH_PHYSCHEM_PROPS]
        + [f"wildtype_aa_{p}" for p in _NOAH_PROPENSITY_PROPS]
        + [f"variant_aa_{p}" for p in _NOAH_PROPENSITY_PROPS]
        + [f"aa_{p}_change" for p in _NOAH_PROPENSITY_PROPS]
    ),  # 24 features (15 + 9 propensities reclassified here)
    "structural": [
        "rsa", "cbeta_density", "b_factor", "ss_dssp", "is_unmappable",
    ],  # 5 features
    "sequential_evolutionary": [
        "blosum62_score", "aligned_position",
    ],  # 2 features
}

# Combined: prefix and then drop the 18 duplicate eng_ features
from vep.features.noah_original import CombinedFeatureEncoder as _CombEnc
_DUPLICATE_ENG = set(_CombEnc._DUPLICATE_ENG_FEATURES)

_COMBINED_GROUPS: dict[str, list[str]] = {
    group: (
        [f"eng_{f}" for f in _ENGINEERED_GROUPS[group]
         if f"eng_{f}" not in _DUPLICATE_ENG]
        + [f"noah_{f}" for f in _NOAH_GROUPS[group]]
    )
    for group in ABLATION_GROUP_NAMES
}

ENCODER_GROUP_MAP: dict[str, dict[str, list[str]]] = {
    "engineered": _ENGINEERED_GROUPS,
    "engineered_original": _NOAH_GROUPS,
    "combined": _COMBINED_GROUPS,
}


def build_group_index(
    feature_names: list[str],
    encoding: str,
) -> tuple[dict[str, list[int]], list[str]]:
    """Return ``{group: [column_indices]}`` for every ablation group.

    Uses the explicit per-encoder group definitions rather than keyword
    heuristics, so every feature is accounted for.
    """
    if encoding not in ENCODER_GROUP_MAP:
        raise ValueError(
            f"No ablation group map for encoding '{encoding}'. "
            f"Supported: {list(ENCODER_GROUP_MAP)}"
        )
    group_features = ENCODER_GROUP_MAP[encoding]
    name_to_idx = {n: i for i, n in enumerate(feature_names)}

    group_idx: dict[str, list[int]] = {}
    assigned: set[int] = set()

    for group in ABLATION_GROUP_NAMES:
        idxs: list[int] = []
        for feat in group_features[group]:
            if feat in name_to_idx:
                idxs.append(name_to_idx[feat])
                assigned.add(name_to_idx[feat])
        group_idx[group] = idxs

    unassigned = [n for i, n in enumerate(feature_names) if i not in assigned]
    return group_idx, unassigned


# ── Main ablation loop ───────────────────────────────────────────────
def run_ablation(
    models: list[str],
    encodings: list[str],
    data_source: str = "cleaned_nodup",
    n_outer_folds: int = 5,
    n_inner_folds: int = 5,
    n_trials: int = 50,
    seeds: list[int] | None = None,
    n_jobs: int = -1,
    output_dir: Path | None = None,
    verbose: int = 1,
    cv_splitter: str = "stratified",
    imbalance: str = "none",
    optuna_objective: str = "mlogloss",
    output_subdir: str | None = None,
) -> pd.DataFrame:
    """Run leave-one-group-out ablation across model × encoding grid.

    The 4 ``cv_splitter`` / ``imbalance`` / ``optuna_objective`` /
    ``output_subdir`` parameters are the v2 zooimprovement knobs; the
    defaults are the v1 behaviour.  The HPC bash scripts pass explicit
    v2 values; leaving the defaults preserves the v1 path.  See
    [scripts/hpc/HPC_CHANGES.md](../../scripts/hpc/HPC_CHANGES.md) §2.
    """
    # `output_subdir` is intentionally not used for I/O inside
    # `run_ablation` itself: the caller passes a fully-resolved
    # ``output_dir``.  We accept it for API symmetry with
    # ``run_comparison`` so the same flag works in both bash scripts.
    del output_subdir
    """Run leave-one-group-out ablation across model × encoding grid.

    For each ``(model, encoding)`` and for each ablation group, the
    corresponding columns are **removed** from ``X`` and species-transfer
    CV is re-run.  A *full* (no-drop) baseline is also included so that
    the Δ can be computed directly.

    Returns a summary ``DataFrame`` with both full and ablated results.
    """
    if seeds is None:
        seeds = DEFAULT_SEEDS
    if output_dir is None:
        output_dir = RESULTS_DIR / "ablation"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── load data + encode once per encoding ──────────────────────
    df = load_mutation_data(source=data_source)
    wt_sequences = load_wildtype_sequences()
    species = df["species"].values

    # v2 plumbing: build the groups array from --cv-splitter.
    # v1 default ``cv_splitter="stratified"`` -> groups=None (v1 path).
    if cv_splitter == "stratified":
        groups = None
    elif cv_splitter == "stratified_group_position":
        groups = zoo_common.make_position_group_key(df)
    elif cv_splitter == "stratified_group_full":
        groups = zoo_common.make_full_group_key(df)
    else:
        raise ValueError(
            f"Unknown --cv-splitter: {cv_splitter!r}. "
            "Supported: stratified, stratified_group_position, stratified_group_full."
        )

    all_results: list[dict] = []
    # Conditions: full + drop each group + keep only one group
    total_configs = len(models) * len(encodings) * (1 + 2 * len(ABLATION_GROUP_NAMES))
    step = 0
    t0 = time.time()

    # v2 plumbing: build the fit_kwargs_fn from --imbalance.  v1 default
    # ``imbalance="none"`` -> ``fit_kwargs_fn is None`` (no class
    # weighting), preserving the v1 path exactly.
    fit_kwargs_fn = zoo_common.make_sample_weight_fn(imbalance)
    if fit_kwargs_fn is None and imbalance not in ("none",):
        raise ValueError(
            f"Unknown --imbalance strategy: {imbalance!r}. "
            "Supported: none, inverse, sqrt, smotenc, smote_tomek."
        )

    for encoding in encodings:
        if verbose:
            print(f"\n{'='*70}")
            print(f"Encoding features: {encoding}")
            print(f"{'='*70}")

        X, y, n_features, feature_names = _encode_features(
            df, encoding, wt_sequences, verbose=verbose
        )
        if feature_names is None:
            print(f"  SKIP {encoding}: no named features (sequence-based encoding)")
            step += len(models) * (1 + 2 * len(ABLATION_GROUP_NAMES))
            continue

        group_idx, unassigned = build_group_index(feature_names, encoding)

        if verbose:
            print(f"  Total features: {len(feature_names)}")
            for g, idxs in group_idx.items():
                print(f"    {g}: {len(idxs)} features")
            if unassigned:
                print(f"    unassigned: {len(unassigned)}: {unassigned[:5]}...")

        # ── conditions: "full" + one per dropped group ────────────
        conditions: list[tuple[str, np.ndarray, list[str]]] = []

        # Full (baseline)
        conditions.append(("full", X, list(feature_names)))

        # Ablated: drop one group at a time
        for group, idxs in group_idx.items():
            if len(idxs) == 0:
                continue
            keep_mask = np.ones(X.shape[1], dtype=bool)
            keep_mask[idxs] = False
            X_ablated = X[:, keep_mask]
            names_ablated = [n for i, n in enumerate(feature_names) if keep_mask[i]]
            conditions.append((f"drop_{group}", X_ablated, names_ablated))

        # Ablated: keep only one group (drop the other two)
        for keep_group in ABLATION_GROUP_NAMES:
            keep_mask = np.ones(X.shape[1], dtype=bool)
            for group, idxs in group_idx.items():
                if group != keep_group:
                    keep_mask[idxs] = False
            X_ablated = X[:, keep_mask]
            names_ablated = [n for i, n in enumerate(feature_names) if keep_mask[i]]
            conditions.append((f"only_{keep_group}", X_ablated, names_ablated))

        for model_name in models:
            for cond_name, X_cond, names_cond in conditions:
                step += 1
                tag = f"{model_name}/{encoding}/{cond_name}"
                if verbose:
                    elapsed = time.time() - t0
                    print(f"\n[{step}/{total_configs}] {tag}  "
                          f"({X_cond.shape[1]} features)  "
                          f"elapsed={elapsed:.0f}s")

                out_file = (
                    output_dir
                    / f"ablation_{data_source}_{encoding}_{model_name}_{cond_name}{_exp_suffix()}.json"
                )
                if out_file.exists():
                    if verbose:
                        print(f"  SKIP (exists): {out_file.name}")
                    with open(out_file) as f:
                        cached = json.load(f)
                    all_results.append(cached)
                    continue

                try:
                    result, _ = species_transfer_cv(
                        X_cond,
                        y,
                        species,
                        model_name=model_name,
                        encoding=encoding,
                        dataset_name=data_source,
                        n_outer_folds=n_outer_folds,
                        n_inner_folds=n_inner_folds,
                        seeds=seeds,
                        n_trials=n_trials,
                        n_jobs=n_jobs,
                        verbose=max(0, verbose - 1),
                        feature_names=names_cond,
                        compute_feature_importance=False,
                        save_models=False,
                        output_dir=output_dir,
                        # v2 zooimprovement plumbing (HPC_CHANGES.md §2.1-2.3)
                        groups=groups,
                        fit_kwargs_fn=fit_kwargs_fn,
                        inner_metric=optuna_objective,
                    )
                    res_dict = result.to_dict()
                except Exception as exc:
                    print(f"  ERROR: {exc}")
                    res_dict = {
                        "model_name": model_name,
                        "encoding": encoding,
                        "error": str(exc),
                    }

                # ── annotate & save ──────────────────────────────
                res_dict["ablation_condition"] = cond_name
                res_dict["n_features_used"] = X_cond.shape[1]
                with open(out_file, "w") as f:
                    json.dump(res_dict, f, indent=2, default=str)
                if verbose:
                    hf1 = res_dict.get("human_only_mean_f1", float("nan"))
                    mf1 = res_dict.get("mixed_mean_f1", float("nan"))
                    print(f"  human_only={hf1:.4f}  mixed={mf1:.4f}")
                all_results.append(res_dict)

    # ── summary table ─────────────────────────────────────────────
    summary = pd.DataFrame([
        {
            "model": r.get("model_name", "?"),
            "encoding": r.get("encoding", "?"),
            "condition": r.get("ablation_condition", "?"),
            "n_features": r.get("n_features_used", np.nan),
            "human_only_f1": r.get("human_only_mean_f1", np.nan),
            "human_only_std": r.get("human_only_std_f1", np.nan),
            "mixed_f1": r.get("mixed_mean_f1", np.nan),
            "mixed_std": r.get("mixed_std_f1", np.nan),
            "mouse_only_f1": r.get("mouse_only_mean_f1", np.nan),
        }
        for r in all_results
        if "error" not in r
    ])

    csv_path = output_dir / f"ablation_summary_{data_source}{_exp_suffix()}.csv"
    summary.to_csv(csv_path, index=False)
    if verbose:
        print(f"\nSummary saved → {csv_path}")
        print(summary.to_string(index=False))

    return summary


# ── CLI ───────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Feature-group ablation for ENaC VEP species transfer"
    )
    p.add_argument(
        "--models", nargs="+",
        default=["catboost", "xgboost", "random_forest", "lightgbm",
                 "svm_rbf", "logistic_regression"],
        help="Models to evaluate",
    )
    p.add_argument(
        "--encodings", nargs="+",
        default=["engineered_original", "engineered", "combined"],
        help="Encodings (must produce named features)",
    )
    p.add_argument(
        "--data-source", default="cleaned_nodup",
        choices=["original", "cleaned", "cleaned_nodup", "cleaned_noconflict", "noah", "curated"],
    )
    p.add_argument("--outer-folds", type=int, default=5)
    p.add_argument("--inner-folds", type=int, default=5)
    p.add_argument("--n-trials", type=int, default=50)
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--verbose", type=int, default=1)
    p.add_argument(
        "--quick", action="store_true",
        help="Quick mode: 1 seed, 10 trials, 3 folds",
    )
    p.add_argument(
        "--output-dir", default=None,
        help="Directory to write results (default: results/ablation)",
    )
    # v2 zooimprovement knobs (HPC_CHANGES.md §2.1-2.4).  The defaults
    # are the v1 values so leaving the flag out preserves every v1
    # behaviour (partial rollback is a one-line revert).
    p.add_argument(
        "--cv-splitter", default="stratified",
        choices=["stratified", "stratified_group_position", "stratified_group_full"],
        help="Outer CV splitter (v2 default: stratified_group_position)",
    )
    p.add_argument(
        "--imbalance", default="none",
        choices=["none", "inverse", "sqrt", "smotenc", "smote_tomek"],
        help="Sample-weight strategy (v2 default: inverse)",
    )
    p.add_argument(
        "--optuna-objective", default="mlogloss",
        choices=["mlogloss", "macro_f1", "accuracy", "balanced_accuracy"],
        help="Inner Optuna objective (v2 default: macro_f1)",
    )
    p.add_argument(
        "--seeds", nargs="+", type=int, default=None,
        help=(
            "Random seeds for CV splits (default: 5 from DEFAULT_SEEDS).  "
            "v2 default: 42 43 44 45 46 123 456 789 1011 2024."
        ),
    )
    p.add_argument(
        "--output-subdir", default=None,
        help=(
            "Subfolder under results/ (e.g. 'zooimprovement_hpc_v2').  "
            "If set and --output-dir is not, writes to "
            "results/<output-subdir>/ablation/."
        ),
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # CLI --seeds wins over the env var and over the module default
    # (per the v1 contract; verified here).
    seeds = args.seeds if args.seeds is not None else DEFAULT_SEEDS
    outer = args.outer_folds
    inner = args.inner_folds
    trials = args.n_trials

    if args.quick:
        seeds = [42]
        outer = 3
        inner = 3
        trials = 10

    # Resolve output_dir: --output-dir wins, else --output-subdir,
    # else the v1 default (results/ablation).
    if args.output_dir is not None:
        out_dir = Path(args.output_dir)
    elif args.output_subdir is not None:
        out_dir = RESULTS_DIR / args.output_subdir / "ablation"
    else:
        out_dir = None  # let run_ablation apply its own default

    summary = run_ablation(
        models=args.models,
        encodings=args.encodings,
        data_source=args.data_source,
        n_outer_folds=outer,
        n_inner_folds=inner,
        n_trials=trials,
        seeds=seeds,
        n_jobs=args.n_jobs,
        verbose=args.verbose,
        output_dir=out_dir,
        cv_splitter=args.cv_splitter,
        imbalance=args.imbalance,
        optuna_objective=args.optuna_objective,
        output_subdir=args.output_subdir,
    )
    print(f"\nDone. {len(summary)} ablation results collected.")
