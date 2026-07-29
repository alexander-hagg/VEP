#!/usr/bin/env python3
"""
run_species_transfer_no_physchem.py — Species-transfer CV with physicochemical
features removed from the combined encoding.

Runs the three species-transfer conditions (human_only, mouse_only, mixed)
for KNN and Random Forest models using the ``combined`` encoding with the
``physicochemical`` feature group dropped.  This isolates the contribution
of structural + sequential/evolutionary features.

Usage:
    python scripts/experiments/run_species_transfer_no_physchem.py --help
    python scripts/experiments/run_species_transfer_no_physchem.py \\
        --models knn random_forest \\
        --seeds 42 43 44 45 46 123 456 789 1011 2024 \\
        --tag v3_hpc_no_physchem

Output:
    results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/{tag}_{model}_seeds{start}_{end}/
        results.csv
        hps.csv
        summary.json
        log.txt
        models/  (if --save-models)

Version: v1.0.0
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

# Ensure project root is importable.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# v3 subpackage imports
from vep.training.v3.runner import (
    _encode_features_v3,
    _save_run_v3,
    _select_groups_v3,
    RESULTS_DIR,
)
from vep.training.v3.cross_validation import species_transfer_cv_v3
from vep.training.v3.model_registry import (
    AVAILABLE_MODELS_V3,
    V3_IMBALANCE_STRATEGIES,
)
from vep.data.loader import load_mutation_data


# =============================================================================
# Feature-group helpers (mirrors vep.training.v3.runner._build_v3_feature_groups)
# =============================================================================

V3_ABLATION_GROUP_NAMES = ["physicochemical", "structural", "sequential_evolutionary"]

_PHYSIO_PATTERNS = [
    "hydrophob", "polarity", "volume", "molecular_weight",
    "charge", "isoelectric", "aromaticity", "secondary_structure",
    "bulkiness", "flexibility", "net_charge",
    "helix_propensity", "sheet_propensity",
]

_STRUCT_PATTERNS = [
    "rsa", "bfactor", "b_factor", "dssp", "cbeta",
    "ss_dssp", "is_unmappable",
]

_SEQ_PATTERNS = [
    "blosum", "aligned_position", "position_normalized",
    "subunit_", "species_",
]


def build_v3_feature_groups(feature_names: list[str]) -> dict[str, list[int]]:
    """Map ablation group names to column indices for the ``combined`` encoding.

    Uses keyword patterns to assign each feature name to one of three groups:
    ``physicochemical``, ``structural``, or ``sequential_evolutionary``.
    Identical logic to ``vep.training.v3.runner._build_v3_feature_groups``.
    """
    groups: dict[str, list[int]] = {}

    groups["physicochemical"] = [
        i for i, n in enumerate(feature_names)
        if any(p in n.lower() for p in _PHYSIO_PATTERNS)
    ]
    groups["structural"] = [
        i for i, n in enumerate(feature_names)
        if any(p in n.lower() for p in _STRUCT_PATTERNS)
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
        import warnings
        warnings.warn(
            f"{len(unassigned)} features could not be assigned to any ablation group: "
            f"{unassigned[:10]}{'...' if len(unassigned) > 10 else ''}"
        )

    return groups


def drop_feature_group(
    X: np.ndarray,
    feature_names: list[str],
    group_to_drop: str,
) -> tuple[np.ndarray, list[str]]:
    """Drop all columns belonging to ``group_to_drop`` from the feature matrix.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features).
    feature_names : list of str
        Feature names corresponding to columns of X.
    group_to_drop : str
        One of ``"physicochemical"``, ``"structural"``, ``"sequential_evolutionary"``.

    Returns
    -------
    X_dropped : np.ndarray
        Feature matrix with the group columns removed.
    names_dropped : list of str
        Feature names with the group columns removed.
    """
    groups = build_v3_feature_groups(feature_names)
    if group_to_drop not in groups:
        raise ValueError(
            f"Unknown group: {group_to_drop!r}. "
            f"Valid: {list(groups.keys())}"
        )
    drop_idxs = set(groups[group_to_drop])
    keep_mask = np.array([i not in drop_idxs for i in range(X.shape[1])])
    X_dropped = X[:, keep_mask]
    names_dropped = [n for i, n in enumerate(feature_names) if keep_mask[i]]
    return X_dropped, names_dropped


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Species-transfer CV without physicochemical features"
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=["knn", "random_forest"],
        choices=list(AVAILABLE_MODELS_V3.keys()),
        help="v3 model names (default: knn random_forest)",
    )
    p.add_argument(
        "--data-source",
        default="curated",
        choices=["original", "cleaned", "cleaned_nodup", "cleaned_noconflict", "noah", "curated"],
        help="Data source (default: curated)",
    )
    p.add_argument("--outer-folds", type=int, default=5)
    p.add_argument("--inner-folds", type=int, default=3)
    p.add_argument("--n-trials", type=int, default=250)
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[],
        help="Outer-CV seeds (default: random 10 seeds).",
    )
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument(
        "--cv-splitter",
        default="position_ssp",
        choices=["plain", "position", "position_ssp", "pmid", "full"],
    )
    p.add_argument(
        "--imbalance",
        default="cost_sensitive",
        choices=list(V3_IMBALANCE_STRATEGIES),
        help="v3 imbalance strategy (default: cost_sensitive)",
    )
    p.add_argument(
        "--optuna-objective",
        default="macro_f1",
        choices=["macro_f1", "mlogloss", "accuracy", "balanced_accuracy"],
    )
    p.add_argument("--per-class-report", action="store_true", default=True)
    p.add_argument("--no-per-class-report", dest="per_class_report", action="store_false")
    p.add_argument("--save-models", action="store_true", default=False)
    p.add_argument(
        "--tag",
        default="v3_hpc_no_physchem",
        help="Tag for the output subfolder (default: v3_hpc_no_physchem)",
    )
    p.add_argument(
        "--pdb-id",
        default=None,
        help="PDB identifier (e.g. 6BQN, 6WTH, 6WTH_6BQN). "
             "If not set, falls back to PDB_ID env var, then '6WTH_6BQN'.",
    )
    p.add_argument("--verbose", type=int, default=0, help="0=quiet, 1=per-fold, 2=per-trial.")
    return p.parse_args()


# =============================================================================
# Main
# =============================================================================

def main() -> int:
    args = parse_args()

    # Resolve PDB_ID.
    pdb_id = args.pdb_id or os.environ.get("PDB_ID", "6WTH_6BQN")

    # Generate seeds if not provided.
    if not args.seeds:
        random.seed()
        args.seeds = [random.randint(1, 100000) for _ in range(10)]

    # Save seed report.
    seed_report_dir = os.path.join("results", "zooimprovement_hpc_v3", "seed_reports")
    os.makedirs(seed_report_dir, exist_ok=True)
    seed_report_file = os.path.join(
        seed_report_dir,
        f"seeds_{args.tag}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )
    with open(seed_report_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "pdb", "seed", "timestamp"])
        for seed in args.seeds:
            writer.writerow([
                args.tag,
                pdb_id,
                seed,
                datetime.datetime.now().isoformat(),
            ])
    print(f"Seed report saved to: {seed_report_file}")

    # Resolve output directory.
    if args.output_dir is None:
        output_dir = RESULTS_DIR / "zooimprovement_hpc_v3" / "species_transfer" / pdb_id / args.tag
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_save_dir = output_dir / "models" if args.save_models else None

    # Load data.
    df = load_mutation_data(source=args.data_source, use_flag_filter=True)
    log_lines: List[str] = [
        f"v3 no-physichem species-transfer | tag={args.tag} | pdb={pdb_id} | "
        f"imbalance={args.imbalance} | cv_splitter={args.cv_splitter} | "
        f"optuna_objective={args.optuna_objective} | data={args.data_source} (n={len(df)})",
        f"models: {list(args.models)}",
        f"encoding: combined (physicochemical features DROPPED)",
        f"seeds: {list(args.seeds)} | n_outer_folds={args.outer_folds} | "
        f"n_inner_folds={args.inner_folds} | n_trials={args.n_trials} | n_jobs={args.n_jobs}",
        "",
    ]

    # Encode with combined encoding.
    print("Encoding features with 'combined' encoder...")
    X_full, y_canonical, feature_names_full = _encode_features_v3(df, encoding="combined")

    # Drop physicochemical features.
    print(f"Full feature matrix: {X_full.shape[1]} features")
    X, feature_names = drop_feature_group(X_full, feature_names_full, "physicochemical")
    n_dropped = X_full.shape[1] - X.shape[1]
    print(f"Dropped {n_dropped} physicochemical features. "
          f"Remaining: {X.shape[1]} features ({', '.join(feature_names[:5])}...)")
    log_lines.append(
        f"Feature info: full={X_full.shape[1]} features, "
        f"dropped_physicochemical={n_dropped}, remaining={X.shape[1]}"
    )
    log_lines.append(f"Remaining feature names: {feature_names}")
    log_lines.append("")

    # Build species array.
    species = df["species"].astype(str).values
    # Drop rows with unmapped labels (same as v3 runner).
    valid_mask = y_canonical != -99
    if not valid_mask.all():
        n_dropped_rows = int((~valid_mask).sum())
        log_lines.append(f"WARNING: dropping {n_dropped_rows} rows with unmapped y")
        X = X[valid_mask]
        y_canonical = y_canonical[valid_mask]
        species = species[valid_mask]

    n_human = int((species == "human").sum())
    n_mouse = int((species == "mouse").sum())
    log_lines.append(f"n_human={n_human} n_mouse={n_mouse}")
    log_lines.append("")

    # Build group key for CV.
    groups = _select_groups_v3(df, args.cv_splitter)
    # If groups were computed from the full df, subset to valid_mask.
    if groups is not None:
        groups = groups[valid_mask]

    all_results: List[pd.DataFrame] = []
    cell_summaries: List[Dict[str, Any]] = []

    for model_name in args.models:
        cell_log = (
            f"\n=== v3 no-physichem species-transfer | model={model_name} | "
            f"encoding=combined | imbalance={args.imbalance} ==="
        )
        print(cell_log)
        log_lines.append(cell_log)

        t0 = time.time()
        cell_results = species_transfer_cv_v3(
            X, y_canonical, species,
            model_name=model_name,
            encoding="combined",
            dataset_name=args.data_source,
            n_outer_folds=args.outer_folds,
            n_inner_folds=args.inner_folds,
            seeds=list(args.seeds),
            n_trials=args.n_trials,
            n_jobs=args.n_jobs,
            imbalance_strategy=args.imbalance,
            inner_metric=args.optuna_objective,
            groups=groups,
            save_models=args.save_models,
            model_save_dir=model_save_dir,
            verbose=(args.verbose >= 1),
        )
        cell_elapsed = time.time() - t0
        log_lines.append(f"  cell elapsed: {cell_elapsed:.1f} s")

        # Flatten results into a DataFrame.
        rows = []
        for r in cell_results:
            rows.append({
                "model": model_name,
                "encoding": "combined_no_physchem",
                "imbalance": args.imbalance,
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

        # Per-class ΔF1 (mixed - human_only) and Wilcoxon p-value.
        if args.per_class_report and "condition" in cell_df.columns:
            v4 = cell_df[cell_df["condition"] == "human_only"].sort_values(["seed", "fold"])
            v5 = cell_df[cell_df["condition"] == "mixed"].sort_values(["seed", "fold"])
            if len(v4) == len(v5) and len(v4) > 0:
                v4_pc = np.array([list(p) for p in v4["per_class_f1"].values])
                v5_pc = np.array([list(p) for p in v5["per_class_f1"].values])
                delta_pc = v5_pc - v4_pc
                delta_pc_mean = delta_pc.mean(axis=0).tolist()
                delta_pc_std = delta_pc.std(axis=0, ddof=1).tolist() if len(delta_pc) > 1 else [0, 0, 0]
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
                    "encoding": "combined_no_physchem",
                    "imbalance": args.imbalance,
                    "n_pairs": int(len(delta_pc)),
                    "delta_per_class_f1_mean": delta_pc_mean,
                    "delta_per_class_f1_std": delta_pc_std,
                    "wilcoxon_per_class_p": wilcoxon_ps,
                }
                cell_summaries.append(cell_summary)
                cell_log = (
                    f"  → {model_name}/combined_no_physchem/{args.imbalance} | "
                    f"ΔF_per_class={[f'{x:+.3f}' for x in delta_pc_mean]} | "
                    f"Wilcoxon p={[f'{p:.3f}' if not np.isnan(p) else 'NA' for p in wilcoxon_ps]}"
                )
                print(cell_log)
                log_lines.append(cell_log)

    # Assemble final outputs.
    results_df = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()

    # Serialise list/dict columns to JSON strings for CSV.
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
    predictions_df = pd.DataFrame()

    summary = {
        "tag": args.tag,
        "pdb_id": pdb_id,
        "imbalance": args.imbalance,
        "cv_splitter": args.cv_splitter,
        "optuna_objective": args.optuna_objective,
        "n_seeds": len(args.seeds),
        "n_outer_folds": args.outer_folds,
        "n_inner_folds": args.inner_folds,
        "n_trials": args.n_trials,
        "n_jobs": args.n_jobs,
        "n_human": n_human,
        "n_mouse": n_mouse,
        "models": list(args.models),
        "encoding": "combined_no_physchem",
        "data_source": args.data_source,
        "n_features_full": int(X_full.shape[1]),
        "n_features_after_drop": int(X.shape[1]),
        "n_physicochemical_dropped": int(n_dropped),
        "per_class_report": args.per_class_report,
        "v3_version": "v1.0.0",
        "cell_summaries": cell_summaries,
    }
    log_text = "\n".join(log_lines) + "\n"
    _save_run_v3(output_dir, results_df, summary, predictions_df, hps_df, log_text)
    print(f"\nSaved v3 no-physichem species-transfer to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())