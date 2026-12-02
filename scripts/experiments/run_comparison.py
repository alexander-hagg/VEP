#!/usr/bin/env python3
"""
run_comparison.py — species-transfer driver.

Trains on human and tests on mouse (and the reverse) across the (model,
encoding) grid, with a chosen class-imbalance strategy, and writes one
directory per cell under
``results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/{tag}/``.

All model construction and imbalance dispatch lives in :mod:`vep.training`;
this file is the CLI around it.

The default strategy is ``cost_sensitive``; pass
``--imbalance none|ros|brfc|xgb_inverse`` to compare the others.

Usage:
    python scripts/experiments/run_comparison.py --help
    python scripts/experiments/run_comparison.py --quick
    python scripts/experiments/run_comparison.py --n-jobs 8
"""
from __future__ import annotations

import argparse
import csv
import datetime
import os
import random
import sys
import time
from pathlib import Path

# Ensure project root is importable.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    """Parse the CLI arguments."""
    p = argparse.ArgumentParser(
        description="species-transfer driver"
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=[
            "logistic_regression", "svm_rbf", "svm_linear", "random_forest",
            "lightgbm", "knn", "mlp", "gaussian_nb", "xgboost", "catboost",
        ],
        help=" model names (must be in vep.training.AVAILABLE_MODELS)",
    )
    p.add_argument(
        "--encodings",
        nargs="+",
        default=["combined"],
        help="Encoding names. supports: ordinal, onehot, fullseq, combined.",
    )
    p.add_argument(
        "--data-sources",
        nargs="+",
        default=["curated"],
        help="Data sources (default: curated).",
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
    p.add_argument("--cv-splitter", default="position_ssp",
                   choices=["plain", "position", "position_ssp", "pmid", "full"])
    p.add_argument(
        "--imbalance",
        default="cost_sensitive",
        choices=["none", "cost_sensitive", "ros", "brfc", "xgb_inverse"],
        help=" imbalance strategy (default: cost_sensitive, the AI's recommendation).",
    )
    p.add_argument(
        "--optuna-objective",
        default="macro_f1",
        choices=["macro_f1", "mlogloss", "accuracy", "balanced_accuracy"],
    )
    p.add_argument("--per-class-report", action="store_true", default=True,
                   help="Always on for ; emits per-class 3-tuple (ΔF_LoF, ΔF_NnE, ΔF_GoF).")
    p.add_argument("--no-per-class-report", dest="per_class_report", action="store_false")
    p.add_argument("--save-models", action="store_true", default=False,
                   help="Save per-fold models to output_dir/models/.")
    p.add_argument("--tag", default="v3_default",
                   help="Tag for the output subfolder (default: v3_default).")
    p.add_argument("--quick", action="store_true",
                   help="Quick mode: 1 seed × 3 trials × 3-fold outer × 2-fold inner.")
    p.add_argument("--verbose", type=int, default=0, help="0=quiet, 1=per-fold, 2=per-trial.")
    return p.parse_args()


def main() -> int:
    """Run the species-transfer comparison."""
    args = parse_args()

    # If no seeds provided, generate random seeds.
    if not args.seeds:
        random.seed()  # seed from OS entropy
        args.seeds = [random.randint(1, 100000) for _ in range(10)]

    if args.quick:
        args.seeds = [42]
        args.n_trials = 3
        args.outer_folds = 3
        args.inner_folds = 2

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
                args.tag.split("_")[-1] if "_" in args.tag else args.tag,
                args.pdb_id if hasattr(args, "pdb_id") and args.pdb_id else "",
                seed,
                datetime.datetime.now().isoformat(),
            ])
    print(f"Seed report saved to: {seed_report_file}")

    # Import the runner lazily so the CLI's --help works without
    # pulling in the subpackage (which requires imblearn + optuna).
    from vep.training.runner import run_species_transfer_comparison

    t0 = time.time()
    run_species_transfer_comparison(
        models=args.models,
        encodings=args.encodings,
        data_sources=args.data_sources,
        n_outer_folds=args.outer_folds,
        n_inner_folds=args.inner_folds,
        n_trials=args.n_trials,
        seeds=args.seeds,
        n_jobs=args.n_jobs,
        output_dir=args.output_dir,
        verbose=args.verbose,
        cv_splitter=args.cv_splitter,
        imbalance=args.imbalance,
        optuna_objective=args.optuna_objective,
        per_class_report=args.per_class_report,
        save_models=args.save_models,
        tag=args.tag,
    )
    elapsed = time.time() - t0
    print(f"\nspecies-transfer total wall-clock: {elapsed:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
