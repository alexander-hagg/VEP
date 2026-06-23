#!/usr/bin/env python3
"""
run_comparison_v3.py — v3 HPC species-transfer driver.

This is the v3 counterpart to
[scripts/experiments/run_comparison.py](../../../scripts/experiments/run_comparison.py:1).
It mirrors the v2 CLI surface (the same model/encoding/CV knobs and the
same per-class 3-tuple readout) but calls into the v3 subpackage
:mod:`vep.training.v3.runner` for the class-imbalance strategy dispatch.

The v3 path is **completely separate** from v1/v2: it does NOT import
from ``scripts.experiments.run_comparison`` (v2), ``vep.models.registry``
(v2), ``vep.training.cross_validation`` (v1/v2), or
``vep.training.runner`` (v1/v2).  The v3 subpackage
(:mod:`vep.training.v3`) is the only place where the v3 per-model
class-imbalance strategy is wired up.

The v3 default imbalance is ``cost_sensitive`` (the AI's report §2
recommendation); pass ``--imbalance none|ros|brfc|xgb_inverse`` to
try the other v3 strategies.

Usage:
    python scripts/experiments/run_comparison_v3.py --help
    python scripts/experiments/run_comparison_v3.py --quick
    python scripts/experiments/run_comparison_v3.py --n-jobs 8

Version: v3.0.0  (created 2026-06-16).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure project root is importable.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    """Parse the v3 CLI arguments."""
    p = argparse.ArgumentParser(
        description="v3 species-transfer driver — see plans/v3_class_imbalance.md"
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=[
            "logistic_regression", "svm_rbf", "svm_linear", "random_forest",
            "lightgbm", "knn", "mlp", "gaussian_nb", "xgboost", "catboost",
        ],
        help="v3 model names (must be in vep.training.v3.AVAILABLE_MODELS_V3)",
    )
    p.add_argument(
        "--encodings",
        nargs="+",
        default=["combined"],
        help="Encoding names.  v3 supports: ordinal, onehot, fullseq, combined.",
    )
    p.add_argument(
        "--data-sources",
        nargs="+",
        default=["curated"],
        help="Data sources (default: curated).",
    )
    p.add_argument("--outer-folds", type=int, default=5)
    p.add_argument("--inner-folds", type=int, default=3)
    p.add_argument("--n-trials", type=int, default=30)
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Outer-CV seeds (default: 42 43 44).",
    )
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--cv-splitter", default="position_ssp",
                   choices=["plain", "position", "position_ssp", "pmid", "full"])
    p.add_argument(
        "--imbalance",
        default="cost_sensitive",
        choices=["none", "cost_sensitive", "ros", "brfc", "xgb_inverse"],
        help="v3 imbalance strategy (default: cost_sensitive, the AI's recommendation).",
    )
    p.add_argument(
        "--optuna-objective",
        default="macro_f1",
        choices=["macro_f1", "mlogloss", "accuracy", "balanced_accuracy"],
    )
    p.add_argument("--per-class-report", action="store_true", default=True,
                   help="Always on for v3; emits per-class 3-tuple (ΔF_LoF, ΔF_NnE, ΔF_GoF).")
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
    """Run the v3 species-transfer comparison."""
    args = parse_args()
    if args.quick:
        args.seeds = [42]
        args.n_trials = 3
        args.outer_folds = 3
        args.inner_folds = 2

    # Import the v3 runner lazily so the CLI's --help works without
    # pulling in the v3 subpackage (which requires imblearn + optuna).
    from vep.training.v3.runner import run_species_transfer_comparison_v3

    t0 = time.time()
    run_species_transfer_comparison_v3(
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
    print(f"\nv3 species-transfer total wall-clock: {elapsed:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
