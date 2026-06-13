#!/usr/bin/env python3
"""
exp01_group_cv.py — E1: Position-level group key (Recommendation 1)

Tests whether StratifiedGroupKFold with a position-level group key changes
test macro-F1 vs plain StratifiedKFold.

Run:
    python scripts/zooimprovement/exp01_group_cv.py
    python scripts/zooimprovement/exp01_group_cv.py --quick
"""
from __future__ import annotations

import sys
from pathlib import Path

_SUITE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SUITE_DIR.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
if str(_SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(_SUITE_DIR))

import argparse
import json
import os
import time
import numpy as np
import pandas as pd

import common as C


SCRIPT_NAME = "exp01_group_cv"
VARIANTS = [
    ("V0", "plain",         "StratifiedKFold (current default)"),
    ("V1", "position",      "StratifiedGroupKFold, groups=make_position_group_key"),
    ("V2", "position_ssp",  "StratifiedGroupKFold, groups=(species, subunit, position) hashed"),
    ("V3", "pmid",          "StratifiedGroupKFold, groups=PMID"),
    ("V4", "full",          "StratifiedGroupKFold, groups=(species, subunit, position, PMID) hashed"),
]


def make_group_fn(strategy: str):
    """Return a callable df -> groups array for a given group_strategy."""
    if strategy == "plain":
        return None
    if strategy == "position":
        return C.make_position_only_key
    if strategy == "position_ssp":
        return C.make_position_group_key
    if strategy == "pmid":
        return C.make_pmid_group_key
    if strategy == "full":
        return C.make_full_group_key
    raise ValueError(f"Unknown group strategy: {strategy!r}")


def run_one_variant(df: pd.DataFrame, X: np.ndarray, y: np.ndarray,
                    label: str, strategy: str, n_outer: int, n_inner: int,
                    n_trials: int, seeds: list[int], inner_metric: str,
                    n_jobs: int = 1) -> pd.DataFrame:
    """Run one variant across all seeds; return concatenated per-seed, per-fold DataFrame."""
    rows: list[pd.DataFrame] = []
    for seed in seeds:
        C.set_seed(seed)
        outer_cv = C.make_outer_cv(strategy, n_outer, seed)
        group_fn = make_group_fn(strategy)
        groups = group_fn(df) if group_fn is not None else None
        per_seed = C.nested_cv_xgb(
            X, y, groups,
            outer_cv=outer_cv, inner_cv=n_inner,
            n_trials=n_trials, seed=seed, n_jobs=n_jobs,
            inner_metric=inner_metric,
        )
        per_seed.insert(0, "seed", seed)
        per_seed.insert(0, "variant", label)
        rows.append(per_seed)
    return pd.concat(rows, ignore_index=True)


def summarise(results: pd.DataFrame) -> dict:
    """Mean and std of test macro-F1 across all (seed, fold) cells."""
    return {
        "mean_macro_f1": float(results["test_macro_f1"].mean()),
        "std_macro_f1":  float(results["test_macro_f1"].std(ddof=1)),
        "mean_accuracy": float(results["test_acc"].mean()),
        "mean_balanced_acc": float(results["test_balanced_acc"].mean()),
        "n_runs": int(len(results)),
    }


def main():
    args = C.parse_common_args("E1 — Position-level group key")
    args = C.resolve_quick(args)
    seeds = C.parse_seeds(args.seeds)
    # CLI flag wins; fall back to ZOO_N_JOBS env var; default 1 (sequential).
    n_jobs = args.n_jobs or int(os.environ.get("ZOO_N_JOBS", "1"))

    out_dir = C.default_out_dir(SCRIPT_NAME, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    df = C.load_curated(cfg=C.CuratedFilterConfig(version=args.filter_version))
    X, y, feature_names = C.encode_combined(df)
    log_lines: list[str] = [
        f"E1: Position-level group key (Recommendation 1)",
        f"filter version: {args.filter_version}",
        f"data shape: X={X.shape} y={y.shape}",
        f"seeds: {seeds}",
        f"outer folds: {args.outer_folds}  inner folds: {args.inner_folds}  trials: {args.n_trials}",
        f"n_jobs (Optuna trials in parallel): {n_jobs}",
        "",
    ]

    all_results: list[pd.DataFrame] = []
    summaries: dict[str, dict] = {}

    for label, strategy, descr in VARIANTS:
        print(f"\n=== {label} | {strategy} | {descr} ===")
        log_lines.append(f"=== {label} | {strategy} | {descr} ===")
        per_variant = run_one_variant(
            df, X, y, label, strategy,
            args.outer_folds, args.inner_folds, args.n_trials, seeds, "mlogloss",
            n_jobs=n_jobs,
        )
        all_results.append(per_variant)
        s = summarise(per_variant)
        summaries[label] = {"strategy": strategy, "description": descr, **s}
        one_line = f"EXP01 | {label} | mean_macro_f1={s['mean_macro_f1']:.4f} ± {s['std_macro_f1']:.4f}"
        print(one_line)
        log_lines.append(one_line)

    results_df = pd.concat(all_results, ignore_index=True)
    hps_df = results_df[["variant", "seed", "fold", "best_params"]].copy()
    predictions = pd.DataFrame()  # E1 does not emit per-row predictions

    # Build the summary across all variants
    overall = {
        "experiment": SCRIPT_NAME,
        "recommendation": 1,
        "filter_version": args.filter_version,
        "n_seeds": len(seeds),
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "n_trials": args.n_trials,
        "n_jobs": n_jobs,
        "variants": summaries,
        "elapsed_sec": time.time() - t_start,
    }

    # Acceptance: V0 - V1 mean test macro-F1 gap
    v0 = summaries.get("V0", {}).get("mean_macro_f1", float("nan"))
    v1 = summaries.get("V1", {}).get("mean_macro_f1", float("nan"))
    gap = v0 - v1
    overall["v0_minus_v1_gap_pp"] = float(gap * 100)
    if gap >= 0.03:
        verdict = "PASS (leakage signal)"
    elif gap >= 0.01:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "FAIL (no leakage signal)"
    overall["acceptance_verdict"] = verdict
    print(f"\nE1 acceptance: V0 - V1 = {gap*100:.2f} pp → {verdict}")
    log_lines.append(f"\nE1 acceptance: V0 - V1 = {gap*100:.2f} pp → {verdict}")

    log_text = "\n".join(log_lines) + "\n"
    C.save_run(out_dir, results_df, overall, predictions, hps_df, log_text)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
