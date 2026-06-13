#!/usr/bin/env python3
"""
exp06_modification_type.py — E6: One-hot modification_type (Rec 6)

Quantify the effect of (a) keeping vs dropping non-substitution rows and
(b) adding a one-hot modification_type feature.

Run:
    python scripts/zooimprovement/exp06_modification_type.py
    python scripts/zooimprovement/exp06_modification_type.py --quick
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
import os
import time
import numpy as np
import pandas as pd

import common as C


SCRIPT_NAME = "exp06_modification_type"

VARIANTS = [
    ("V0", "no_filter_no_modtype",  "V0: no filter, no mod_type feature (current)"),
    ("V1", "keep_all_with_modtype", "V1: keep all rows, add one-hot mod_type"),
    ("V2", "drop_nonsub_no_modtype", "V2: drop non-substitution, no mod_type feature"),
    ("V3", "drop_nonsub_with_modtype","V3: drop non-substitution + mod_type (constant, sanity)"),
]


def encode_for_variant(df: pd.DataFrame, variant: str) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """Encode X and y for a given variant. Returns (X, y, feature_names, n_rows)."""
    if variant == "no_filter_no_modtype":
        X, y, names = C.encode_combined(df)
        return X, y, names, len(df)
    if variant == "keep_all_with_modtype":
        X, y, names = C.encode_combined(df, add_modification_type=True)
        return X, y, names, len(df)
    if variant == "drop_nonsub_no_modtype":
        df_sub = df[df["modification_type"].astype(str).str.lower() == "substitution"].reset_index(drop=True)
        X, y, names = C.encode_combined(df_sub)
        return X, y, names, len(df_sub)
    if variant == "drop_nonsub_with_modtype":
        df_sub = df[df["modification_type"].astype(str).str.lower() == "substitution"].reset_index(drop=True)
        X, y, names = C.encode_combined(df_sub, add_modification_type=True)
        return X, y, names, len(df_sub)
    raise ValueError(f"Unknown variant: {variant!r}")


def main():
    args = C.parse_common_args("E6 — One-hot modification_type (Recommendation 6)")
    args = C.resolve_quick(args)
    seeds = C.parse_seeds(args.seeds)
    n_jobs = args.n_jobs or int(os.environ.get("ZOO_N_JOBS", "1"))

    out_dir = C.default_out_dir(SCRIPT_NAME, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    df = C.load_curated(cfg=C.CuratedFilterConfig(version=args.filter_version))
    log_lines: list[str] = [
        f"E6: One-hot modification_type (Recommendation 6)",
        f"seeds: {seeds}  outer folds: {args.outer_folds}  inner folds: {args.inner_folds}  trials: {args.n_trials}",
        f"n_jobs (Optuna trials in parallel): {n_jobs}",
        f"full dataset: {df.shape}  mod_type distribution: {df['modification_type'].value_counts().to_dict()}",
        "",
    ]

    all_results = []
    variant_summaries = []

    for label, strategy, descr in VARIANTS:
        print(f"\n=== {descr} ===")
        log_lines.append(f"=== {descr} ===")
        X, y, names, n_rows = encode_for_variant(df, strategy)
        n_nan = C.detect_nan_in_X(X)
        print(f"  X shape: {X.shape}  NaN count: {n_nan}  n_rows: {n_rows}")
        log_lines.append(f"  X shape: {X.shape}  NaN count: {n_nan}  n_rows: {n_rows}")
        groups = C.make_position_group_key(df.iloc[:n_rows].reset_index(drop=True))

        all_seeds = []
        for seed in seeds:
            C.set_seed(seed)
            outer_cv = C.make_outer_cv("position_ssp", args.outer_folds, seed)
            res = C.nested_cv_xgb(
                X, y, groups, outer_cv=outer_cv, inner_cv=args.inner_folds,
                n_trials=args.n_trials, seed=seed, n_jobs=n_jobs,
                inner_metric="mlogloss",
            )
            res.insert(0, "seed", seed)
            res.insert(0, "variant", label)
            res.insert(0, "nan_count", n_nan)
            res.insert(0, "n_rows", n_rows)
            all_seeds.append(res)
        per_variant = pd.concat(all_seeds, ignore_index=True)
        all_results.append(per_variant)
        m = float(per_variant["test_macro_f1"].mean())
        s = float(per_variant["test_macro_f1"].std(ddof=1))
        one = f"EXP06 | {label} | NaN={n_nan} | mean_macro_f1={m:.4f} ± {s:.4f}"
        print(one); log_lines.append(one)
        variant_summaries.append({"variant": label, "strategy": strategy, "description": descr,
                                  "nan_count": n_nan, "n_rows": n_rows,
                                  "mean_macro_f1": m, "std_macro_f1": s})

    results_df = pd.concat(all_results, ignore_index=True)
    hps_df = results_df[["variant", "seed", "fold", "best_params"]]
    predictions = pd.DataFrame()

    v0 = next(v for v in variant_summaries if v["variant"] == "V0")
    bug_present = v0["nan_count"] > 0
    fixed_variants = [v for v in variant_summaries if v["variant"] != "V0" and v["nan_count"] == 0]
    f1_drop_ok = all(v["mean_macro_f1"] >= v0["mean_macro_f1"] - 0.01 for v in fixed_variants)
    if bug_present and fixed_variants and f1_drop_ok:
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE"
    overall = {
        "experiment": SCRIPT_NAME,
        "recommendation": 6,
        "n_seeds": len(seeds),
        "n_jobs": n_jobs,
        "variant_summaries": variant_summaries,
        "bug_present_in_V0": bug_present,
        "acceptance_verdict": verdict,
        "elapsed_sec": time.time() - t_start,
    }
    print(f"\nE6 acceptance: bug_present={bug_present}  fixed={len(fixed_variants)}  f1_drop_ok={f1_drop_ok} → {verdict}")
    log_lines.append(f"\nE6 acceptance: bug_present={bug_present}  fixed={len(fixed_variants)}  f1_drop_ok={f1_drop_ok} → {verdict}")
    log_text = "\n".join(log_lines) + "\n"
    C.save_run(out_dir, results_df, overall, predictions, hps_df, log_text)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
