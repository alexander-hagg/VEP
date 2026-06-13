#!/usr/bin/env python3
"""
exp07_optuna_objective.py — E7: macro-F1 as Optuna inner objective (Rec 8)

Tests whether the choice of inner Optuna objective changes the best HPs
and the resulting test F1.

Run:
    python scripts/zooimprovement/exp07_optuna_objective.py
    python scripts/zooimprovement/exp07_optuna_objective.py --quick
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
import json
import numpy as np
import pandas as pd

import common as C


SCRIPT_NAME = "exp07_optuna_objective"

VARIANTS = [
    ("V0", "accuracy",            "V0: inner objective = accuracy"),
    ("V1", "mlogloss",            "V1: inner objective = mlogloss (current vep default)"),
    ("V2", "macro_f1",            "V2: inner objective = macro_f1 (custom)"),
    ("V3", "balanced_accuracy",   "V3: inner objective = balanced_accuracy"),
]


def main():
    args = C.parse_common_args("E7 — Inner Optuna objective (Recommendation 8)")
    args = C.resolve_quick(args)
    seeds = C.parse_seeds(args.seeds)
    n_jobs = args.n_jobs or int(os.environ.get("ZOO_N_JOBS", "1"))

    out_dir = C.default_out_dir(SCRIPT_NAME, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    df = C.load_curated(cfg=C.CuratedFilterConfig(version=args.filter_version))
    X, y, _ = C.encode_combined(df)
    groups = C.make_position_group_key(df)
    log_lines: list[str] = [
        f"E7: Inner Optuna objective (Recommendation 8)",
        f"data shape: X={X.shape} y={y.shape}",
        f"seeds: {seeds}  outer folds: {args.outer_folds}  inner folds: {args.inner_folds}  trials: {args.n_trials}",
        f"n_jobs (Optuna trials in parallel): {n_jobs}",
        "",
    ]

    all_results = []
    variant_summaries = []
    # For Jaccard similarity of best HPs (top 3 keys, by value-rank)
    best_hps_per_variant: dict[str, list[dict]] = {v[0]: [] for v in VARIANTS}

    for label, metric, descr in VARIANTS:
        print(f"\n=== {descr} ===")
        log_lines.append(f"=== {descr} ===")
        all_seeds = []
        for seed in seeds:
            C.set_seed(seed)
            outer_cv = C.make_outer_cv("position_ssp", args.outer_folds, seed)
            res = C.nested_cv_xgb(
                X, y, groups, outer_cv=outer_cv, inner_cv=args.inner_folds,
                n_trials=args.n_trials, seed=seed, n_jobs=n_jobs,
                inner_metric=metric,
            )
            res.insert(0, "seed", seed)
            res.insert(0, "variant", label)
            all_seeds.append(res)
            for _, row in res.iterrows():
                best_hps_per_variant[label].append(json.loads(row["best_params"]))
        per_variant = pd.concat(all_seeds, ignore_index=True)
        all_results.append(per_variant)
        m = float(per_variant["test_macro_f1"].mean())
        s = float(per_variant["test_macro_f1"].std(ddof=1))
        one = f"EXP07 | {label} | inner={metric} | mean_macro_f1={m:.4f} ± {s:.4f}"
        print(one); log_lines.append(one)
        variant_summaries.append({"variant": label, "inner_metric": metric, "description": descr,
                                  "mean_macro_f1": m, "std_macro_f1": s})

    results_df = pd.concat(all_results, ignore_index=True)
    hps_df = results_df[["variant", "seed", "fold", "best_params"]]
    predictions = pd.DataFrame()

    def jaccard_top_k(a: list[dict], b: list[dict], k: int = 3) -> float:
        """Jaccard similarity of the top-k HP names by typical magnitude."""
        # Use the *last* fold's HPs from V0 and V2 (representative of the typical choice)
        if not a or not b:
            return 0.0
        # rank keys by mean value across all runs
        ka = sorted(a[-1].keys(), key=lambda k: abs(a[-1][k]), reverse=True)[:k]
        kb = sorted(b[-1].keys(), key=lambda k: abs(b[-1][k]), reverse=True)[:k]
        s1, s2 = set(ka), set(kb)
        return len(s1 & s2) / max(len(s1 | s2), 1)

    jaccard_v0_v2 = jaccard_top_k(best_hps_per_variant["V0"], best_hps_per_variant["V2"], k=3)
    f1s = {v["variant"]: v["mean_macro_f1"] for v in variant_summaries}
    delta = f1s.get("V2", 0) - f1s.get("V1", 0)
    if delta >= 0.01:
        verdict = "PASS"
    elif delta >= 0.0:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "FAIL (V2 lower than V1)"
    overall = {
        "experiment": SCRIPT_NAME,
        "recommendation": 8,
        "n_seeds": len(seeds),
        "n_jobs": n_jobs,
        "variant_summaries": variant_summaries,
        "jaccard_top3_V0_V2": float(jaccard_v0_v2),
        "delta_F1_V2_minus_V1_pp": float(delta * 100),
        "acceptance_verdict": verdict,
        "elapsed_sec": time.time() - t_start,
    }
    print(f"\nE7 acceptance: ΔF1(V2-V1)={delta*100:.2f}pp  Jaccard(V0,V2)={jaccard_v0_v2:.2f} → {verdict}")
    log_lines.append(f"\nE7 acceptance: ΔF1(V2-V1)={delta*100:.2f}pp  Jaccard(V0,V2)={jaccard_v0_v2:.2f} → {verdict}")
    log_text = "\n".join(log_lines) + "\n"
    C.save_run(out_dir, results_df, overall, predictions, hps_df, log_text)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
