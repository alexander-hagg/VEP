#!/usr/bin/env python3
"""
exp02_curated_filter.py — E2: Named, versioned curated filter (Recommendation 2)

Verify the curated filter is deterministic and quantify sensitivity to
stricter filtering.

Run:
    python scripts/zooimprovement/exp02_curated_filter.py
    python scripts/zooimprovement/exp02_curated_filter.py --quick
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
import hashlib
import json
import os
import time
import numpy as np
import pandas as pd

import common as C


SCRIPT_NAME = "exp02_curated_filter"

VARIANTS = [
    ("V0", "V0: original loader", C.CuratedFilterConfig(
        require_use_y=False, require_correct_y=False, require_used_in_paper=False,
        require_substitution_only=False, version="loader-original",
    )),
    ("V1", "V1: require_use_y=True (default)", C.CuratedFilterConfig(
        require_use_y=True, require_correct_y=False, require_used_in_paper=False,
        require_substitution_only=False, version="v1.0.0",
    )),
    ("V2", "V2: + require_correct_y=True", C.CuratedFilterConfig(
        require_use_y=True, require_correct_y=True, require_used_in_paper=False,
        require_substitution_only=False, version="v1.1.0",
    )),
    ("V3", "V3: + require_used_in_paper=True", C.CuratedFilterConfig(
        require_use_y=True, require_correct_y=True, require_used_in_paper=True,
        require_substitution_only=False, version="v1.2.0",
    )),
    ("V4", "V4: + require_substitution_only=True", C.CuratedFilterConfig(
        require_use_y=True, require_correct_y=True, require_used_in_paper=True,
        require_substitution_only=True, version="v1.3.0",
    )),
]


def determinism_check(df_full: pd.DataFrame) -> tuple[bool, str, str]:
    """Run filter_curated twice with the default config, compare md5."""
    cfg = C.CuratedFilterConfig()
    a = C.filter_curated(df_full, cfg)
    b = C.filter_curated(df_full, cfg)
    h_a = hashlib.md5(a.to_csv(index=False).encode()).hexdigest()
    h_b = hashlib.md5(b.to_csv(index=False).encode()).hexdigest()
    return h_a == h_b, h_a, h_b


def main():
    args = C.parse_common_args("E2 — Curated filter (Recommendation 2)")
    args = C.resolve_quick(args)
    seeds = C.parse_seeds(args.seeds)
    n_jobs = args.n_jobs or int(os.environ.get("ZOO_N_JOBS", "1"))

    out_dir = C.default_out_dir(SCRIPT_NAME, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    df_full = C.load_curated(cfg=C.CuratedFilterConfig(
        require_use_y=False, require_correct_y=False, require_used_in_paper=False,
        require_substitution_only=False, version="loader-original",
    ))
    print(f"Full curated dataset: {df_full.shape}")

    log_lines: list[str] = [
        f"E2: Curated filter (Recommendation 2)",
        f"seeds: {seeds}",
        f"outer folds: {args.outer_folds}  inner folds: {args.inner_folds}  trials: {args.n_trials}",
        f"n_jobs (Optuna trials in parallel): {n_jobs}",
        "",
    ]

    # Run pytest on the common tests
    test_path = _SUITE_DIR / "tests" / "test_common.py"
    print(f"\nRunning pytest {test_path} ...")
    rc, test_output = C.run_pytest(test_path)
    log_lines.append(f"pytest exit code: {rc}")
    log_lines.append(test_output)

    # Determism check (with default config)
    det_ok, h_a, h_b = determinism_check(df_full)
    log_lines.append(f"\nDeterminism check (default config): {det_ok}  (md5={h_a[:8]} vs {h_b[:8]})")

    # Per-variant summary
    all_results: list[pd.DataFrame] = []
    variant_summaries: list[dict] = []
    for label, descr, cfg in VARIANTS:
        print(f"\n=== {descr} ===")
        df_var = C.load_curated(cfg=cfg)
        n_rows = len(df_var)
        class_dist = df_var["effect"].value_counts().to_dict()
        print(f"  rows: {n_rows}  class_dist: {class_dist}")
        log_lines.append(f"\n{label} | {descr}  rows={n_rows}  class_dist={class_dist}")

        # For V0 we only record the row count (no CV — matches the spec).
        if label == "V0":
            variant_summaries.append({
                "variant": label, "description": descr, "n_rows": n_rows,
                "class_dist": class_dist, "mean_macro_f1": None,
                "std_macro_f1": None, "ran_cv": False,
            })
            continue

        X, y, _ = C.encode_combined(df_var)
        groups = C.make_position_group_key(df_var)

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
            res.insert(0, "n_rows", n_rows)
            all_seeds.append(res)
        per_variant = pd.concat(all_seeds, ignore_index=True)
        all_results.append(per_variant)
        mean_f1 = float(per_variant["test_macro_f1"].mean())
        std_f1 = float(per_variant["test_macro_f1"].std(ddof=1))
        one_line = f"EXP02 | {label} | mean_macro_f1={mean_f1:.4f} ± {std_f1:.4f}"
        print(one_line)
        log_lines.append(one_line)
        variant_summaries.append({
            "variant": label, "description": descr, "n_rows": n_rows,
            "class_dist": class_dist, "mean_macro_f1": mean_f1,
            "std_macro_f1": std_f1, "ran_cv": True,
        })

    if all_results:
        results_df = pd.concat(all_results, ignore_index=True)
    else:
        results_df = pd.DataFrame()
    hps_df = results_df[["variant", "seed", "fold", "best_params"]] if not results_df.empty else pd.DataFrame()
    predictions = pd.DataFrame()

    # Sensitivity: |F1(V3) - F1(V1)| in pp
    f1s = {s["variant"]: s.get("mean_macro_f1") for s in variant_summaries if s["ran_cv"]}
    delta = (f1s.get("V3", float("nan")) or float("nan")) - (f1s.get("V1", float("nan")) or float("nan"))
    sensitivity = "sensitive" if abs(delta) >= 0.03 else "robust"

    overall = {
        "experiment": SCRIPT_NAME,
        "recommendation": 2,
        "n_seeds": len(seeds),
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "n_trials": args.n_trials,
        "n_jobs": n_jobs,
        "determinism_check_passed": det_ok,
        "pytest_exit_code": rc,
        "pytest_summary": test_output.splitlines()[-3:] if test_output else [],
        "variant_summaries": variant_summaries,
        "delta_F1_V3_minus_V1_pp": float(delta * 100) if not np.isnan(delta) else None,
        "sensitivity_label": sensitivity,
        "elapsed_sec": time.time() - t_start,
    }
    verdict = "PASS" if det_ok and rc == 0 else "INCONCLUSIVE"
    overall["acceptance_verdict"] = verdict
    print(f"\nE2 acceptance: determinism={det_ok}  pytest_rc={rc}  sensitivity={sensitivity}  → {verdict}")
    log_lines.append(f"\nE2 acceptance: determinism={det_ok}  pytest_rc={rc}  sensitivity={sensitivity}  → {verdict}")

    log_text = "\n".join(log_lines) + "\n"
    C.save_run(out_dir, results_df, overall, predictions, hps_df, log_text)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
