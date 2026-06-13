#!/usr/bin/env python3
"""
exp03_class_imbalance.py — E3: Class-imbalance handling (Recommendation 3)

Find the best class-imbalance strategy for XGBoost on the 3-class dataset.

Run:
    python scripts/zooimprovement/exp03_class_imbalance.py
    python scripts/zooimprovement/exp03_class_imbalance.py --quick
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

import json
import os
import time
import numpy as np
import pandas as pd

import common as C


SCRIPT_NAME = "exp03_class_imbalance"

VARIANTS = [
    ("V0", "no_sample_weight",        "V0: no class weighting (baseline)"),
    ("V1", "inverse",                  "V1: sample_weight = 1/class_freq"),
    ("V2", "sqrt",                     "V2: sample_weight = (1/class_freq)^0.5"),
    ("V3", "smotenc",                  "V3: SMOTENC oversampling (skipped if imblearn missing)"),
    ("V4", "smote_tomek",              "V4: SMOTE + Tomek links (skipped if imblearn missing)"),
]


def main():
    args = C.parse_common_args("E3 — Class-imbalance handling (Recommendation 3)")
    args = C.resolve_quick(args)
    seeds = C.parse_seeds(args.seeds)
    n_jobs = args.n_jobs or int(os.environ.get("ZOO_N_JOBS", "1"))

    out_dir = C.default_out_dir(SCRIPT_NAME, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    df = C.load_curated(cfg=C.CuratedFilterConfig(version=args.filter_version))
    X, y, feature_names = C.encode_combined(df)
    cat_idx = C.combined_categorical_indices(X.shape[1])
    log_lines: list[str] = [
        f"E3: Class-imbalance handling (Recommendation 3)",
        f"filter version: {args.filter_version}",
        f"data shape: X={X.shape} y={y.shape}",
        f"seeds: {seeds}  outer folds: {args.outer_folds}  inner folds: {args.inner_folds}  trials: {args.n_trials}",
        f"n_jobs (Optuna trials in parallel): {n_jobs}",
        f"imblearn available: {C.IMBLEARN_AVAILABLE}",
        "",
    ]

    groups = C.make_position_group_key(df)

    all_results: list[pd.DataFrame] = []
    variant_summaries: list[dict] = []

    for label, strategy, descr in VARIANTS:
        print(f"\n=== {descr} ===")
        log_lines.append(f"=== {descr} ===")

        preprocess_fn = None
        fit_kwargs_fn = None
        skipped_reason = None

        if strategy in ("smotenc", "smote_tomek"):
            if not C.IMBLEARN_AVAILABLE:
                skipped_reason = "imbalanced-learn not installed"
            else:
                try:
                    preprocess_fn = C.make_oversample_fn(strategy, cat_idx, seed=42)
                except Exception as e:
                    skipped_reason = f"oversample_fn failed: {e}"
        else:
            fit_kwargs_fn = C.make_sample_weight_fn(strategy if strategy != "no_sample_weight" else "none")

        if skipped_reason is not None:
            print(f"  SKIPPED: {skipped_reason}")
            log_lines.append(f"  SKIPPED: {skipped_reason}")
            variant_summaries.append({
                "variant": label, "description": descr, "strategy": strategy,
                "skipped": True, "reason": skipped_reason,
            })
            continue

        all_seeds: list[pd.DataFrame] = []
        for seed in seeds:
            C.set_seed(seed)
            outer_cv = C.make_outer_cv("position_ssp", args.outer_folds, seed)
            res = C.nested_cv_xgb(
                X, y, groups, outer_cv=outer_cv, inner_cv=args.inner_folds,
                n_trials=args.n_trials, seed=seed, n_jobs=n_jobs,
                inner_metric="mlogloss",
                preprocess_fn=preprocess_fn, fit_kwargs_fn=fit_kwargs_fn,
            )
            res.insert(0, "seed", seed)
            res.insert(0, "variant", label)
            all_seeds.append(res)
        per_variant = pd.concat(all_seeds, ignore_index=True)
        all_results.append(per_variant)

        mean_f1 = float(per_variant["test_macro_f1"].mean())
        std_f1 = float(per_variant["test_macro_f1"].std(ddof=1))

        # Pull per-class F1 from JSON column
        per_class = []
        for js in per_variant["test_per_class_f1_json"]:
            per_class.append(json.loads(js))
        per_class_mean = np.mean(per_class, axis=0)
        one_line = (f"EXP03 | {label} | mean_macro_f1={mean_f1:.4f} ± {std_f1:.4f}  "
                    f"per_class_f1={[f'{x:.3f}' for x in per_class_mean]}")
        print(one_line)
        log_lines.append(one_line)
        variant_summaries.append({
            "variant": label, "description": descr, "strategy": strategy,
            "skipped": False, "mean_macro_f1": mean_f1, "std_macro_f1": std_f1,
            "per_class_f1_mean": per_class_mean.tolist(),
        })

    results_df = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    hps_df = results_df[["variant", "seed", "fold", "best_params"]] if not results_df.empty else pd.DataFrame()
    predictions = pd.DataFrame()

    # Acceptance: V1 or V2 mean macro-F1 is ≥ 1.5 pp higher than V0 AND minority LoF F1 ≥ 2 pp higher
    by_v = {v["variant"]: v for v in variant_summaries if not v.get("skipped")}
    v0 = by_v.get("V0", {})
    v1 = by_v.get("V1", {})
    v2 = by_v.get("V2", {})
    delta_f1 = max(
        (v1.get("mean_macro_f1") or 0) - (v0.get("mean_macro_f1") or 0),
        (v2.get("mean_macro_f1") or 0) - (v0.get("mean_macro_f1") or 0),
    )
    # minority LoF = label 1
    delta_lof = max(
        ((v1.get("per_class_f1_mean") or [0, 0, 0])[1]) - ((v0.get("per_class_f1_mean") or [0, 0, 0])[1]),
        ((v2.get("per_class_f1_mean") or [0, 0, 0])[1]) - ((v0.get("per_class_f1_mean") or [0, 0, 0])[1]),
    )
    if delta_f1 >= 0.015 and delta_lof >= 0.02:
        verdict = "PASS"
    else:
        verdict = "INCONCLUSIVE / FAIL"
    overall = {
        "experiment": SCRIPT_NAME,
        "recommendation": 3,
        "n_seeds": len(seeds),
        "n_jobs": n_jobs,
        "variant_summaries": variant_summaries,
        "delta_macro_f1_best_minus_V0_pp": float(delta_f1 * 100),
        "delta_minority_LoF_f1_best_minus_V0_pp": float(delta_lof * 100),
        "acceptance_verdict": verdict,
        "elapsed_sec": time.time() - t_start,
    }
    print(f"\nE3 acceptance: Δmacro_f1={delta_f1*100:.2f}pp ΔLoF_f1={delta_lof*100:.2f}pp → {verdict}")
    log_lines.append(f"\nE3 acceptance: Δmacro_f1={delta_f1*100:.2f}pp ΔLoF_f1={delta_lof*100:.2f}pp → {verdict}")
    log_text = "\n".join(log_lines) + "\n"
    C.save_run(out_dir, results_df, overall, predictions, hps_df, log_text)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
