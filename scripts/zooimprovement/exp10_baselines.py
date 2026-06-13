#!/usr/bin/env python3
"""
exp10_baselines.py — E10: Sanity-check baselines (Rec 11)

Confirm the XGBoost model is learning signal above trivial baselines.

Run:
    python scripts/zooimprovement/exp10_baselines.py
    python scripts/zooimprovement/exp10_baselines.py --quick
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
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold

import common as C


SCRIPT_NAME = "exp10_baselines"

VARIANTS = [
    ("V0", "majority",     "V0: DummyClassifier(most_frequent)"),
    ("V1", "stratified",   "V1: DummyClassifier(stratified)"),
    ("V2", "blosum62",     "V2: BLOSUM62-only features + multinomial LR"),
    ("V3", "grantham",     "V3: Grantham-distance-only features + multinomial LR"),
    ("V4", "xgboost",      "V4: XGBoost (E1 best config)"),
]


def make_model(variant: str, seed: int):
    """Return a model_factory callable for the given variant."""
    if variant == "majority":
        return lambda: DummyClassifier(strategy="most_frequent", random_state=seed)
    if variant == "stratified":
        return lambda: DummyClassifier(strategy="stratified", random_state=seed)
    if variant == "blosum62":
        # 1-D BLOSUM62 score → standardised → multinomial LR
        return lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ])
    if variant == "grantham":
        return lambda: Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ])
    if variant == "xgboost":
        # Use a small grid of fixed XGBoost HPs (no HP search for speed).
        # early_stopping_rounds=None: nested_cv_classifier does not pass an
        # eval_set, so we must disable early stopping.
        def factory():
            return C.make_xgb_classifier(
                {"max_depth": 4, "n_estimators": 200, "learning_rate": 0.05,
                 "subsample": 0.8, "colsample_bytree": 0.8,
                 "min_child_weight": 1, "gamma": 0.0,
                 "reg_alpha": 1e-3, "reg_lambda": 1e-3},
                seed=seed,
                early_stopping_rounds=None,
            )
        return factory
    raise ValueError(f"Unknown variant: {variant!r}")


def featurise(variant: str, df: pd.DataFrame) -> np.ndarray:
    """Return the feature matrix for a non-XGBoost variant."""
    if variant in ("blosum62", "grantham"):
        if variant == "blosum62":
            return C.featurise_blosum62(df)
        return C.featurise_grantham(df)
    return None  # xgboost uses the full combined encoding


def main():
    args = C.parse_common_args("E10 — Baselines (Recommendation 11)")
    args = C.resolve_quick(args)
    seeds = C.parse_seeds(args.seeds)
    # E10 has no HP search (baselines are sklearn estimators with fixed HPs),
    # but we still resolve --n-jobs / ZOO_N_JOBS so the flag is honoured
    # across the whole suite and recorded in summary.json.
    n_jobs = args.n_jobs or int(os.environ.get("ZOO_N_JOBS", "1"))

    out_dir = C.default_out_dir(SCRIPT_NAME, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    df = C.load_curated(cfg=C.CuratedFilterConfig(version=args.filter_version))
    X_full, y_full, _ = C.encode_combined(df)
    groups = C.make_position_group_key(df)
    log_lines: list[str] = [
        f"E10: Baselines (Recommendation 11)",
        f"data shape (combined): {X_full.shape}",
        f"seeds: {seeds}  outer folds: {args.outer_folds}  inner folds: {args.inner_folds}  trials: {args.n_trials}",
        f"n_jobs (no HP search in E10; recorded for forward compat): {n_jobs}",
        "",
    ]

    all_results = []
    variant_summaries = []

    for label, variant, descr in VARIANTS:
        print(f"\n=== {descr} ===")
        log_lines.append(f"=== {descr} ===")
        if variant in ("blosum62", "grantham"):
            X = featurise(variant, df)
        else:
            X = X_full

        all_seeds = []
        for seed in seeds:
            C.set_seed(seed)
            outer_cv = C.make_outer_cv("position_ssp", args.outer_folds, seed)
            model_factory = make_model(variant, seed)
            res = C.nested_cv_classifier(
                X, y_full, groups,
                outer_cv=outer_cv, model_factory=model_factory,
            )
            res.insert(0, "seed", seed)
            res.insert(0, "variant", label)
            all_seeds.append(res)
        per_variant = pd.concat(all_seeds, ignore_index=True)
        all_results.append(per_variant)
        m = float(per_variant["test_macro_f1"].mean())
        s = float(per_variant["test_macro_f1"].std(ddof=1))
        one = f"EXP10 | {label} | {variant} | mean_macro_f1={m:.4f} ± {s:.4f}"
        print(one); log_lines.append(one)
        variant_summaries.append({"variant": label, "model": variant, "description": descr,
                                  "mean_macro_f1": m, "std_macro_f1": s})

    results_df = pd.concat(all_results, ignore_index=True)
    hps_df = pd.DataFrame()  # no HP search
    predictions = pd.DataFrame()

    f1s = {v["variant"]: v["mean_macro_f1"] for v in variant_summaries}
    xgb_f1 = f1s.get("V4", 0)
    trivial_f1s = [f1s[v] for v in ("V0", "V1", "V2", "V3")]
    gap = xgb_f1 - max(trivial_f1s) if trivial_f1s else 0
    if gap >= 0.05:
        verdict = "PASS"
    elif gap >= 0.01:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "FAIL"
    overall = {
        "experiment": SCRIPT_NAME,
        "recommendation": 11,
        "n_seeds": len(seeds),
        "n_jobs": n_jobs,
        "variant_summaries": variant_summaries,
        "gap_xgb_minus_best_trivial_pp": float(gap * 100),
        "acceptance_verdict": verdict,
        "elapsed_sec": time.time() - t_start,
    }
    print(f"\nE10 acceptance: XGBoost vs best trivial = {gap*100:.2f} pp → {verdict}")
    log_lines.append(f"\nE10 acceptance: XGBoost vs best trivial = {gap*100:.2f} pp → {verdict}")
    log_text = "\n".join(log_lines) + "\n"
    C.save_run(out_dir, results_df, overall, predictions, hps_df, log_text)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
