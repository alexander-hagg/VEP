#!/usr/bin/env python3
"""
exp08_feature_importance.py — E8: Permutation on fold model / SHAP (Rec 9)

Compare the current post-hoc permutation importance (refit on full data) with
permutation on the actual fold model and with SHAP.

Run:
    python scripts/zooimprovement/exp08_feature_importance.py
    python scripts/zooimprovement/exp08_feature_importance.py --quick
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
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from scipy.stats import spearmanr

import common as C


SCRIPT_NAME = "exp08_feature_importance"


def get_best_hp_per_fold(X, y, groups, n_outer, n_inner, n_trials, seed, n_jobs: int = 1):
    """Run a quick nested CV to get the best HPs per fold (reused by all variants)."""
    from sklearn.model_selection import StratifiedKFold
    outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    best_hps = []
    fitted_models = []
    for fold_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y, groups)):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        sampler = C.TPESampler(seed=seed + fold_idx * 100)
        study = C.optuna.create_study(direction="minimize", sampler=sampler)
        def _obj(trial):
            return C.xgb_inner_objective(
                trial, X_tr, y_tr,
                inner_folds=n_inner, seed=seed + fold_idx * 100, inner_metric="mlogloss",
            )
        # `n_jobs` is a kwarg of `study.optimize`, NOT of `optuna.create_study`.
        study.optimize(_obj, n_trials=n_trials, n_jobs=n_jobs, show_progress_bar=False)
        best_params = study.best_params
        # Refit on full outer train with early stopping.  Remap canonical -> XGB.
        X_es_tr, X_es_val, y_es_tr, y_es_val = train_test_split(
            X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=seed + fold_idx * 100,
        )
        y_es_tr_xgb = C.encode_labels(y_es_tr)
        y_es_val_xgb = C.encode_labels(y_es_val)
        model = C.make_xgb_classifier(best_params, seed=seed + fold_idx * 100)
        model.fit(X_es_tr, y_es_tr_xgb, eval_set=[(X_es_val, y_es_val_xgb)], verbose=False)
        # `y_te` is left in canonical form for the downstream permutation_importance
        # calls (see below), which compare model predictions to y_te.  Since the
        # model predicts XGB labels, we remap y_te to XGB at the call sites.
        y_te_xgb = C.encode_labels(y_te)
        best_hps.append(best_params)
        fitted_models.append((model, X_te, y_te_xgb, y_te))
    return best_hps, fitted_models


def importance_v0_posthoc(X, y, feature_names, best_hps, seed):
    """V0: re-fit on full data, return XGBoost feature_importances_."""
    # Disable early stopping for the V0 refit (no eval_set available).
    # y is in canonical form; remap to XGB before fit.
    y_xgb = C.encode_labels(y)
    model = C.make_xgb_classifier(best_hps[-1], seed=seed, early_stopping_rounds=None)
    model.fit(X, y_xgb)
    return model.feature_importances_


def importance_v1_permutation(fitted_models, feature_names, seed):
    """V1: permutation_importance on each of the 5 outer-fold models, averaged.

    `fitted_models` is a list of (model, X_te, y_te_xgb, y_te_canonical) tuples;
    we pass y_te_xgb to permutation_importance because the model predicts XGB labels.
    """
    importances = []
    for model, X_te, y_te_xgb, _y_te_canon in fitted_models:
        r = permutation_importance(model, X_te, y_te_xgb, n_repeats=10, random_state=seed, n_jobs=1)
        importances.append(r.importances_mean)
    return np.mean(importances, axis=0)


def importance_v2_shap(fitted_models, X_background, feature_names, seed):
    """V2: SHAP TreeExplainer on each fold model, with k-means background summary."""
    if not C.SHAP_AVAILABLE:
        raise ImportError("shap is not installed; install with `pip install shap`")
    import shap
    # k-means background (k=10 by default)
    bg = shap.kmeans(X_background, k=min(10, len(X_background)))
    importances = []
    for model, X_te, y_te_xgb, _y_te_canon in fitted_models:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_te)
        # sv may be: (a) a list of (n, p) arrays (one per class), or
        # (b) a single (n, p, n_classes) array (newer SHAP), or
        # (c) a single (n, p) array (binary case).
        if isinstance(sv, list):
            mean_abs = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
        elif sv.ndim == 3:
            # (n, p, n_classes) → average over samples and classes
            mean_abs = np.abs(sv).mean(axis=(0, 2))
        else:
            mean_abs = np.abs(sv).mean(axis=0)
        importances.append(mean_abs)
    return np.mean(importances, axis=0)


def main():
    args = C.parse_common_args("E8 — Feature importance (Recommendation 9)")
    args = C.resolve_quick(args)
    seeds = C.parse_seeds(args.seeds)
    n_jobs = args.n_jobs or int(os.environ.get("ZOO_N_JOBS", "1"))

    out_dir = C.default_out_dir(SCRIPT_NAME, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    df = C.load_curated(cfg=C.CuratedFilterConfig(version=args.filter_version))
    X, y, feature_names = C.encode_combined(df)
    groups = C.make_position_group_key(df)
    log_lines: list[str] = [
        f"E8: Feature importance (Recommendation 9)",
        f"data shape: X={X.shape} y={y.shape}",
        f"seeds: {seeds}  outer folds: {args.outer_folds}  inner folds: {args.inner_folds}  trials: {args.n_trials}",
        f"n_jobs (Optuna trials in parallel): {n_jobs}",
        f"SHAP available: {C.SHAP_AVAILABLE}",
        "",
    ]

    all_results = []
    variant_summaries = []

    for seed in seeds:
        C.set_seed(seed)
        log_lines.append(f"\n--- seed {seed} ---")
        print(f"\n--- seed {seed} ---")
        # 1) Run a quick nested CV to get best HPs + fold models
        best_hps, fitted_models = get_best_hp_per_fold(
            X, y, groups, args.outer_folds, args.inner_folds, args.n_trials, seed,
            n_jobs=n_jobs,
        )
        log_lines.append(f"  best HPs (last fold): {best_hps[-1]}")

        # 2) Compute importance for each method
        v0_imp = importance_v0_posthoc(X, y, feature_names, best_hps, seed)
        v1_imp = importance_v1_permutation(fitted_models, feature_names, seed)
        try:
            # background = random 100 training rows
            np.random.seed(seed)
            bg_idx = np.random.choice(len(X), size=min(100, len(X)), replace=False)
            X_bg = X[bg_idx]
            v2_imp = importance_v2_shap(fitted_models, X_bg, feature_names, seed)
            v2_ok = True
        except Exception as e:
            log_lines.append(f"  V2 SHAP failed: {e}")
            v2_imp = np.zeros_like(v0_imp)
            v2_ok = False

        # 3) Per-feature importance table
        imp_df = pd.DataFrame({
            "feature": feature_names,
            "v0_posthoc": v0_imp,
            "v1_permutation": v1_imp,
            "v2_shap": v2_imp,
        })
        imp_path = out_dir / f"importances_seed{seed}.csv"
        imp_df.sort_values("v0_posthoc", ascending=False).to_csv(imp_path, index=False)
        log_lines.append(f"  Wrote {imp_path}")

        # 4) Spearman correlations between methods
        rho01, _ = spearmanr(v0_imp, v1_imp)
        rho02, _ = spearmanr(v0_imp, v2_imp) if v2_ok else (float("nan"), None)
        rho12, _ = spearmanr(v1_imp, v2_imp) if v2_ok else (float("nan"), None)

        # 5) Top-15 agreement table
        top15_v0 = set(imp_df.nlargest(15, "v0_posthoc")["feature"])
        top15_v1 = set(imp_df.nlargest(15, "v1_permutation")["feature"])
        top15_v2 = set(imp_df.nlargest(15, "v2_shap")["feature"]) if v2_ok else set()
        in_v0_not_v1 = top15_v0 - top15_v1
        in_v0_not_v2 = top15_v0 - top15_v2 if v2_ok else set()
        top5_v0 = set(imp_df.nlargest(5, "v0_posthoc")["feature"])

        # 6) Per-fold stability of top-5 (V1 only — V0 has one model)
        # Use the fitted_models list and re-evaluate V1 to get per-fold std
        v1_per_fold = []
        for model, X_te, y_te_xgb, _y_te_canon in fitted_models:
            r = permutation_importance(model, X_te, y_te_xgb, n_repeats=10, random_state=seed, n_jobs=1)
            v1_per_fold.append(r.importances_mean)
        v1_per_fold = np.array(v1_per_fold)
        # std of importance for the top-5 features (by mean)
        top5_idx = np.argsort(-v1_per_fold.mean(axis=0))[:5]
        top5_stds = {feature_names[i]: float(v1_per_fold[:, i].std(ddof=1)) for i in top5_idx}

        summary = {
            "seed": seed,
            "spearman_v0_v1": float(rho01),
            "spearman_v0_v2": float(rho02) if v2_ok else None,
            "spearman_v1_v2": float(rho12) if v2_ok else None,
            "top5_v0_features": sorted(top5_v0),
            "v0_top5_not_in_v1_top15": sorted(in_v0_not_v1 & top5_v0),
            "v0_top5_not_in_v2_top15": sorted(in_v0_not_v2 & top5_v0) if v2_ok else None,
            "top5_stability_v1": top5_stds,
            "v2_shap_ran": v2_ok,
        }
        variant_summaries.append(summary)
        rho02_str = f"{rho02:.3f}" if v2_ok else "nan"
        rho12_str = f"{rho12:.3f}" if v2_ok else "nan"
        log_lines.append(f"  spearman V0-V1: {rho01:.3f}  V0-V2: {rho02_str}  V1-V2: {rho12_str}")
        log_lines.append(f"  V0 top-5 features: {sorted(top5_v0)}")
        log_lines.append(f"  V0 top-5 NOT in V1 top-15: {sorted(in_v0_not_v1 & top5_v0)}")
        one = (f"EXP08 | seed={seed} | V0 top-5: {sorted(top5_v0)} | "
               f"in V1 top-15: {sorted(top5_v0 & top15_v1)} | "
               f"in V2 top-15: {sorted(top5_v0 & top15_v2) if v2_ok else 'N/A'}")
        print(one)
        log_lines.append(one)

        # also keep a long-form results table for this seed (per-feature)
        for fname, v0i, v1i, v2i in zip(feature_names, v0_imp, v1_imp, v2_imp):
            all_results.append({
                "seed": seed,
                "feature": fname,
                "v0_posthoc": float(v0i),
                "v1_permutation": float(v1i),
                "v2_shap": float(v2i) if v2_ok else float("nan"),
            })

    results_df = pd.DataFrame(all_results)
    hps_df = pd.DataFrame()
    predictions = pd.DataFrame()

    # Acceptance: V0 ranks a feature in the top-5 that V1 and V2 both rank outside the top-15
    leakage_signals = []
    for s in variant_summaries:
        candidates = s["v0_top5_not_in_v1_top15"]
        if s["v2_shap_ran"] and s["v0_top5_not_in_v2_top15"]:
            candidates = [f for f in candidates if f in s["v0_top5_not_in_v2_top15"]]
        leakage_signals.append({"seed": s["seed"], "candidates": candidates})
    any_signal = any(l["candidates"] for l in leakage_signals)
    verdict = "PASS" if any_signal else "INCONCLUSIVE"
    overall = {
        "experiment": SCRIPT_NAME,
        "recommendation": 9,
        "n_seeds": len(seeds),
        "n_jobs": n_jobs,
        "variant_summaries": variant_summaries,
        "leakage_signals": leakage_signals,
        "acceptance_verdict": verdict,
        "elapsed_sec": time.time() - t_start,
    }
    print(f"\nE8 acceptance: leakage_signal={any_signal} → {verdict}")
    log_lines.append(f"\nE8 acceptance: leakage_signal={any_signal} → {verdict}")
    log_text = "\n".join(log_lines) + "\n"
    C.save_run(out_dir, results_df, overall, predictions, hps_df, log_text)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
