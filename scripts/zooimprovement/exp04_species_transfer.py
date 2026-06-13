#!/usr/bin/env python3
# E4 — primary: V4 (human_only) vs V5 (mixed) on a within-human test split;
#             secondary: V0–V3 cross-species stress tests.
"""
exp04_species_transfer.py — E4: Quantify the causal effect of mouse data on human prediction.

PRIMARY (the user's actual question):
    V4 (human_only)   — train+test on the human rows only (within-human CV).
                        V4 runs its own Optuna HP search on its ~65-row
                        human training set.
    V5 (mixed)        — train on (human train + ALL mouse); test on the same
                        human holdout.  V5 runs its OWN independent Optuna
                        HP search on its ~290-row training set (the same
                        `xgb_search_space`, the same `n_trials`, the same
                        inner-CV setup, the same `random_state` as V4 — but
                        a separate Optuna study).  The V4/V5 pairing is
                        preserved via the shared outer fold indices and the
                        shared test split, NOT via shared HPs.
    ΔF1 = F1(V5) − F1(V4) is the *paired, per-fold* causal estimate of how
    much mouse data helps human prediction.  A paired Wilcoxon test is
    reported on the per-fold ΔF1.

    The PRIMARY readout is the per-class breakdown
    (ΔF_LoF, ΔF_NnE, ΔF_GoF) = (F1_loss(V5) - F1_loss(V4),
                                F1_nne(V5)  - F1_nne(V4),
                                F1_gof(V5)  - F1_gof(V4))
    with a per-class 95 % t-CI and a per-class paired Wilcoxon p-value.
    The macro ΔF1 (mean over the three per-class Δs) is reported as a
    secondary aggregate for context only — the per-class breakdown is
    the test that is actually powered to detect a per-class effect, and
    is the user-facing headline of E4.

HISTORICAL NOTE (2026-06-13, two parts):
  (a) V5-HP-research fix: an earlier revision had V5 reuse V4's per-fold
      HPs (`best_params_v5 = best_params_v4`).  That was a conservative
      bug: it biased the comparison toward ΔF1 = 0 because V4's HPs were
      over-tuned to a 65-row human-only set.  The fix gives V5 its own
      HP search so the ΔF1 reflects the effect of mouse data at constant
      HP-search budget, not the effect of mouse data at fixed HPs.
  (b) Per-class readout is the primary: the headline result of E4 is the
      3-tuple (ΔF_LoF, ΔF_NnE, ΔF_GoF) with per-class 95 % t-CIs and
      per-class paired Wilcoxon p-values.  The macro ΔF1 is a secondary
      aggregate.  See README §3.4 "Acceptance criteria".

SECONDARY ("transferability context"):
    V0 (pooled)       — pooled StratifiedGroupKFold(position) on human+mouse.
    V1 (LOSO)         — leave-one-species-out, per-species nested CV.
    V2 (h_to_m)       — train on human, test on mouse (single split).
    V3 (m_to_h)       — train on mouse, test on human (single split).
    V0–V3 reproduce the original four cross-species interpretations of
    `--species-transfer` so that the V4/V5 answer can be cross-referenced
    against the four stress tests.

POWER & SEED BUDGET (2026-06-13):  Default 10 seeds (42–51) × 5 folds = 50
paired V4/V5 observations, ~80 % of the way to 80 % power for a +5 pp ΔF1
at α=0.05 given σ(ΔF1) ≈ 0.14.  Full 80 % power would need ~62
pairs (13 seeds); 10 is a pragmatic default.  E4 is the ONLY experiment
in the suite that uses 10 seeds by default; E1–E3, E5–E10 use 3 seeds
by default.  The user can override with `--seeds`.

Run:
    python scripts/zooimprovement/exp04_species_transfer.py
    python scripts/zooimprovement/exp04_species_transfer.py --quick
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
import math
import os
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import common as C


SCRIPT_NAME = "exp04_species_transfer"

# Primary: V4 (human_only baseline) and V5 (mixed: human train + all mouse).
PRIMARY_VARIANTS = [
    ("V4", "human_only", "Human-only baseline: train+test on human rows (within-human CV)."),
    ("V5", "mixed",      "Mixed: train on (human train + all mouse); test on the same human holdout."),
]

# Secondary: V0–V3 are the original cross-species stress tests, kept as
# "transferability context" (their one-line summaries are printed AFTER V4/V5).
SECONDARY_VARIANTS = [
    ("V0", "pooled", "Pooled: train+test on the union, StratifiedGroupKFold(position)."),
    ("V1", "loso",   "Leave-one-species-out: outer loop over species, per-species nested CV."),
    ("V2", "h_to_m", "train_human_test_mouse: single split, no inner CV."),
    ("V3", "m_to_h", "train_mouse_test_human: single split, no inner CV."),
]

# Long variant names used as the `variant` column in predictions.csv.
VARIANT_LONG = {
    "V0": "V0_pooled",
    "V1": "V1_loso",
    "V2": "V2_h2m",
    "V3": "V3_m2h",
    "V4": "V4_human_only",
    "V5": "V5_mixed",
}

# Canonical class names in (loss, nne, gof) order — also the order of the
# per_class_f1 list in compute_metrics.
CANONICAL_CLASS_NAMES = ("loss-of-function", "no-net-effect", "gain-of-function")


# =============================================================================
# HP search and fit helpers
# =============================================================================

def hp_search(X_tr: np.ndarray, y_tr: np.ndarray, n_inner: int, n_trials: int,
              seed: int, inner_metric: str, n_jobs: int = 1) -> tuple[dict, float]:
    """Run Optuna HP search on (X_tr, y_tr) with inner CV. Returns (best_params, elapsed_seconds).

    `y_tr` is in canonical {-1, 0, 1} form.  The Optuna study and the
    `xgb_inner_objective` (which it calls) handle the canonical -> XGB
    remap internally, so this helper does NOT touch label spaces.

    `n_jobs` is passed to `study.optimize(n_jobs=...)` and parallelises
    Optuna trials across processes.  `n_jobs=1` (sequential) is the
    safe default.
    """
    t0 = time.time()
    sampler = C.TPESampler(seed=seed)
    study = C.optuna.create_study(direction=C._direction_for(inner_metric), sampler=sampler)
    def _obj(trial):
        return C.xgb_inner_objective(
            trial, X_tr, y_tr,
            inner_folds=n_inner, seed=seed, inner_metric=inner_metric,
        )
    # `n_jobs` is a kwarg of `study.optimize`, NOT of `optuna.create_study`.
    study.optimize(_obj, n_trials=n_trials, n_jobs=n_jobs, show_progress_bar=False)
    return study.best_params, time.time() - t0


def fit_and_predict(best_params: dict, X_tr: np.ndarray, y_tr: np.ndarray,
                    X_te: np.ndarray, seed: int) -> tuple[object, np.ndarray, np.ndarray, float, float]:
    """Fit XGBoost on (X_tr, y_tr) with early stopping, predict on X_te.

    Returns (model, y_pred_canonical, y_proba, train_seconds, predict_seconds).
    All labels are in canonical {-1, 0, 1} form.
    """
    from sklearn.model_selection import train_test_split

    t0 = time.time()
    y_tr_xgb = C.encode_labels(y_tr)
    # 80/20 early-stopping split on the training set (canonical -> XGB).
    X_es_tr, X_es_val, y_es_tr_xgb, y_es_val_xgb = train_test_split(
        X_tr, y_tr_xgb,
        test_size=0.2,
        stratify=y_tr_xgb,
        random_state=seed,
    )
    model = C.make_xgb_classifier(best_params, seed=seed)
    model.fit(X_es_tr, y_es_tr_xgb, eval_set=[(X_es_val, y_es_val_xgb)], verbose=False)
    train_seconds = time.time() - t0

    t1 = time.time()
    y_pred_xgb = model.predict(X_te)
    y_proba = model.predict_proba(X_te)
    predict_seconds = time.time() - t1

    y_pred_canonical = C.decode_xgb_predictions(y_pred_xgb)
    return model, y_pred_canonical, y_proba, train_seconds, predict_seconds


# =============================================================================
# Primary: V4 (human_only) vs V5 (mixed) on a within-human test split
# =============================================================================

def run_v4_v5_primary(df: pd.DataFrame, X: np.ndarray, y: np.ndarray,
                      n_outer: int, n_inner: int, n_trials: int, seeds: list,
                      inner_metric: str, n_jobs: int = 1) -> tuple[list, list, list]:
    """Run V4 and V5 as paired variants on the same within-human outer split.

    For each (seed, fold):
        V4: train on human[tr_idx], test on human[te_idx].
            V4 runs its OWN Optuna HP search on (human[tr_idx], human[tr_idx]).
        V5: train on (human[tr_idx] + all mouse), test on human[te_idx].
            V5 runs its OWN Optuna HP search on the augmented training set
            (same xgb_search_space, same n_trials, same n_inner, same
            random_state as V4 — but a separate Optuna study on a different
            training set).  The V4/V5 pairing is preserved via the shared
            outer fold indices and the shared test split, NOT via shared HPs.

    The hps_rows output has TWO rows per (seed, fold) under the V4/V5
    primary: one for V4 (its own HPs and HP-search time) and one for V5
    (its own HPs and HP-search time).  V5's best_params_json MAY differ
    from V4's because the two Optuna studies are run on different
    training sets (65 rows vs ~290 rows).

    Returns (results_rows, predictions_rows, hps_rows) as lists of dicts.
    """
    species_arr = df["species"].astype(str).str.lower().str.strip().values
    human_mask = species_arr == "human"
    mouse_mask = species_arr == "mouse"

    X_human, y_human = X[human_mask], y[human_mask]
    X_mouse, y_mouse = X[mouse_mask], y[mouse_mask]
    df_human = df[human_mask].reset_index(drop=True)

    # Row indices in the full df for human rows (used to populate
    # `row_index_in_full_df` in the predictions table).
    human_full_indices = np.where(human_mask)[0]

    if len(X_mouse) == 0:
        print("  WARNING: no mouse rows in the dataset; V5 ≡ V4 (ΔF1 == 0).")

    results_rows: list[dict] = []
    predictions_rows: list[dict] = []
    hps_rows: list[dict] = []

    for seed in seeds:
        # V4 outer split is computed ONLY on the human rows. V5 reuses the
        # exact same split (same StratifiedGroupKFold(n_splits, random_state)).
        groups_human = C.make_position_group_key(df_human)
        outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=seed)

        for fold_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X_human, y_human, groups_human)):
            seed_fold_seed = seed + fold_idx * 100
            print(f"  V4/V5 seed={seed} fold={fold_idx} | "
                  f"n_human_train={len(tr_idx)} n_human_test={len(te_idx)} n_mouse={len(X_mouse)}")

            # ---- V4: human_only ----
            X_v4_tr = X_human[tr_idx]
            y_v4_tr = y_human[tr_idx]
            X_v4_te = X_human[te_idx]
            y_v4_te = y_human[te_idx]

            best_params, hp_seconds = hp_search(
                X_v4_tr, y_v4_tr, n_inner, n_trials, seed_fold_seed, inner_metric,
                n_jobs=n_jobs,
            )
            _, y_pred_v4, y_proba_v4, v4_train_sec, v4_pred_sec = fit_and_predict(
                best_params, X_v4_tr, y_v4_tr, X_v4_te, seed_fold_seed,
            )
            m_v4 = C.compute_metrics(y_v4_te, y_pred_v4, y_proba_v4)

            # ---- V5: mixed (human train + all mouse) — runs its OWN HP search ----
            if len(X_mouse) > 0:
                X_v5_tr = np.vstack([X_v4_tr, X_mouse])
                y_v5_tr = np.concatenate([y_v4_tr, y_mouse])
            else:
                X_v5_tr, y_v5_tr = X_v4_tr, y_v4_tr
            X_v5_te, y_v5_te = X_v4_te, y_v4_te  # same test set as V4 (pairing)

            # V5 runs its own independent Optuna HP search on the augmented
            # training set.  Same xgb_search_space / n_trials / n_inner /
            # inner_metric / random_state as V4 -- but a separate study on a
            # different training set, so the resulting best_params WILL (in
            # general) differ from V4's.  This is the fix for the V5-HP-research
            # bug: previously V5 reused V4's HPs, which is a conservative bias
            # because V4's HPs are over-tuned to a 65-row human-only set.
            best_params_v5, hp_seconds_v5 = hp_search(
                X_v5_tr, y_v5_tr, n_inner, n_trials, seed_fold_seed, inner_metric,
                n_jobs=n_jobs,
            )
            _, y_pred_v5, y_proba_v5, v5_train_sec, v5_pred_sec = fit_and_predict(
                best_params_v5, X_v5_tr, y_v5_tr, X_v5_te, seed_fold_seed,
            )
            m_v5 = C.compute_metrics(y_v5_te, y_pred_v5, y_proba_v5)

            # ---- per-fold ΔF1 (on the SAME human test split) ----
            # Keys MUST be in canonical (loss, nne, gof) order.
            delta_f1 = m_v5["macro_f1"] - m_v4["macro_f1"]
            delta_f1_per_class_f = {
                "loss":  m_v5["per_class_f1"][0] - m_v4["per_class_f1"][0],
                "nne":   m_v5["per_class_f1"][1] - m_v4["per_class_f1"][1],
                "gof":   m_v5["per_class_f1"][2] - m_v4["per_class_f1"][2],
            }

            # ---- V4 results row ----
            results_rows.append({
                "variant": "V4",
                "seed": seed,
                "fold": fold_idx,
                "held_out_species": "",
                "n_train": int(len(y_v4_tr)),
                "n_test": int(len(y_v4_te)),
                "macro_f1": m_v4["macro_f1"],
                "accuracy": m_v4["accuracy"],
                "balanced_acc": m_v4["balanced_accuracy"],
                "f1_loss": m_v4["per_class_f1"][0],
                "f1_nne": m_v4["per_class_f1"][1],
                "f1_gof": m_v4["per_class_f1"][2],
                "delta_f1_vs_v4": 0.0,  # V4 is the baseline; ΔF1 ≡ 0
                "delta_f1_loss": 0.0,  # V4 is the baseline; per-class ΔF1 ≡ 0
                "delta_f1_nne":  0.0,
                "delta_f1_gof":  0.0,
                "best_params_json": json.dumps(best_params, default=str),
                "hp_search_seconds": hp_seconds,
                "train_seconds": v4_train_sec,
                "predict_seconds": v4_pred_sec,
            })

            # ---- V5 results row ----
            # V5's best_params_json and hp_search_seconds reflect V5's OWN
            # Optuna study (which searched the augmented 290-row training set),
            # not V4's.  This is the V5-HP-research fix: previously V5's
            # `best_params_json` was a copy of V4's and `hp_search_seconds`
            # was hard-coded to 0.0.
            results_rows.append({
                "variant": "V5",
                "seed": seed,
                "fold": fold_idx,
                "held_out_species": "",
                "n_train": int(len(y_v5_tr)),
                "n_test": int(len(y_v5_te)),
                "macro_f1": m_v5["macro_f1"],
                "accuracy": m_v5["accuracy"],
                "balanced_acc": m_v5["balanced_accuracy"],
                "f1_loss": m_v5["per_class_f1"][0],
                "f1_nne": m_v5["per_class_f1"][1],
                "f1_gof": m_v5["per_class_f1"][2],
                "delta_f1_vs_v4": delta_f1,
                "delta_f1_loss": delta_f1_per_class_f["loss"],
                "delta_f1_nne":  delta_f1_per_class_f["nne"],
                "delta_f1_gof":  delta_f1_per_class_f["gof"],
                "best_params_json": json.dumps(best_params_v5, default=str),
                "hp_search_seconds": hp_seconds_v5,
                "train_seconds": v5_train_sec,
                "predict_seconds": v5_pred_sec,
            })

            # ---- V4/V5 HP rows (two independent rows per (seed, fold)) ----
            # V4's row records V4's own HPs and HP-search time; V5's row
            # records V5's own.  The two rows are paired by (seed, fold) but
            # the best_params_json values MAY differ because the two Optuna
            # studies searched different training sets.
            hps_rows.append({
                "variant": "V4",
                "seed": seed,
                "fold": fold_idx,
                "best_params_json": json.dumps(best_params, default=str),
                "hp_search_seconds": hp_seconds,
            })
            hps_rows.append({
                "variant": "V5",
                "seed": seed,
                "fold": fold_idx,
                "best_params_json": json.dumps(best_params_v5, default=str),
                "hp_search_seconds": hp_seconds_v5,
            })

            # ---- V4/V5 prediction rows (same test set) ----
            v4_test_full_indices = human_full_indices[te_idx]
            for i, full_idx in enumerate(v4_test_full_indices):
                predictions_rows.append({
                    "variant": VARIANT_LONG["V4"],
                    "seed": seed,
                    "fold": fold_idx,
                    "row_index_in_full_df": int(full_idx),
                    "y_true_canonical": int(y_v4_te[i]),
                    "y_pred_canonical": int(y_pred_v4[i]),
                    "y_proba_loss": float(y_proba_v4[i, 0]),
                    "y_proba_nne":  float(y_proba_v4[i, 1]),
                    "y_proba_gof":  float(y_proba_v4[i, 2]),
                    "in_v4_test_split": True,  # these ARE the V4 test rows
                })
                predictions_rows.append({
                    "variant": VARIANT_LONG["V5"],
                    "seed": seed,
                    "fold": fold_idx,
                    "row_index_in_full_df": int(full_idx),
                    "y_true_canonical": int(y_v5_te[i]),
                    "y_pred_canonical": int(y_pred_v5[i]),
                    "y_proba_loss": float(y_proba_v5[i, 0]),
                    "y_proba_nne":  float(y_proba_v5[i, 1]),
                    "y_proba_gof":  float(y_proba_v5[i, 2]),
                    "in_v4_test_split": True,  # these ARE the V4 test rows
                })

    return results_rows, predictions_rows, hps_rows


# =============================================================================
# Secondary: V0 (pooled), V1 (LOSO), V2/V3 (single-split) — "transferability context"
# =============================================================================

def _build_results_row(variant: str, seed: int, fold: int, held_out_species: str,
                       y_tr, y_te, m: dict, best_params: dict,
                       hp_seconds: float, train_sec: float, pred_sec: float,
                       delta_f1_vs_v4: float = 0.0) -> dict:
    """Build a single results-row dict for the V0–V3 secondary path."""
    return {
        "variant": variant,
        "seed": seed,
        "fold": fold,
        "held_out_species": held_out_species,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "macro_f1": m["macro_f1"],
        "accuracy": m["accuracy"],
        "balanced_acc": m["balanced_accuracy"],
        "f1_loss": m["per_class_f1"][0],
        "f1_nne": m["per_class_f1"][1],
        "f1_gof": m["per_class_f1"][2],
        "delta_f1_vs_v4": delta_f1_vs_v4,
        "best_params_json": json.dumps(best_params, default=str),
        "hp_search_seconds": hp_seconds,
        "train_seconds": train_sec,
        "predict_seconds": pred_sec,
    }


def _build_hps_row(variant: str, seed: int, fold: int, best_params: dict, hp_seconds: float) -> dict:
    return {
        "variant": variant,
        "seed": seed,
        "fold": fold,
        "best_params_json": json.dumps(best_params, default=str),
        "hp_search_seconds": hp_seconds,
    }


def _build_prediction_rows(variant: str, seed: int, fold: int, full_indices: np.ndarray,
                            y_te: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray,
                            species_arr: np.ndarray) -> list[dict]:
    """Build per-row prediction dicts for any variant.

    `in_v4_test_split` is True iff this row is human — because the V4 outer
    test split for that seed covers ALL human rows (every human row is in
    exactly one V4 test fold for that seed).
    """
    rows = []
    for i, full_idx in enumerate(full_indices):
        rows.append({
            "variant": VARIANT_LONG[variant],
            "seed": seed,
            "fold": fold,
            "row_index_in_full_df": int(full_idx),
            "y_true_canonical": int(y_te[i]),
            "y_pred_canonical": int(y_pred[i]),
            "y_proba_loss": float(y_proba[i, 0]),
            "y_proba_nne":  float(y_proba[i, 1]),
            "y_proba_gof":  float(y_proba[i, 2]),
            "in_v4_test_split": bool(species_arr[full_idx] == "human"),
        })
    return rows


def run_v0_pooled(df: pd.DataFrame, X: np.ndarray, y: np.ndarray,
                  n_outer: int, n_inner: int, n_trials: int, seeds: list,
                  inner_metric: str, n_jobs: int = 1) -> tuple[list, list, list]:
    """V0 (secondary): pooled, StratifiedGroupKFold by position."""
    groups = C.make_position_group_key(df)
    species_arr = df["species"].astype(str).str.lower().str.strip().values

    results_rows: list[dict] = []
    predictions_rows: list[dict] = []
    hps_rows: list[dict] = []

    for seed in seeds:
        outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=seed)
        for fold_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y, groups)):
            seed_fold_seed = seed + fold_idx * 100
            X_tr, y_tr = X[tr_idx], y[tr_idx]
            X_te, y_te = X[te_idx], y[te_idx]

            best_params, hp_seconds = hp_search(X_tr, y_tr, n_inner, n_trials, seed_fold_seed, inner_metric,
                                                n_jobs=n_jobs)
            _, y_pred, y_proba, train_sec, pred_sec = fit_and_predict(
                best_params, X_tr, y_tr, X_te, seed_fold_seed,
            )
            m = C.compute_metrics(y_te, y_pred, y_proba)

            results_rows.append(_build_results_row(
                "V0", seed, fold_idx, "", y_tr, y_te, m, best_params,
                hp_seconds, train_sec, pred_sec,
            ))
            hps_rows.append(_build_hps_row("V0", seed, fold_idx, best_params, hp_seconds))
            predictions_rows.extend(_build_prediction_rows(
                "V0", seed, fold_idx, te_idx, y_te, y_pred, y_proba, species_arr,
            ))

    return results_rows, predictions_rows, hps_rows


def run_v1_loso(df: pd.DataFrame, X: np.ndarray, y: np.ndarray,
                n_outer: int, n_inner: int, n_trials: int, seeds: list,
                inner_metric: str, n_jobs: int = 1) -> tuple[list, list, list]:
    """V1 (secondary): leave-one-species-out with per-species nested CV."""
    species_arr = df["species"].astype(str).str.lower().str.strip().values

    results_rows: list[dict] = []
    predictions_rows: list[dict] = []
    hps_rows: list[dict] = []

    for seed in seeds:
        species_list = sorted(set(species_arr))
        for held_out in species_list:
            test_mask = species_arr == held_out
            train_mask = ~test_mask
            X_te, y_te = X[test_mask], y[test_mask]
            X_tr_all, y_tr_all = X[train_mask], y[train_mask]
            df_tr = df[train_mask].reset_index(drop=True)
            groups_tr = C.make_position_group_key(df_tr)
            te_full_indices = np.where(test_mask)[0]

            outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=seed)
            for fold_idx, (tr_idx, _te_idx_unused) in enumerate(outer_cv.split(X_tr_all, y_tr_all, groups_tr)):
                seed_fold_seed = seed + fold_idx * 100
                X_tr, y_tr = X_tr_all[tr_idx], y_tr_all[tr_idx]
                # Test set is always the held-out species.
                best_params, hp_seconds = hp_search(X_tr, y_tr, n_inner, n_trials, seed_fold_seed, inner_metric,
                                                    n_jobs=n_jobs)
                _, y_pred, y_proba, train_sec, pred_sec = fit_and_predict(
                    best_params, X_tr, y_tr, X_te, seed_fold_seed,
                )
                m = C.compute_metrics(y_te, y_pred, y_proba)

                results_rows.append(_build_results_row(
                    "V1", seed, fold_idx, held_out, y_tr, y_te, m, best_params,
                    hp_seconds, train_sec, pred_sec,
                ))
                hps_rows.append(_build_hps_row("V1", seed, fold_idx, best_params, hp_seconds))
                # For V1, every prediction is on the held-out species; in_v4_test_split
                # is True iff the held-out species is human.
                predictions_rows.extend([
                    {
                        "variant": VARIANT_LONG["V1"],
                        "seed": seed,
                        "fold": fold_idx,
                        "row_index_in_full_df": int(full_idx),
                        "y_true_canonical": int(y_te[i]),
                        "y_pred_canonical": int(y_pred[i]),
                        "y_proba_loss": float(y_proba[i, 0]),
                        "y_proba_nne":  float(y_proba[i, 1]),
                        "y_proba_gof":  float(y_proba[i, 2]),
                        "in_v4_test_split": bool(held_out == "human"),
                    }
                    for i, full_idx in enumerate(te_full_indices)
                ])

    return results_rows, predictions_rows, hps_rows


def run_v2_v3_single_split(df: pd.DataFrame, X: np.ndarray, y: np.ndarray,
                            train_species: str, test_species: str,
                            n_inner: int, n_trials: int, seeds: list,
                            inner_metric: str, n_jobs: int = 1) -> tuple[list, list, list, str]:
    """V2 (h_to_m) or V3 (m_to_h) (secondary): single split, no outer CV.

    The HP search uses inner CV on the full training set, then we refit on
    the full training set with early stopping and predict on the held-out
    species.
    """
    species_arr = df["species"].astype(str).str.lower().str.strip().values
    train_mask = species_arr == train_species
    test_mask = species_arr == test_species
    X_tr, y_tr = X[train_mask], y[train_mask]
    X_te, y_te = X[test_mask], y[test_mask]
    te_full_indices = np.where(test_mask)[0]

    variant = "V2" if test_species == "mouse" else "V3"

    results_rows: list[dict] = []
    predictions_rows: list[dict] = []
    hps_rows: list[dict] = []

    for seed in seeds:
        # HP search on the full training set (with inner CV).
        best_params, hp_seconds = hp_search(X_tr, y_tr, n_inner, n_trials, seed, inner_metric,
                                            n_jobs=n_jobs)
        # Refit on the full training set, then predict on the held-out species.
        _, y_pred, y_proba, train_sec, pred_sec = fit_and_predict(
            best_params, X_tr, y_tr, X_te, seed,
        )
        m = C.compute_metrics(y_te, y_pred, y_proba)

        results_rows.append(_build_results_row(
            variant, seed, 0, "", y_tr, y_te, m, best_params,
            hp_seconds, train_sec, pred_sec,
        ))
        hps_rows.append(_build_hps_row(variant, seed, 0, best_params, hp_seconds))
        predictions_rows.extend(_build_prediction_rows(
            variant, seed, 0, te_full_indices, y_te, y_pred, y_proba, species_arr,
        ))

    return results_rows, predictions_rows, hps_rows, variant


# =============================================================================
# Aggregation: mean, std, 95 % CI, Wilcoxon
# =============================================================================

def _mean_std_ci(values: list, ci_level: float = 0.95) -> dict:
    """Compute mean, std, and 95 % CI from a list of values.

    Uses a t-distribution critical value when n > 1; falls back to the
    normal approximation (1.96) if scipy is unavailable.
    """
    arr = np.asarray(values, dtype=float)
    n = int(len(arr))
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"),
                "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    mean = float(np.mean(arr))
    if n == 1:
        return {"mean": mean, "std": 0.0, "ci_lo": mean, "ci_hi": mean, "n": 1}
    std = float(np.std(arr, ddof=1))
    try:
        from scipy.stats import t as t_dist
        t_crit = float(t_dist.ppf(1 - (1 - ci_level) / 2, df=n - 1))
    except Exception:
        t_crit = 1.96  # normal approx
    half = t_crit * std / math.sqrt(n)
    return {"mean": mean, "std": std, "ci_lo": mean - half, "ci_hi": mean + half, "n": n}


def _per_class_summary(per_class_lists: list, ci_level: float = 0.95) -> dict:
    """Aggregate a list of per-class-F1 vectors (one per fold) into mean/std/CI per class.

    `per_class_lists` is a list of length-N arrays of shape (3,) (loss, nne, gof).
    """
    if not per_class_lists:
        return {"mean": [float("nan")] * 3, "std": [float("nan")] * 3, "n": 0}
    arr = np.asarray(per_class_lists, dtype=float)  # shape (n, 3)
    n = int(arr.shape[0])
    means = [float(np.mean(arr[:, i])) for i in range(3)]
    if n == 1:
        return {"mean": means, "std": [0.0, 0.0, 0.0], "n": 1}
    stds = [float(np.std(arr[:, i], ddof=1)) for i in range(3)]
    try:
        from scipy.stats import t as t_dist
        t_crit = float(t_dist.ppf(1 - (1 - ci_level) / 2, df=n - 1))
    except Exception:
        t_crit = 1.96
    ci_lo = [means[i] - t_crit * stds[i] / math.sqrt(n) for i in range(3)]
    ci_hi = [means[i] + t_crit * stds[i] / math.sqrt(n) for i in range(3)]
    return {
        "mean": means,
        "std": stds,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "n": n,
    }


def _wilcoxon_paired(v4_f1: list, v5_f1: list) -> dict:
    """Paired Wilcoxon test of V5 macro-F1 vs V4 macro-F1.

    Uses `scipy.stats.wilcoxon` with `zero_method="wilcox"`.  Returns the
    two-sided p-value and an effect size r = Z / sqrt(N).
    """
    from scipy.stats import wilcoxon
    n_pairs = min(len(v4_f1), len(v5_f1))
    if n_pairs < 2:
        return {"p_value": float("nan"), "effect_size_r": float("nan"), "n_pairs": n_pairs}
    try:
        result = wilcoxon(v5_f1[:n_pairs], v4_f1[:n_pairs],
                          zero_method="wilcox", alternative="two-sided")
    except ValueError:
        # All differences are zero — degenerate case.
        return {"p_value": float("nan"), "effect_size_r": 0.0, "n_pairs": n_pairs}
    p_value = float(result.pvalue)
    # Newer scipy exposes `zstatistic`; older versions don't.
    z = getattr(result, "zstatistic", None)
    if z is None:
        z = getattr(result, "z_statistic", None)
    try:
        z_val = float(z) if z is not None else float("nan")
    except (TypeError, ValueError):
        z_val = float("nan")
    r = z_val / math.sqrt(n_pairs) if not math.isnan(z_val) else float("nan")
    return {"p_value": p_value, "effect_size_r": r, "n_pairs": n_pairs}


def _wilcoxon_paired_per_class(v4_per_class_folds: list, v5_per_class_folds: list) -> dict:
    """Per-class paired Wilcoxon test of V5 per-class-F1 vs V4 per-class-F1.

    `v4_per_class_folds` and `v5_per_class_folds` are lists of per-fold
    per-class-F1 vectors of length n_pairs, each of shape (3,) in
    canonical (loss, nne, gof) order.  Returns a dict with one
    ``p_value`` per class (in the same (loss, nne, gof) order) and a
    ``n_pairs`` count.

    Independent of ``_wilcoxon_paired`` (the macro Wilcoxon): the per-class
    Wilcoxon tests each class's directional effect separately, while the
    macro Wilcoxon tests the mean-of-classes effect.  Both can be reported.
    """
    n_pairs = min(len(v4_per_class_folds), len(v5_per_class_folds))
    if n_pairs < 2:
        nan = float("nan")
        return {"loss": nan, "nne": nan, "gof": nan, "n_pairs": n_pairs}
    try:
        from scipy.stats import wilcoxon
    except Exception:
        nan = float("nan")
        return {"loss": nan, "nne": nan, "gof": nan, "n_pairs": n_pairs}

    pc_keys = ("loss", "nne", "gof")
    out: dict = {"n_pairs": n_pairs}
    for cls_idx, cls in enumerate(pc_keys):
        try:
            v4_col = [v[cls_idx] for v in v4_per_class_folds[:n_pairs]]
            v5_col = [v[cls_idx] for v in v5_per_class_folds[:n_pairs]]
            res = wilcoxon(v5_col, v4_col,
                           zero_method="wilcox", alternative="two-sided")
            out[cls] = float(res.pvalue)
        except ValueError:
            out[cls] = float("nan")
    return out


# =============================================================================
# Figures
# =============================================================================

def _try_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception as e:
        print(f"  WARNING: matplotlib unavailable; skipping figures ({e})")
        return None


def plot_delta_f1_per_fold(delta_f1_per_fold: list, out_path: Path) -> bool:
    """Bar chart of per-fold ΔF1 = F1(V5) − F1(V4) with 95 % CI; positive in green, negative in red."""
    plt = _try_matplotlib()
    if plt is None or len(delta_f1_per_fold) == 0:
        return False
    n = len(delta_f1_per_fold)
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["#2ca02c" if d >= 0 else "#d62728" for d in delta_f1_per_fold]
    ax.bar(range(n), delta_f1_per_fold, color=colors, alpha=0.8, edgecolor="black", linewidth=0.6)
    ax.axhline(0.0, color="black", linewidth=0.6)
    arr = np.asarray(delta_f1_per_fold, dtype=float)
    if len(arr) > 1:
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1))
        try:
            from scipy.stats import t as t_dist
            t_crit = float(t_dist.ppf(0.975, df=len(arr) - 1))
        except Exception:
            t_crit = 1.96
        half = t_crit * std / math.sqrt(len(arr))
        ax.axhline(mean, color="#1f77b4", linestyle="--", alpha=0.6, label=f"mean ΔF1 = {mean:+.4f}")
        ax.axhspan(mean - half, mean + half, color="#1f77b4", alpha=0.12, label=f"95 % CI = [{mean-half:+.4f}, {mean+half:+.4f}]")
        ax.legend(loc="best")
    ax.set_xlabel("Fold index")
    ax.set_ylabel("ΔF1 (V5 mixed − V4 human_only)")
    ax.set_title("E4 — per-fold ΔF1: causal effect of adding mouse data to training")
    ax.set_xticks(range(n))
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def plot_v4_vs_v5_per_class(v4_per_class: np.ndarray, v5_per_class: np.ndarray,
                            v4_std: np.ndarray, v5_std: np.ndarray,
                            out_path: Path) -> bool:
    """Grouped bar chart of per-class F1 (loss/nne/gof) for V4 and V5 with error bars."""
    plt = _try_matplotlib()
    if plt is None or len(v4_per_class) == 0:
        return False
    classes = list(CANONICAL_CLASS_NAMES)
    n_classes = len(classes)
    x = np.arange(n_classes)
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - width / 2, v4_per_class, width, yerr=v4_std, capsize=5,
           label="V4 (human_only)", color="#1f77b4", alpha=0.85)
    ax.bar(x + width / 2, v5_per_class, width, yerr=v5_std, capsize=5,
           label="V5 (mixed)",      color="#ff7f0e", alpha=0.85)
    ax.set_ylabel("Per-class F1 (mean ± std across folds)")
    ax.set_title("E4 — per-class F1: V4 (human_only) vs V5 (mixed)")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=0)
    ax.legend(loc="best")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def plot_delta_f1_per_class(delta_pc_means: dict, delta_pc_cis: dict,
                            delta_pc_per_fold: dict, out_path) -> bool:
    """Two-subplot per-class figure: left = mean dF1 with 95 % t-CI,
    right = per-fold dF1 stacked by class.

    Inputs are dicts keyed by "loss", "nne", "gof":
        delta_pc_means    : {"loss": float, "nne": float, "gof": float}
        delta_pc_cis      : {"loss": (ci_lo, ci_hi), "nne": ..., "gof": ...}
        delta_pc_per_fold : {"loss": [list of per-fold dF1s], "nne": [...], "gof": [...]}

    The left subplot is a grouped bar chart with 95 % CI error bars and a
    grey zero line, in (loss, nne, gof) order.  The right subplot is a
    per-fold bar chart with bars colour-coded by class (15 stacked bars
    in --quick mode, 50 in the default 10-seed mode) so the per-class
    distribution is visible.
    """
    plt = _try_matplotlib()
    if plt is None:
        return False
    pc_keys = ("loss", "nne", "gof")
    pc_colors = {"loss": "#1f77b4", "nne": "#2ca02c", "gof": "#d62728"}
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12, 4.5),
                                     gridspec_kw={"width_ratios": [1, 2]})
    # ---- Left: mean dF1 with 95 % t-CI error bars ----
    means = [delta_pc_means[k] for k in pc_keys]
    ci_lo = [delta_pc_cis[k][0] for k in pc_keys]
    ci_hi = [delta_pc_cis[k][1] for k in pc_keys]
    err_lo = [m - lo for m, lo in zip(means, ci_lo)]
    err_hi = [hi - m for m, hi in zip(means, ci_hi)]
    x = np.arange(len(pc_keys))
    ax_l.bar(x, means, yerr=[err_lo, err_hi], capsize=6,
             color=[pc_colors[k] for k in pc_keys],
             edgecolor="black", linewidth=0.6, alpha=0.85)
    ax_l.axhline(0.0, color="grey", linestyle="--", linewidth=1.0)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(list(pc_keys))
    ax_l.set_ylabel("dF1 (V5 mixed - V4 human_only) -- per-class mean +/- 95 % t-CI")
    ax_l.set_title("E4 -- per-class dF1 (primary readout)")
    ax_l.grid(axis="y", alpha=0.3)
    # Annotate each bar with the mean
    for i, m in enumerate(means):
        ax_l.text(i, m, f"{m:+.3f}", ha="center",
                  va="bottom" if m >= 0 else "top", fontsize=9)
    # ---- Right: per-fold dF1 stacked by class ----
    # Build a (n_folds,) bar per class.  Fold ordering is by seed, fold.
    n_folds = max(len(delta_pc_per_fold[k]) for k in pc_keys)
    idx = np.arange(n_folds)
    bar_width = 0.25
    for cls_idx, k in enumerate(pc_keys):
        vals = list(delta_pc_per_fold[k])
        # pad/truncate to n_folds for safety
        if len(vals) < n_folds:
            vals = vals + [float("nan")] * (n_folds - len(vals))
        ax_r.bar(idx + (cls_idx - 1) * bar_width, vals, bar_width,
                 color=pc_colors[k], alpha=0.85, edgecolor="black",
                 linewidth=0.4, label=k)
    ax_r.axhline(0.0, color="grey", linestyle="--", linewidth=1.0)
    ax_r.set_xlabel("Fold index (sorted by seed, fold)")
    ax_r.set_ylabel("Per-fold dF1 per class")
    ax_r.set_title("E4 -- per-fold dF1 per class")
    ax_r.legend(loc="best", fontsize=8)
    ax_r.grid(axis="y", alpha=0.3)
    fig.suptitle("E4 -- per-class dF1 (V5 mixed - V4 human_only) -- primary readout",
                 fontsize=10, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


# =============================================================================
# Build the summary.json
# =============================================================================

def _build_summary(results_df: pd.DataFrame, n_folds: int, n_seeds: int,
                   wilcoxon: dict, wilcoxon_per_class: dict,
                   delta_v5_minus_v4_per_class: dict) -> dict:
    """Build the top-level summary dict (v4/v5 + deltas + V0–V3 secondary + wilcoxon).

    The new per-class blocks are:
      - ``delta_v5_minus_v4_per_class``: per-class (loss/nne/gof) breakdown
        of the dF1, each with mean, std, ci_lo, ci_hi, n_pairs (a t-CI
        is computed per class, independent of the macro dF1 CI).
      - ``wilcoxon_per_class_p``: per-class paired Wilcoxon p-value,
        independent of the macro Wilcoxon.
    """
    def _variant_summary(v: str) -> dict:
        sub = results_df[results_df["variant"] == v]
        if sub.empty:
            return {"mean": float("nan"), "std": float("nan"),
                    "ci_lo": float("nan"), "ci_hi": float("nan"),
                    "per_class_f1_mean": [float("nan")] * 3, "n": 0}
        macro = _mean_std_ci(sub["macro_f1"].tolist())
        per_class = _per_class_summary(
            sub[["f1_loss", "f1_nne", "f1_gof"]].values.tolist()
        )
        return {
            "mean": macro["mean"],
            "std": macro["std"],
            "ci_lo": macro["ci_lo"],
            "ci_hi": macro["ci_hi"],
            "per_class_f1_mean": per_class["mean"],
            "per_class_f1_std":  per_class["std"],
            "n": macro["n"],
        }

    # ΔF1 = V5 − V4 (per fold). Aggregate to mean / std / CI.
    v4 = results_df[results_df["variant"] == "V4"].sort_values(["seed", "fold"])
    v5 = results_df[results_df["variant"] == "V5"].sort_values(["seed", "fold"])
    if not v4.empty and not v5.empty:
        delta = (v5["macro_f1"].values - v4["macro_f1"].values).tolist()
        delta_summary = _mean_std_ci(delta)
        delta_per_class = _per_class_summary(
            (v5[["f1_loss", "f1_nne", "f1_gof"]].values -
             v4[["f1_loss", "f1_nne", "f1_gof"]].values).tolist()
        )
        delta_dict = {
            "mean": delta_summary["mean"],
            "std": delta_summary["std"],
            "ci_lo": delta_summary["ci_lo"],
            "ci_hi": delta_summary["ci_hi"],
            "per_class_f1_mean_delta": delta_per_class["mean"],
            "per_class_f1_std_delta":  delta_per_class["std"],
            "n": delta_summary["n"],
        }
    else:
        delta_dict = {
            "mean": float("nan"), "std": float("nan"),
            "ci_lo": float("nan"), "ci_hi": float("nan"),
            "per_class_f1_mean_delta": [float("nan")] * 3,
            "n": 0,
        }

    # HP-search total wall-clock per variant (sum across folds).  After the
    # V5-HP-research fix, v5_hp_search_total_seconds is strictly > 0; before
    # the fix it was always 0.0 (V5 reused V4's HPs).
    def _hp_total(v: str) -> float:
        sub = results_df[results_df["variant"] == v]
        if sub.empty or "hp_search_seconds" not in sub.columns:
            return 0.0
        return float(sub["hp_search_seconds"].sum())

    return {
        "experiment": SCRIPT_NAME,
        "primary_question": "Does adding mouse data to training help human prediction?",
        "primary_variants": ["V4_human_only", "V5_mixed"],
        "secondary_variants": ["V0_pooled", "V1_loso", "V2_h2m", "V3_m2h"],
        "v4_human_only":   _variant_summary("V4"),
        "v5_mixed":        _variant_summary("V5"),
        "delta_v5_minus_v4": delta_dict,
        "v0_pooled": _variant_summary("V0"),
        "v1_loso":   _variant_summary("V1"),
        "v2_h2m":    _variant_summary("V2"),
        "v3_m2h":    _variant_summary("V3"),
        "v4_hp_search_total_seconds": _hp_total("V4"),
        "v5_hp_search_total_seconds": _hp_total("V5"),
        "wilcoxon_p": wilcoxon.get("p_value", float("nan")),
        "wilcoxon_effect_size_r": wilcoxon.get("effect_size_r", float("nan")),
        "wilcoxon_n_pairs": wilcoxon.get("n_pairs", 0),
        # ---- per-class breakdown (PRIMARY readout, 2026-06-13) ----
        "delta_v5_minus_v4_per_class": delta_v5_minus_v4_per_class,
        "wilcoxon_per_class_p": wilcoxon_per_class,
        "n_folds": int(n_folds),
        "n_seeds": int(n_seeds),
    }


# =============================================================================
# Acceptance verdict for the V4/V5 primary comparison
# =============================================================================

def _verdict(summary: dict) -> str:
    """Pass / inconclusive / fail per the spec.

    - Pass:  95 % CI of ΔF1 excludes 0 AND Wilcoxon p < 0.05 AND per-class F1
             on the LoF minority is higher in V5.
    - Fail:  ΔF1 is significantly negative (CI excludes 0 with mean < 0).
    - Inconclusive:  everything else.
    """
    delta = summary["delta_v5_minus_v4"]
    wilcoxon_p = summary["wilcoxon_p"]
    v4 = summary["v4_human_only"]["per_class_f1_mean"]
    v5 = summary["v5_mixed"]["per_class_f1_mean"]
    if any(np.isnan(x) for x in (delta["mean"], delta["ci_lo"], delta["ci_hi"], wilcoxon_p)):
        return "INCONCLUSIVE"
    if delta["ci_hi"] < 0.0:
        return "FAIL: ΔF1 significantly negative (mouse data hurts)."
    if (delta["ci_lo"] > 0.0
            and wilcoxon_p < 0.05
            and len(v4) >= 1 and len(v5) >= 1
            and v5[0] >= v4[0]):  # LoF is index 0 in canonical (loss, nne, gof)
        return "PASS: ΔF1 > 0, Wilcoxon p < 0.05, LoF F1 non-decreasing in V5."
    return "INCONCLUSIVE"


# =============================================================================
# main()
# =============================================================================

def main() -> None:
    args = C.parse_common_args("E4 — Species-transfer semantics (Recommendation 4)")
    args = C.resolve_quick(args)
    # E4 override: bump default from 3 to 10 seeds (42-51).  This is the
    # ONLY experiment in the suite that uses 10 seeds by default; E1-E3,
    # E5-E10 keep the 3-seed default.  We detect the still-default value
    # by comparing args.seeds to the parse_common_args default ("42,43,44").
    # If the user explicitly passed --seeds on the command line, that takes
    # precedence; if --quick is in effect, resolve_quick already set seeds
    # to "42" and this override is a no-op.
    if args.seeds == "42,43,44" and not args.quick:
        args.seeds = "42,43,44,45,46,47,48,49,50,51"
    seeds = C.parse_seeds(args.seeds)
    # CLI flag wins; fall back to ZOO_N_JOBS env var; default 1 (sequential).
    n_jobs = args.n_jobs or int(os.environ.get("ZOO_N_JOBS", "1"))

    out_dir = C.default_out_dir(SCRIPT_NAME, args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    df = C.load_curated(cfg=C.CuratedFilterConfig(version=args.filter_version))
    X, y, _ = C.encode_combined(df)

    log_lines: list[str] = [
        "E4 — primary: V4 (human_only) vs V5 (mixed) on a within-human test split;",
        "     secondary: V0–V3 cross-species stress tests (transferability context).",
        f"data shape: X={X.shape} y={y.shape}",
        f"seeds: {seeds}  outer folds: {args.outer_folds}  inner folds: {args.inner_folds}  trials: {args.n_trials}",
        f"n_jobs (Optuna trials in parallel): {n_jobs}",
        f"species counts: {df['species'].value_counts().to_dict()}",
        "",
    ]
    print("\n".join(log_lines))

    # =========================================================================
    # PRIMARY: V4 and V5 — run first, reported first.
    # =========================================================================
    print("\n=== PRIMARY: V4 (human_only) vs V5 (mixed) — same outer split, both run their own HP search ===")
    log_lines.append("=== PRIMARY: V4 (human_only) vs V5 (mixed) — same outer split, both run their own HP search ===")
    v4_v5_results, v4_v5_preds, v4_v5_hps = run_v4_v5_primary(
        df, X, y, args.outer_folds, args.inner_folds, args.n_trials, seeds, "mlogloss",
        n_jobs=n_jobs,
    )

    # V4 and V5 one-line summaries
    v4_f1s = [r["macro_f1"] for r in v4_v5_results if r["variant"] == "V4"]
    v5_f1s = [r["macro_f1"] for r in v4_v5_results if r["variant"] == "V5"]
    v4_summary = _mean_std_ci(v4_f1s)
    v5_summary = _mean_std_ci(v5_f1s)
    delta_f1_per_fold = (np.asarray(v5_f1s) - np.asarray(v4_f1s)).tolist()
    delta_summary = _mean_std_ci(delta_f1_per_fold)
    wilcoxon = _wilcoxon_paired(v4_f1s, v5_f1s)
    # Total HP-search wall-clock per variant (sum across folds).  These are
    # also stored in summary.json as v4_hp_search_total_seconds and
    # v5_hp_search_total_seconds.  After the V5-HP-research fix, both totals
    # are > 0 (V5 runs its own Optuna study on its 290-row training set).
    v4_hp_total = float(sum(r["hp_search_seconds"] for r in v4_v5_results
                            if r["variant"] == "V4"))
    v5_hp_total = float(sum(r["hp_search_seconds"] for r in v4_v5_results
                            if r["variant"] == "V5"))

    line_v4 = (f"EXP04 | V4 human_only | mean_macro_f1={v4_summary['mean']:.4f} ± "
               f"{v4_summary['std']:.4f} | n_folds={v4_summary['n']} | "
               f"hp_search_total={v4_hp_total:.1f}s")
    line_v5 = (f"EXP04 | V5 mixed      | mean_macro_f1={v5_summary['mean']:.4f} ± "
               f"{v5_summary['std']:.4f} | n_folds={v5_summary['n']} | "
               f"hp_search_total={v5_hp_total:.1f}s")
    line_delta = (f"EXP04 | DELTA V5-V4   | mean_delta={delta_summary['mean']:+.4f} ± "
                  f"{delta_summary['std']:.4f} | paired_wilcoxon_p={wilcoxon['p_value']:.4g}")
    for line in (line_v4, line_v5, line_delta):
        print(line); log_lines.append(line)
    log_lines.append(
        f"WILCOXON: p={wilcoxon['p_value']:.6g}  r={wilcoxon['effect_size_r']:+.4f}  "
        f"n_pairs={wilcoxon['n_pairs']}"
    )

    # =========================================================================
    # SECONDARY: V0–V3 — "transferability context"
    # =========================================================================
    print("\n--- SECONDARY: V0–V3 (transferability context) ---")
    log_lines.append("\n--- SECONDARY: V0–V3 (transferability context) ---")

    secondary_results: list[dict] = []
    secondary_preds: list[dict] = []
    secondary_hps: list[dict] = []
    secondary_summaries: list[tuple[str, str, float, float, int]] = []

    for variant, mode, _desc in SECONDARY_VARIANTS:
        print(f"\n=== {variant} ({mode}) — transferability context ===")
        log_lines.append(f"\n=== {variant} ({mode}) — transferability context ===")

        if variant == "V0":
            res, preds, hps = run_v0_pooled(
                df, X, y, args.outer_folds, args.inner_folds, args.n_trials, seeds, "mlogloss",
                n_jobs=n_jobs,
            )
            short = "V0"
        elif variant == "V1":
            res, preds, hps = run_v1_loso(
                df, X, y, args.outer_folds, args.inner_folds, args.n_trials, seeds, "mlogloss",
                n_jobs=n_jobs,
            )
            short = "V1"
        elif variant == "V2":
            res, preds, hps, short = run_v2_v3_single_split(
                df, X, y, "human", "mouse",
                args.inner_folds, args.n_trials, seeds, "mlogloss",
                n_jobs=n_jobs,
            )
        elif variant == "V3":
            res, preds, hps, short = run_v2_v3_single_split(
                df, X, y, "mouse", "human",
                args.inner_folds, args.n_trials, seeds, "mlogloss",
                n_jobs=n_jobs,
            )
        else:
            raise ValueError(f"Unknown secondary variant: {variant}")

        secondary_results.extend(res)
        secondary_preds.extend(preds)
        secondary_hps.extend(hps)

        f1s = [r["macro_f1"] for r in res]
        agg = _mean_std_ci(f1s)
        one = (f"EXP04 | {short:<3s} {mode:<11s} | mean_macro_f1={agg['mean']:.4f} ± "
               f"{agg['std']:.4f} | n={agg['n']}")
        print(one); log_lines.append(one)
        secondary_summaries.append((short, mode, agg["mean"], agg["std"], agg["n"]))

    # =========================================================================
    # Assemble outputs
    # =========================================================================
    all_results = v4_v5_results + secondary_results
    all_preds    = v4_v5_preds    + secondary_preds
    all_hps      = v4_v5_hps      + secondary_hps

    results_df = pd.DataFrame(all_results)
    hps_df     = pd.DataFrame(all_hps)
    predictions_df = pd.DataFrame(
        all_preds,
        columns=[
            "variant", "seed", "fold", "row_index_in_full_df",
            "y_true_canonical", "y_pred_canonical",
            "y_proba_loss", "y_proba_nne", "y_proba_gof",
            "in_v4_test_split",
        ],
    )

    # ---- Per-class breakdown (PRIMARY readout, 2026-06-13) ----
    # Per-class dF1 per (seed, fold): collected in (loss, nne, gof) order.
    v4_sub_pc = results_df[results_df["variant"] == "V4"].sort_values(["seed", "fold"])
    v5_sub_pc = results_df[results_df["variant"] == "V5"].sort_values(["seed", "fold"])
    v4_pc = v4_sub_pc[["f1_loss", "f1_nne", "f1_gof"]].values.tolist()  # list of [loss, nne, gof]
    v5_pc = v5_sub_pc[["f1_loss", "f1_nne", "f1_gof"]].values.tolist()
    delta_pc_per_fold = {
        "loss": [v5_pc[i][0] - v4_pc[i][0] for i in range(len(v4_pc))],
        "nne":  [v5_pc[i][1] - v4_pc[i][1] for i in range(len(v4_pc))],
        "gof":  [v5_pc[i][2] - v4_pc[i][2] for i in range(len(v4_pc))],
    }
    # Per-class summary: each class gets mean, std, 95 % t-CI, n_pairs.
    # We add an `n_pairs` alias for `n` so the per-class block matches
    # the user-facing spec (the macro dF1 block keeps the existing `n`).
    delta_v5_minus_v4_per_class = {}
    for cls in ("loss", "nne", "gof"):
        entry = _mean_std_ci(delta_pc_per_fold[cls])
        entry["n_pairs"] = entry["n"]
        delta_v5_minus_v4_per_class[cls] = entry
    # Per-class paired Wilcoxon (independent of the macro Wilcoxon).
    wilcoxon_per_class = _wilcoxon_paired_per_class(v4_pc, v5_pc)
    # One-line print for the primary readout.
    line_per_class = (
        f"EXP04 | PER-CLASS  | "
        f"dF_LoF={delta_v5_minus_v4_per_class['loss']['mean']:+.4f} "
        f"(p={wilcoxon_per_class['loss']:.4g})  "
        f"dF_NnE={delta_v5_minus_v4_per_class['nne']['mean']:+.4f} "
        f"(p={wilcoxon_per_class['nne']:.4g})  "
        f"dF_GoF={delta_v5_minus_v4_per_class['gof']['mean']:+.4f} "
        f"(p={wilcoxon_per_class['gof']:.4g})"
    )
    print(line_per_class); log_lines.append(line_per_class)
    log_lines.append(
        f"WILCOXON_PER_CLASS: loss={wilcoxon_per_class['loss']:.6g}  "
        f"nne={wilcoxon_per_class['nne']:.6g}  "
        f"gof={wilcoxon_per_class['gof']:.6g}  "
        f"n_pairs={wilcoxon_per_class['n_pairs']}"
    )

    summary = _build_summary(
        results_df, args.outer_folds, len(seeds), wilcoxon,
        wilcoxon_per_class=wilcoxon_per_class,
        delta_v5_minus_v4_per_class=delta_v5_minus_v4_per_class,
    )
    summary["acceptance_verdict"] = _verdict(summary)
    summary["n_jobs"] = n_jobs
    summary["elapsed_sec"] = float(time.time() - t_start)
    log_lines.append(f"\nE4 acceptance verdict: {summary['acceptance_verdict']}")
    log_lines.append(f"elapsed_sec: {summary['elapsed_sec']:.2f}")

    # Print verdict + elapsed
    print(f"\nE4 acceptance verdict: {summary['acceptance_verdict']}")
    print(f"elapsed_sec: {summary['elapsed_sec']:.2f}")

    # =========================================================================
    # Figures
    # =========================================================================
    fig_dir = out_dir / "figures"
    delta_png = fig_dir / "delta_f1_per_fold.png"
    per_class_png = fig_dir / "v4_vs_v5_per_class.png"

    v4_sub = results_df[results_df["variant"] == "V4"]
    v5_sub = results_df[results_df["variant"] == "V5"]
    v4_pc = v4_sub[["f1_loss", "f1_nne", "f1_gof"]].values if not v4_sub.empty else np.zeros((0, 3))
    v5_pc = v5_sub[["f1_loss", "f1_nne", "f1_gof"]].values if not v5_sub.empty else np.zeros((0, 3))
    v4_mean_pc = v4_pc.mean(axis=0) if v4_pc.size else np.zeros(3)
    v5_mean_pc = v5_pc.mean(axis=0) if v5_pc.size else np.zeros(3)
    v4_std_pc  = v4_pc.std(axis=0, ddof=1) if v4_pc.shape[0] > 1 else np.zeros(3)
    v5_std_pc  = v5_pc.std(axis=0, ddof=1) if v5_pc.shape[0] > 1 else np.zeros(3)

    plot_delta_f1_per_fold(delta_f1_per_fold, delta_png)
    plot_v4_vs_v5_per_class(v4_mean_pc, v5_mean_pc, v4_std_pc, v5_std_pc, per_class_png)
    # Per-class figure: grouped bar chart of mean dF1 with 95 % t-CI
    # (left) and per-fold dF1 stacked by class (right).  This is the
    # PRIMARY readout of E4 (per-class dF1 + per-class Wilcoxon).
    delta_pc_png = fig_dir / "delta_f1_per_class.png"
    plot_delta_f1_per_class(
        delta_pc_means={k: delta_v5_minus_v4_per_class[k]["mean"]
                        for k in ("loss", "nne", "gof")},
        delta_pc_cis={k: (delta_v5_minus_v4_per_class[k]["ci_lo"],
                          delta_v5_minus_v4_per_class[k]["ci_hi"])
                      for k in ("loss", "nne", "gof")},
        delta_pc_per_fold=delta_pc_per_fold,
        out_path=delta_pc_png,
    )

    # =========================================================================
    # Save everything via the shared save_run + small extras
    # =========================================================================
    log_text = "\n".join(log_lines) + "\n"
    # C.save_run also writes log.txt; we just append our figure references.
    C.save_run(out_dir, results_df, summary, predictions_df, hps_df, log_text, figures={
        "delta_f1_per_fold": delta_png,
        "v4_vs_v5_per_class": per_class_png,
        "delta_f1_per_class": delta_pc_png,
    })
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
