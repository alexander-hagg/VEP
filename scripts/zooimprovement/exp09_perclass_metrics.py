#!/usr/bin/env python3
"""
exp09_perclass_metrics.py — E9: Per-class F1, confusion matrices (Rec 10)

Produce the missing per-class, per-species, per-subunit, per-modification-type
breakdown for the best XGBoost model from E1 (re-run here for self-containment).

Run:
    python scripts/zooimprovement/exp09_perclass_metrics.py
    python scripts/zooimprovement/exp09_perclass_metrics.py --quick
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
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

import common as C


SCRIPT_NAME = "exp09_perclass_metrics"


def make_confusion_figure(cm: np.ndarray, out_path: Path, class_names: list[str]) -> None:
    """Save a normalised confusion matrix as a PNG."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalised confusion matrix")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    args = C.parse_common_args("E9 — Per-class, per-species, per-subunit metrics (Rec 10)")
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
        f"E9: Per-class metrics (Recommendation 10)",
        f"data shape: X={X.shape} y={y.shape}",
        f"seeds: {seeds}  outer folds: {args.outer_folds}  inner folds: {args.inner_folds}  trials: {args.n_trials}",
        f"n_jobs (Optuna trials in parallel): {n_jobs}",
        "",
    ]

    # For each seed, run nested CV (position group) and collect per-row predictions
    per_row_records: list[dict] = []
    per_class_records: list[dict] = []
    species_records: list[dict] = []
    subunit_records: list[dict] = []
    modtype_records: list[dict] = []
    confusions: list[np.ndarray] = []
    all_metrics: list[dict] = []

    for seed in seeds:
        C.set_seed(seed)
        outer_cv = StratifiedGroupKFold(n_splits=args.outer_folds, shuffle=True, random_state=seed)
        for fold_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X, y, groups)):
            X_tr, X_te = X[tr_idx], X[te_idx]
            y_tr, y_te = y[tr_idx], y[te_idx]
            df_te = df.iloc[te_idx].reset_index(drop=True)

            # Inner HP search
            from sklearn.model_selection import StratifiedKFold
            sampler = C.TPESampler(seed=seed + fold_idx * 100)
            study = C.optuna.create_study(direction="minimize", sampler=sampler)
            def _obj(trial):
                return C.xgb_inner_objective(
                    trial, X_tr, y_tr,
                    inner_folds=args.inner_folds, seed=seed + fold_idx * 100, inner_metric="mlogloss",
                )
            # `n_jobs` is a kwarg of `study.optimize`, NOT of `optuna.create_study`.
            study.optimize(_obj, n_trials=args.n_trials, n_jobs=n_jobs, show_progress_bar=False)
            best_params = study.best_params

            # Refit with early stopping.  Remap canonical -> XGB before fit
            # (E9 has a bespoke per-fold loop that bypasses nested_cv_xgb).
            X_es_tr, X_es_val, y_es_tr, y_es_val = train_test_split(
                X_tr, y_tr, test_size=0.2, stratify=y_tr, random_state=seed + fold_idx * 100,
            )
            y_es_tr_xgb = C.encode_labels(y_es_tr)
            y_es_val_xgb = C.encode_labels(y_es_val)
            model = C.make_xgb_classifier(best_params, seed=seed + fold_idx * 100)
            model.fit(X_es_tr, y_es_tr_xgb, eval_set=[(X_es_val, y_es_val_xgb)], verbose=False)
            y_pred_xgb = model.predict(X_te)
            y_pred_canonical = C.decode_xgb_predictions(y_pred_xgb)
            y_proba = model.predict_proba(X_te)

            m = C.compute_metrics(y_te, y_pred_canonical, y_proba)
            all_metrics.append({"seed": seed, "fold": fold_idx, **m})
            confusions.append(np.array(m["confusion_matrix"]))

            # Per-row predictions.  y_pred_canonical is in canonical {-1, 0, 1}
            # form, so `pred_label` is canonical and `validate_predictions`
            # in `save_run` will accept it.
            for i in range(len(y_te)):
                per_row_records.append({
                    "seed": seed, "fold": fold_idx,
                    "row_idx": int(te_idx[i]),
                    "species": df_te["species"].iloc[i],
                    "subunit": df_te["protein_subunit"].iloc[i],
                    "modification_type": df_te["modification_type"].iloc[i],
                    "true_label": int(y_te[i]),
                    "true_label_name": C.LABEL_NAMES[int(y_te[i])],
                    "pred_label": int(y_pred_canonical[i]),
                    "pred_label_name": C.LABEL_NAMES[int(y_pred_canonical[i])],
                    "proba_go": float(y_proba[i, 0]),
                    "proba_lo": float(y_proba[i, 1]),
                    "proba_ne": float(y_proba[i, 2]),
                })
            # Alias for the downstream per_class / per-species / per-subunit /
            # per-modtype table code (which still uses the y_pred name).
            y_pred = y_pred_canonical

            # Per-class metrics
            pct = C.per_class_table(y_te, y_pred)
            for _, row in pct.iterrows():
                per_class_records.append({"seed": seed, "fold": fold_idx, **row.to_dict()})

            # Per-species
            for sp in df_te["species"].unique():
                mask = (df_te["species"] == sp).values
                if mask.sum() < 3:
                    continue
                pct_sp = C.per_class_table(y_te[mask], y_pred[mask])
                for _, row in pct_sp.iterrows():
                    species_records.append({"seed": seed, "fold": fold_idx, "species": sp, **row.to_dict()})

            # Per-subunit
            for su in df_te["protein_subunit"].unique():
                mask = (df_te["protein_subunit"] == su).values
                if mask.sum() < 3:
                    continue
                pct_su = C.per_class_table(y_te[mask], y_pred[mask])
                for _, row in pct_su.iterrows():
                    subunit_records.append({"seed": seed, "fold": fold_idx, "subunit": su, **row.to_dict()})

            # Per-modification-type
            for mt in df_te["modification_type"].unique():
                mask = (df_te["modification_type"] == mt).values
                if mask.sum() < 3:
                    continue
                pct_mt = C.per_class_table(y_te[mask], y_pred[mask])
                for _, row in pct_mt.iterrows():
                    modtype_records.append({"seed": seed, "fold": fold_idx, "modification_type": mt, **row.to_dict()})

    per_class_df = pd.DataFrame(per_class_records)
    species_df = pd.DataFrame(species_records)
    subunit_df = pd.DataFrame(subunit_records)
    modtype_df = pd.DataFrame(modtype_records)
    per_row_df = pd.DataFrame(per_row_records)

    # Aggregate confusion matrix across all folds
    cm_total = np.sum(confusions, axis=0)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    cm_fig_path = out_dir / "figures" / "confusion_matrix.png"
    make_confusion_figure(cm_total, cm_fig_path, [C.LABEL_NAMES[i] for i in C.CANONICAL_LABEL_ORDER])
    log_lines.append(f"Saved confusion matrix figure to {cm_fig_path}")

    # Save all subtables
    per_class_df.to_csv(out_dir / "per_class_f1.csv", index=False)
    species_df.to_csv(out_dir / "per_species_per_class_f1.csv", index=False)
    subunit_df.to_csv(out_dir / "per_subunit_per_class_f1.csv", index=False)
    modtype_df.to_csv(out_dir / "per_modtype_per_class_f1.csv", index=False)
    per_row_df.to_csv(out_dir / "predictions.csv", index=False)

    # Aggregate
    mean_f1 = float(np.mean([m["macro_f1"] for m in all_metrics]))
    std_f1 = float(np.std([m["macro_f1"] for m in all_metrics], ddof=1))
    mean_acc = float(np.mean([m["accuracy"] for m in all_metrics]))
    # Per-class F1 mean across all folds/seeds
    per_class_mean = per_class_df.groupby("class")["f1"].mean().to_dict()
    overall = {
        "experiment": SCRIPT_NAME,
        "recommendation": 10,
        "n_seeds": len(seeds),
        "n_jobs": n_jobs,
        "mean_macro_f1": mean_f1,
        "std_macro_f1": std_f1,
        "mean_accuracy": mean_acc,
        "per_class_f1_mean": per_class_mean,
        "n_rows_in_predictions": int(len(per_row_df)),
        "acceptance_verdict": "PASS (report produced; LoF recall reported)",
        "elapsed_sec": time.time() - t_start,
    }
    one = f"EXP09 | mean_macro_f1={mean_f1:.4f} ± {std_f1:.4f}  per_class_f1={per_class_mean}"
    print(one)
    log_lines.append(one)
    print(f"\nSaved to {out_dir}")

    # Also save a 'results.csv' for symmetry
    results_df = pd.DataFrame(all_metrics)
    hps_df = pd.DataFrame()  # no per-fold HPs to report (HP search only)
    log_text = "\n".join(log_lines) + "\n"
    C.save_run(out_dir, results_df, overall, per_row_df, hps_df, log_text)


if __name__ == "__main__":
    main()
