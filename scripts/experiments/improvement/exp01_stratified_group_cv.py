#!/usr/bin/env python3
"""
Experiment 1: Secure the Baseline with StratifiedGroupKFold
============================================================

Replaces the standard StratifiedKFold from the main pipeline with
StratifiedGroupKFold in both the inner and outer CV loops.

Key change: groups = df['mutation_position'] ensures no identical
mutation positions leak between train and test folds — important
when the same position can appear with different species/subunits
and conflicting labels.

Compatible encodings: ordinal, onehot, engineered, combined, fullseq
Uses LightGBM as the default model (one of our best performers).

Run:
    conda activate vep
    python scripts/experiments/improvement/exp01_stratified_group_cv.py
    python scripts/experiments/improvement/exp01_stratified_group_cv.py \
        --encoding combined --n-trials 30

Output: results/improvement/exp01_stratified_group_cv/...
"""

import argparse
import gc
import json
import sys
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Add project root so we can import vep.* like the main pipeline
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# VEP imports
# ---------------------------------------------------------------------------
from vep.config import LABEL_MAPPING, LABEL_NAMES, PDB_ID
from vep.data.loader import load_mutation_data, load_wildtype_sequences
from vep.data.encoders import get_encoder
from vep.features.engineered import EngineeredFeatureEncoder
from vep.features.noah_original import NoahOriginalFeatureEncoder, CombinedFeatureEncoder
from vep.models.registry import get_model, get_hyperparameter_space, AVAILABLE_MODELS

# ---------------------------------------------------------------------------
# Imports that may be missing from the base environment — provide helpful
# error messages instead of cryptic tracebacks.
# ---------------------------------------------------------------------------
try:
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import f1_score, confusion_matrix
    from sklearn.preprocessing import RobustScaler
except ImportError as e:
    print(f"ERROR: Missing sklearn component — {e}")
    sys.exit(1)

try:
    import optuna
    from optuna.samplers import TPESampler
except ImportError:
    print("ERROR: optuna is required. Install: pip install optuna")
    sys.exit(1)


# ============================================================================
# FEATURE ENCODING
# ============================================================================

def encode_features(df: pd.DataFrame, encoding: str,
                    wt_sequences: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Encode mutation data into a feature matrix.

    Returns (X, y, feature_names).
    Labels: loss=0, no-net=1, gain=2.
    """
    if encoding == "engineered":
        encoder = EngineeredFeatureEncoder()
        X = encoder.fit_transform(df)
        feature_names = encoder.get_feature_names_out()
    elif encoding == "engineered_original":
        encoder = NoahOriginalFeatureEncoder()
        X = encoder.fit_transform(df)
        feature_names = encoder.feature_names_
    elif encoding == "combined":
        encoder = CombinedFeatureEncoder()
        X = encoder.fit_transform(df)
        feature_names = encoder.get_feature_names_out()
    else:
        # ordinal / onehot / fullseq
        encoder = get_encoder(encoding, scale=False)
        X = encoder.fit_transform(df, wildtype_sequences=wt_sequences)
        feature_names = [f"feat_{i}" for i in range(X.shape[1])]

    y = encoder.get_labels(df)
    return X, y, feature_names


# ============================================================================
# NESTED CV WITH STRATIFIEDGROUPKFOLD
# ============================================================================

def objective(trial, X_train, y_train, groups_train, model_name, encoding,
              n_inner_folds, seed, n_jobs):
    """
    Optuna objective: inner CV with StratifiedGroupKFold, scoring macro F1.
    """
    params = get_hyperparameter_space(model_name, trial, encoding,
                                      n_features=X_train.shape[1])

    model = get_model(model_name, params=params, random_state=seed, n_jobs=n_jobs)

    inner_cv = StratifiedGroupKFold(n_splits=n_inner_folds, shuffle=True,
                                    random_state=seed)

    f1_scores = []
    for train_idx, val_idx in inner_cv.split(X_train, y_train, groups_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        # Scale if the model needs it
        model_cfg = AVAILABLE_MODELS.get(model_name)
        if model_cfg and model_cfg.requires_scaling:
            scaler = RobustScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_val = scaler.transform(X_val)

        # Copy params so we don't reuse the same model object
        m = get_model(model_name, params=params, random_state=seed, n_jobs=n_jobs)
        m.fit(X_tr, y_tr)
        y_pred = m.predict(X_val)
        f1_scores.append(f1_score(y_val, y_pred, average="macro"))

    return float(np.mean(f1_scores))


def run_stratified_group_experiment(
    model_name: str = "lightgbm",
    encoding: str = "combined",
    data_source: str = "curated",
    n_outer_folds: int = 5,
    n_inner_folds: int = 5,
    n_trials: int = 50,
    n_seeds: int = 5,
    n_jobs: int = -1,
    output_dir: Path = None,
) -> dict:
    """
    Run nested CV with StratifiedGroupKFold.
    Groups are based on mutation_position to prevent position leakage.
    """
    print(f"\n{'='*70}")
    print(f"EXP01 — StratifiedGroupKFold Nested CV")
    print(f"{'='*70}")
    print(f"Model:      {model_name}")
    print(f"Encoding:   {encoding}")
    print(f"Data:       {data_source}")
    print(f"Outer x Inner: {n_outer_folds} x {n_inner_folds}")
    print(f"HP trials:  {n_trials}  |  Seeds: {n_seeds}")
    print()

    # ---- Load data ----
    print("Loading data...")
    df = load_mutation_data(source=data_source)
    print(f"  Samples: {len(df)}  |  Species: {dict(df['species'].value_counts())}")
    print(f"  Effects: {dict(df['effect'].value_counts())}")
    print(f"  Unique positions: {df['mutation_position'].nunique()}")

    # ---- Encode features ----
    print("Encoding features...")
    wt_sequences = load_wildtype_sequences()
    X, y, feature_names = encode_features(df, encoding, wt_sequences)
    groups = df["mutation_position"].values
    print(f"  Feature matrix: {X.shape}")
    print(f"  Groups: {len(np.unique(groups))} unique values")

    seeds = [42, 123, 456, 789, 1011][:n_seeds]

    # ---- Outer CV per seed ----
    all_per_seed_f1 = []
    seed_results = []

    for seed in seeds:
        outer_cv = StratifiedGroupKFold(n_splits=n_outer_folds,
                                         shuffle=True, random_state=seed)

        fold_f1s = []
        fold_best_params = []

        for fold_idx, (train_idx, test_idx) in enumerate(
            outer_cv.split(X, y, groups)
        ):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            groups_train = groups[train_idx]

            print(f"\n  Seed {seed}, Fold {fold_idx}: "
                  f"train={len(y_train)}  test={len(y_test)}")

            # ---- Inner HP search via Optuna ----
            sampler = TPESampler(seed=seed + fold_idx * 100)
            study = optuna.create_study(direction="maximize", sampler=sampler,
                                        storage=optuna.storages.InMemoryStorage())

            study.optimize(
                lambda trial: objective(
                    trial, X_train, y_train, groups_train,
                    model_name, encoding, n_inner_folds,
                    seed + fold_idx * 100, n_jobs
                ),
                n_trials=n_trials,
                n_jobs=1,
                show_progress_bar=False,
            )

            best_params = get_hyperparameter_space(
                model_name, study.best_trial, encoding,
                n_features=X.shape[1]
            )
            fold_best_params.append(best_params)

            # ---- Final model on outer train fold ----
            model_cfg = AVAILABLE_MODELS.get(model_name)
            if model_cfg and model_cfg.requires_scaling:
                scaler = RobustScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
            else:
                X_train_scaled, X_test_scaled = X_train, X_test

            final_model = get_model(model_name, params=best_params,
                                    random_state=seed, n_jobs=n_jobs)
            final_model.fit(X_train_scaled, y_train)
            y_pred = final_model.predict(X_test_scaled)
            fold_f1 = f1_score(y_test, y_pred, average="macro")
            fold_f1s.append(fold_f1)

            print(f"           F1 = {fold_f1:.4f}")

            # Clean up
            del study, sampler, final_model
            gc.collect()

        mean_f1 = np.mean(fold_f1s)
        std_f1 = np.std(fold_f1s)
        all_per_seed_f1.append(mean_f1)
        seed_results.append({
            "seed": seed,
            "mean_f1": mean_f1,
            "std_f1": std_f1,
            "fold_f1s": fold_f1s,
            "fold_best_params": fold_best_params,
        })
        print(f"\n  >>> Seed {seed}: mean F1 = {mean_f1:.4f} ± {std_f1:.4f}")

    # ---- Aggregate ----
    overall_mean = float(np.mean(all_per_seed_f1))
    overall_std = float(np.std(all_per_seed_f1))

    result = {
        "experiment": "exp01_stratified_group_cv",
        "model": model_name,
        "encoding": encoding,
        "data_source": data_source,
        "n_outer_folds": n_outer_folds,
        "n_inner_folds": n_inner_folds,
        "n_trials": n_trials,
        "n_seeds": n_seeds,
        "overall_mean_f1": overall_mean,
        "overall_std_f1": overall_std,
        "per_seed_f1": all_per_seed_f1,
        "seed_results": seed_results,
        "n_samples": len(df),
        "n_features": X.shape[1],
        "pdb_id": PDB_ID,
        "timestamp": datetime.now().isoformat(),
    }

    print(f"\n{'='*70}")
    print(f"RESULT — Mean F1 = {overall_mean:.4f} ± {overall_std:.4f}")
    print(f"{'='*70}")

    # ---- Save ----
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"exp01_{encoding}_{model_name}_{data_source}.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"Saved: {out_path}")

    return result


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="EXP01 — StratifiedGroupKFold Nested CV"
    )
    parser.add_argument("--model", default="lightgbm",
                        choices=list(AVAILABLE_MODELS.keys()))
    parser.add_argument("--encoding", default="combined",
                        choices=["ordinal", "onehot", "fullseq",
                                 "engineered", "engineered_original", "combined"])
    parser.add_argument("--data-source", default="curated")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else (
        PROJECT_ROOT / "results" / "improvement" / "exp01_stratified_group_cv"
    )

    run_stratified_group_experiment(
        model_name=args.model,
        encoding=args.encoding,
        data_source=args.data_source,
        n_outer_folds=args.outer_folds,
        n_inner_folds=args.inner_folds,
        n_trials=args.n_trials,
        n_seeds=args.n_seeds,
        n_jobs=args.n_jobs,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()