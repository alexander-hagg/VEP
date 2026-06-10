#!/usr/bin/env python3
"""
Experiment 2: Cost-Sensitive Hyperparameter Search for LightGBM
================================================================

Drafts a distinct Optuna objective for LightGBM that dynamically tunes the
per-class weight multiplier for class 1 (loss-of-function).

Key design:
  - Hardcodes class 0 (no-net-effect) and class 2 (gain-of-function) weights = 1.0
  - Optuna searches for the LoF weight multiplier in [1.0, 15.0]
  - Uses standard StratifiedKFold (not group) to isolate the effect of
    cost-sensitive weighting from other changes
  - Saves results alongside the standard baseline for comparison

Run:
    conda activate vep
    python scripts/experiments/improvement/exp02_cost_sensitive_hp.py
    python scripts/experiments/improvement/exp02_cost_sensitive_hp.py \
        --encoding combined --n-trials 30 --lof-weight-max 20.0

Output: results/improvement/exp02_cost_sensitive_hp/...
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

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from vep.config import PDB_ID
from vep.data.loader import load_mutation_data, load_wildtype_sequences
from vep.data.encoders import get_encoder
from vep.features.engineered import EngineeredFeatureEncoder
from vep.features.noah_original import NoahOriginalFeatureEncoder, CombinedFeatureEncoder

try:
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import f1_score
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

try:
    import lightgbm as lgb
except ImportError:
    print("ERROR: lightgbm is required.")
    sys.exit(1)


# ============================================================================
# FEATURE ENCODING (identical to exp01)
# ============================================================================

def encode_features(df: pd.DataFrame, encoding: str,
                    wt_sequences: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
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
        encoder = get_encoder(encoding, scale=False)
        X = encoder.fit_transform(df, wildtype_sequences=wt_sequences)
        feature_names = [f"feat_{i}" for i in range(X.shape[1])]
    y = encoder.get_labels(df)
    return X, y, feature_names


# ============================================================================
# COST-SENSITIVE OPTUNA OBJECTIVE
# ============================================================================

def encode_features_standard(
    df: pd.DataFrame, encoding: str, wt_sequences: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight encode — feature_names not needed for inner optimisation."""
    if encoding == "engineered":
        enc = EngineeredFeatureEncoder()
        X = enc.fit_transform(df)
    elif encoding == "combined":
        enc = CombinedFeatureEncoder()
        X = enc.fit_transform(df)
    else:
        enc = get_encoder(encoding, scale=False)
        X = enc.fit_transform(df, wildtype_sequences=wt_sequences)
    y = enc.get_labels(df)
    return X, y


def cost_sensitive_objective(trial, X_train, y_train, model_name, encoding,
                              n_inner_folds, seed, n_jobs, lof_weight_max):
    """
    Optuna objective for cost-sensitive LightGBM.

    Searches:
      - Standard LightGBM HPs from the registry (n_estimators, learning_rate,
        num_leaves, max_depth, subsample, colsample_bytree, reg_alpha, reg_lambda)
      - lof_weight: float multiplier [1.0, lof_weight_max] for class 1 (LoF)

    Classes:  0 = loss-of-function, 1 = no-net-effect, 2 = gain-of-function
    Fixed weights: class 0 = 1.0, class 2 = 1.0
    Searched:      class 1 = lof_weight
    """
    # ---- Standard LightGBM HP space ----
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "num_leaves": trial.suggest_int("num_leaves", 3, 15),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 2, 20),
        "subsample": trial.suggest_float("subsample", 0.5, 0.9),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 1, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-5, 1, log=True),
        "verbose": -1,
        "random_state": seed,
        "n_jobs": 1,  # inner CV parallelism handled by sklearn
    }

    # ---- Cost-sensitive weight for class 1 (LoF) ----
    # Note: LightGBM expects class_weight as a dict or 'balanced'
    # We use sample_weight instead for finer control, OR set class_weight
    # directly. LightGBM's 'class_weight' parameter accepts 'balanced' or None,
    # but NOT a dict like sklearn. So we compute sample_weight manually.
    lof_weight = trial.suggest_float("lof_weight", 1.0, lof_weight_max)

    # ---- Inner CV ----
    inner_cv = StratifiedKFold(n_splits=n_inner_folds, shuffle=True,
                               random_state=seed)
    f1_scores = []

    for train_idx, val_idx in inner_cv.split(X_train, y_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        # Build sample_weight: class 0→1.0,  class 1→lof_weight,  class 2→1.0
        # LightGBM label convention: loss=0, no-net=1, gain=2
        sample_weight = np.ones(len(y_tr), dtype=np.float64)
        sample_weight[y_tr == 1] = lof_weight  # class 1 = loss-of-function

        # Scale if needed
        if model_name in ("logistic_regression", "svm_rbf", "svm_linear", "knn", "mlp"):
            scaler = RobustScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_val = scaler.transform(X_val)

        model = lgb.LGBMClassifier(**params)
        model.fit(X_tr, y_tr, sample_weight=sample_weight)
        y_pred = model.predict(X_val)
        f1_scores.append(f1_score(y_val, y_pred, average="macro"))

    return float(np.mean(f1_scores))


# ============================================================================
# MAIN EXPERIMENT
# ============================================================================

def run_cost_sensitive_experiment(
    encoding: str = "combined",
    data_source: str = "curated",
    n_outer_folds: int = 5,
    n_inner_folds: int = 5,
    n_trials: int = 50,
    n_seeds: int = 5,
    n_jobs: int = -1,
    lof_weight_max: float = 15.0,
    output_dir: Path = None,
) -> dict:
    model_name = "lightgbm"

    print(f"\n{'='*70}")
    print(f"EXP02 — Cost-Sensitive HP Search (LightGBM)")
    print(f"{'='*70}")
    print(f"Encoding:   {encoding}")
    print(f"Data:       {data_source}")
    print(f"LoF weight range: [1.0, {lof_weight_max}]")
    print(f"Outer x Inner: {n_outer_folds} x {n_inner_folds}")
    print(f"HP trials:  {n_trials}  |  Seeds: {n_seeds}")
    print()

    # ---- Load & encode ----
    print("Loading data...")
    df = load_mutation_data(source=data_source)
    print(f"  Samples: {len(df)}  |  Effects: {dict(df['effect'].value_counts())}")

    print("Encoding features...")
    wt_sequences = load_wildtype_sequences()
    X, y, _ = encode_features(df, encoding, wt_sequences)
    print(f"  Feature matrix: {X.shape}")

    seeds = [42, 123, 456, 789, 1011][:n_seeds]
    all_per_seed_f1 = []
    all_best_lof_weights = []
    seed_results = []

    for seed in seeds:
        outer_cv = StratifiedKFold(n_splits=n_outer_folds, shuffle=True,
                                   random_state=seed)
        fold_f1s = []
        fold_weights = []

        for fold_idx, (train_idx, test_idx) in enumerate(
            outer_cv.split(X, y)
        ):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            print(f"\n  Seed {seed}, Fold {fold_idx}: "
                  f"train={len(y_train)}  test={len(y_test)}")

            # ---- Inner HP search ----
            sampler = TPESampler(seed=seed + fold_idx * 100)
            study = optuna.create_study(
                direction="maximize", sampler=sampler,
                storage=optuna.storages.InMemoryStorage()
            )
            study.optimize(
                lambda t: cost_sensitive_objective(
                    t, X_train, y_train, model_name, encoding,
                    n_inner_folds, seed + fold_idx * 100, n_jobs, lof_weight_max
                ),
                n_trials=n_trials, n_jobs=1, show_progress_bar=False,
            )

            # Extract best params + lof_weight
            best_params = {
                k: study.best_params[k]
                for k in study.best_params
                if k != "lof_weight"
            }
            best_lof_weight = study.best_params.get("lof_weight", 1.0)
            fold_weights.append(best_lof_weight)
            best_params["verbose"] = -1
            best_params["random_state"] = seed

            print(f"    Best LoF weight = {best_lof_weight:.2f}")

            # ---- Final model ----
            sample_weight = np.ones(len(y_train), dtype=np.float64)
            sample_weight[y_train == 1] = best_lof_weight

            model = lgb.LGBMClassifier(**best_params)
            model.fit(X_train, y_train, sample_weight=sample_weight)
            y_pred = model.predict(X_test)
            fold_f1 = f1_score(y_test, y_pred, average="macro")
            fold_f1s.append(fold_f1)

            print(f"    Fold F1 = {fold_f1:.4f}")

            del study, sampler, model
            gc.collect()

        mean_f1 = np.mean(fold_f1s)
        std_f1 = np.std(fold_f1s)
        all_per_seed_f1.append(mean_f1)
        all_best_lof_weights.append(np.mean(fold_weights))
        seed_results.append({
            "seed": seed,
            "mean_f1": mean_f1,
            "std_f1": std_f1,
            "fold_f1s": fold_f1s,
            "fold_best_lof_weights": fold_weights,
        })
        print(f"\n  >>> Seed {seed}: F1 = {mean_f1:.4f} ± {std_f1:.4f}  "
              f"| avg LoF weight = {np.mean(fold_weights):.2f}")

    overall_mean = float(np.mean(all_per_seed_f1))
    overall_std = float(np.std(all_per_seed_f1))

    result = {
        "experiment": "exp02_cost_sensitive_hp",
        "model": model_name,
        "encoding": encoding,
        "data_source": data_source,
        "n_outer_folds": n_outer_folds,
        "n_inner_folds": n_inner_folds,
        "n_trials": n_trials,
        "n_seeds": n_seeds,
        "lof_weight_range": [1.0, lof_weight_max],
        "overall_mean_f1": overall_mean,
        "overall_std_f1": overall_std,
        "per_seed_f1": all_per_seed_f1,
        "mean_best_lof_weight": float(np.mean(all_best_lof_weights)),
        "seed_results": seed_results,
        "n_samples": len(df),
        "n_features": X.shape[1],
        "pdb_id": PDB_ID,
        "timestamp": datetime.now().isoformat(),
    }

    print(f"\n{'='*70}")
    print(f"RESULT — Mean F1 = {overall_mean:.4f} ± {overall_std:.4f}")
    print(f"         Mean best LoF weight = {result['mean_best_lof_weight']:.2f}")
    print(f"{'='*70}")

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"exp02_{encoding}_{model_name}_{data_source}.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"Saved: {out_path}")

    return result


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="EXP02 — Cost-Sensitive HP Search (LightGBM)"
    )
    parser.add_argument("--encoding", default="combined",
                        choices=["ordinal", "onehot", "fullseq",
                                 "engineered", "engineered_original", "combined"])
    parser.add_argument("--data-source", default="curated")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--n-seeds", type=int, default=5)
    parser.add_argument("--lof-weight-max", type=float, default=15.0,
                        help="Upper bound for LoF weight search [1.0, max]")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else (
        PROJECT_ROOT / "results" / "improvement" / "exp02_cost_sensitive_hp"
    )

    run_cost_sensitive_experiment(
        encoding=args.encoding,
        data_source=args.data_source,
        n_outer_folds=args.outer_folds,
        n_inner_folds=args.inner_folds,
        n_trials=args.n_trials,
        n_seeds=args.n_seeds,
        n_jobs=args.n_jobs,
        lof_weight_max=args.lof_weight_max,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()