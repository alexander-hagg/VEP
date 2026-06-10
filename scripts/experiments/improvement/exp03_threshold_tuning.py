#!/usr/bin/env python3
"""
Experiment 3: Post-Hoc Probability Weighting (Threshold Tuning)
================================================================

Creates a separate evaluation that uses predict_proba() instead of standard
predictions. In the inner CV, a custom optimisation via scipy.optimize.minimize
(Nelder-Mead) finds three floating-point multipliers (bounded [0.1, 5.0]) to
apply to the out-of-fold probability vectors to maximise macro F1 before argmax.

These learned multipliers are then applied to test-fold probabilities.

Key insight: the default argmax decision boundary (p > 0.5 for each class) is
suboptimal when classes are imbalanced. Learned multipliers shift the decision
surface toward better macro F1.

Run:
    conda activate vep
    python scripts/experiments/improvement/exp03_threshold_tuning.py
    python scripts/experiments/improvement/exp03_threshold_tuning.py \
        --encoding combined

Output: results/improvement/exp03_threshold_tuning/...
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
from vep.models.registry import get_model, get_hyperparameter_space, AVAILABLE_MODELS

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
    from scipy.optimize import minimize
except ImportError:
    print("ERROR: scipy is required. Install: pip install scipy")
    sys.exit(1)


# ============================================================================
# FEATURE ENCODING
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
# PROBABILITY-WEIGHTED ARGMAX
# ============================================================================

def _macro_f1_from_weights(weights: np.ndarray, y_true: np.ndarray,
                            proba_oof: np.ndarray) -> float:
    """
    Objective for scipy.optimize.minimize.

    Parameters
    ----------
    weights : np.ndarray, shape (3,)
        Multipliers for each class's probability column.
    y_true : np.ndarray, shape (n_samples,)
        True labels.
    proba_oof : np.ndarray, shape (n_samples, 3)
        Out-of-fold predicted probabilities.

    Returns
    -------
    float
        Negative macro F1 (minimiser finds the max).
    """
    weighted = proba_oof * weights[np.newaxis, :]  # broadcast
    y_pred = np.argmax(weighted, axis=1)
    return -f1_score(y_true, y_pred, average="macro")


def _find_best_prob_weights(y_val: np.ndarray, proba_val: np.ndarray,
                            seed: int = 42) -> np.ndarray:
    """
    Use Nelder-Mead to find three multipliers (one per class) that maximise
    macro F1 on validation probability predictions.

    Parameters
    ----------
    y_val : np.ndarray, shape (n_val,)
        Validation true labels.
    proba_val : np.ndarray, shape (n_val, 3)
        Validation predicted probabilities.
    seed : int
        Random seed for initial guess noise.

    Returns
    -------
    np.ndarray, shape (3,)
        Optimal multipliers bounded in [0.1, 5.0].
    """
    rng = np.random.RandomState(seed)

    def objective(weights):
        return _macro_f1_from_weights(weights, y_val, proba_val)

    # Try a few random starts to avoid local minima
    best_result = None
    best_score = -np.inf

    for _ in range(5):
        x0 = rng.uniform(0.5, 3.0, size=3)
        res = minimize(
            objective,
            x0=x0,
            method="Nelder-Mead",
            options={"maxiter": 200, "xatol": 1e-6, "fatol": 1e-6},
            bounds=[(0.1, 5.0)] * 3,
        )
        if res.fun < best_score:  # res.fun is negative F1
            best_score = res.fun
            best_result = res

    if best_result is None:
        return np.array([1.0, 1.0, 1.0])

    # Clip to bounds just in case
    return np.clip(best_result.x, 0.1, 5.0)


# ============================================================================
# THRESHOLD-TUNED NESTED CV
# ============================================================================

def run_threshold_tuning_experiment(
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
    print(f"\n{'='*70}")
    print(f"EXP03 — Post-Hoc Probability Weighting (Threshold Tuning)")
    print(f"{'='*70}")
    print(f"Model:      {model_name}")
    print(f"Encoding:   {encoding}")
    print(f"Data:       {data_source}")
    print(f"Outer x Inner: {n_outer_folds} x {n_inner_folds}")
    print(f"HP trials:  {n_trials}  |  Seeds: {n_seeds}")
    print(f"Weight bounds: [0.1, 5.0]  |  Optimiser: Nelder-Mead")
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
    all_per_seed_weights = []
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

            # ---- Phase 1: Standard HP search (Optuna) ----
            sampler = TPESampler(seed=seed + fold_idx * 100)
            study = optuna.create_study(
                direction="maximize", sampler=sampler,
                storage=optuna.storages.InMemoryStorage()
            )

            def hp_objective(trial):
                params = get_hyperparameter_space(
                    model_name, trial, encoding, n_features=X.shape[1]
                )
                inner_cv = StratifiedKFold(n_splits=n_inner_folds,
                                           shuffle=True, random_state=seed)

                f1s = []
                for tr_idx, val_idx in inner_cv.split(X_train, y_train):
                    X_tr, X_val = X_train[tr_idx], X_train[val_idx]
                    y_tr, y_val = y_train[tr_idx], y_train[val_idx]

                    model_cfg = AVAILABLE_MODELS.get(model_name)
                    if model_cfg and model_cfg.requires_scaling:
                        scaler = RobustScaler()
                        X_tr = scaler.fit_transform(X_tr)
                        X_val = scaler.transform(X_val)

                    m = get_model(model_name, params=params,
                                  random_state=seed, n_jobs=n_jobs)
                    m.fit(X_tr, y_tr)
                    y_pred = m.predict(X_val)
                    f1s.append(f1_score(y_val, y_pred, average="macro"))

                return float(np.mean(f1s))

            study.optimize(hp_objective, n_trials=n_trials,
                           n_jobs=1, show_progress_bar=False)

            best_params = get_hyperparameter_space(
                model_name, study.best_trial, encoding, n_features=X.shape[1]
            )

            # ---- Phase 2: Inner CV with predict_proba to learn multipliers ----
            inner_cv = StratifiedKFold(n_splits=n_inner_folds,
                                       shuffle=True, random_state=seed + 999)
            oof_proba = np.zeros((len(y_train), 3), dtype=np.float64)

            for tr_idx, val_idx in inner_cv.split(X_train, y_train):
                X_tr, X_val = X_train[tr_idx], X_train[val_idx]
                y_tr = y_train[tr_idx]

                model_cfg = AVAILABLE_MODELS.get(model_name)
                if model_cfg and model_cfg.requires_scaling:
                    scaler = RobustScaler()
                    X_tr = scaler.fit_transform(X_tr)
                    X_val = scaler.transform(X_val)

                m = get_model(model_name, params=best_params,
                              random_state=seed, n_jobs=n_jobs)
                m.fit(X_tr, y_tr)
                oof_proba[val_idx] = m.predict_proba(X_val)

                del m
                gc.collect()

            # ---- Find optimal weights on OOF probabilities ----
            best_weights = _find_best_prob_weights(y_train, oof_proba,
                                                    seed=seed + fold_idx)
            fold_weights.append(best_weights.tolist())

            print(f"    Learned weights (LOF, NNE, GOF): "
                  f"[{best_weights[0]:.3f}, {best_weights[1]:.3f}, "
                  f"{best_weights[2]:.3f}]")

            # ---- Phase 3: Final model on full outer train fold ----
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
            test_proba = final_model.predict_proba(X_test_scaled)

            # ---- Apply learned multipliers before argmax ----
            weighted_proba = test_proba * best_weights[np.newaxis, :]
            y_pred = np.argmax(weighted_proba, axis=1)
            fold_f1 = f1_score(y_test, y_pred, average="macro")
            fold_f1s.append(fold_f1)

            print(f"    Threshold-tuned F1 = {fold_f1:.4f}")

            # ---- Also compute standard argmax for comparison ----
            y_pred_default = np.argmax(test_proba, axis=1)
            default_f1 = f1_score(y_test, y_pred_default, average="macro")
            delta = fold_f1 - default_f1
            print(f"    Default argmax F1 = {default_f1:.4f}  (Δ = {delta:+.4f})")

            del study, sampler, final_model
            gc.collect()

        mean_f1 = np.mean(fold_f1s)
        std_f1 = np.std(fold_f1s)
        all_per_seed_f1.append(mean_f1)
        all_per_seed_weights.append(np.mean(fold_weights, axis=0).tolist())
        seed_results.append({
            "seed": seed,
            "mean_f1": mean_f1,
            "std_f1": std_f1,
            "fold_f1s": fold_f1s,
            "fold_learned_weights": fold_weights,
        })
        print(f"\n  >>> Seed {seed}: F1 = {mean_f1:.4f} ± {std_f1:.4f}  "
              f"| mean weights = {np.mean(fold_weights, axis=0).round(3)}")

    overall_mean = float(np.mean(all_per_seed_f1))
    overall_std = float(np.std(all_per_seed_f1))

    result = {
        "experiment": "exp03_threshold_tuning",
        "model": model_name,
        "encoding": encoding,
        "data_source": data_source,
        "n_outer_folds": n_outer_folds,
        "n_inner_folds": n_inner_folds,
        "n_trials": n_trials,
        "n_seeds": n_seeds,
        "weight_bounds": [0.1, 5.0],
        "overall_mean_f1": overall_mean,
        "overall_std_f1": overall_std,
        "per_seed_f1": all_per_seed_f1,
        "mean_learned_weights": list(np.mean(all_per_seed_weights, axis=0)),
        "seed_results": seed_results,
        "n_samples": len(df),
        "n_features": X.shape[1],
        "pdb_id": PDB_ID,
        "timestamp": datetime.now().isoformat(),
    }

    print(f"\n{'='*70}")
    print(f"RESULT — Mean F1 = {overall_mean:.4f} ± {overall_std:.4f}")
    print(f"         Mean learned weights = {result['mean_learned_weights']}")
    print(f"{'='*70}")

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"exp03_{encoding}_{model_name}_{data_source}.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"Saved: {out_path}")

    return result


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="EXP03 — Post-Hoc Probability Weighting (Threshold Tuning)"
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
        PROJECT_ROOT / "results" / "improvement" / "exp03_threshold_tuning"
    )

    run_threshold_tuning_experiment(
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