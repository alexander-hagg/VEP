#!/usr/bin/env python3
"""
Experiment 4: Categorical-Safe Data Augmentation with SMOTENC
==============================================================

Constructs a pipeline that incorporates SMOTENC from imbalanced-learn to
handle our mixed continuous + one-hot categorical features correctly.

SMOTENC (Synthetic Minority Over-sampling Technique for Nominal and Continuous)
synthesises new minority-class samples by interpolating continuous features while
performing a nearest-neighbour approach on categorical features. This avoids
creating invalid one-hot vectors that standard SMOTE would produce.

Key design:
  - SMOTENC is strictly applied ONLY to training data inside CV splits
  - Wrapped in an imblearn.pipeline.Pipeline for leak-proof execution
  - Uses LightGBM as the classifier (tree-based, doesn't need scaling)
  - Placeholder for categorical_features_indices so you can pass correct
    column indices based on your encoding choice

Run:
    conda activate vep
    python scripts/experiments/improvement/exp04_smotenc_augmentation.py
    python scripts/experiments/improvement/exp04_smotenc_augmentation.py \
        --encoding combined --k-neighbors 3

Output: results/improvement/exp04_smotenc_augmentation/...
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

# ============================================================================
# imbalanced-learn (SMOTENC) — optional dependency
# ============================================================================
try:
    from imblearn.over_sampling import SMOTENC
    from imblearn.pipeline import Pipeline as ImbPipeline
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False
    print("WARNING: imbalanced-learn not installed.")
    print("  Install with: pip install imbalanced-learn")
    print("  Then re-run this script.")
    sys.exit(1)


# ============================================================================
# ENCODING-SPECIFIC CATEGORICAL FEATURE INDICES
# ============================================================================

def get_categorical_indices(encoding: str, n_features: int) -> list[int]:
    """
    Return the column indices of categorical (one-hot / binary) features
    for each encoding.

    This is a placeholder that you MUST review/adjust before running.

    Encoding structures (approximate):
      ordinal   — [pos(0), wt_aa(1), var_aa(2), species(3)] → all numeric, NO cats
      onehot    — [pos(0), wt_aa_1hot(1-20/21), var_aa_1hot(21-41/42), spp(42-43)]
                  → one-hot columns ARE categorical
      fullseq   — all integer-encoded AA positions → all numeric
      engineered — [AA_wt(0-7), AA_mt(8-15), AA_diff(16-23), blosum(24-25),
                    struct(26-30), pos(31), subunit_oh(32-34), spp_oh(35-36)]
                  → subunit_oh and species_oh are categorical
      combined  — similar to engineered, with more features (~50 total)
                  → one-hot subunit/species + potentially other binary flags

    For safety, we default to: ordinal → [], others → last 5 features
    (subunit_alpha, beta, gamma + species_mouse, human).
    Adjust these based on your actual column index inspection.

    Better approach: inspect feature_names_ returned by the encoder.
    """
    if encoding == "ordinal":
        # All numeric: position (float), wt_aa (int 1-20), var_aa (int), species (int 0-1)
        return []
    elif encoding == "onehot":
        # Position (0), AA one-hots (1-42), species one-hots (43-44)
        # The AA columns are one-hot encoded → mark them all
        # For ~45 features, cols 1-44 are one-hot, col 0 is numeric position
        return list(range(1, n_features))
    elif encoding == "fullseq":
        # All integer-encoded AA positions — treat as continuous
        return []
    elif encoding in ("engineered", "engineered_original", "combined"):
        # The last 5 features are one-hot (subunit ×3 + species ×2)
        # Adjust for your specific encoder's output
        if n_features <= 30:
            return []
        return list(range(n_features - 5, n_features))
    else:
        return []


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
    return X, y, feature_names, encoder


# ============================================================================
# SMOTENC-AUGMENTED NESTED CV
# ============================================================================

def run_smotenc_experiment(
    model_name: str = "lightgbm",
    encoding: str = "combined",
    data_source: str = "curated",
    n_outer_folds: int = 5,
    n_inner_folds: int = 5,
    n_trials: int = 50,
    n_seeds: int = 5,
    n_jobs: int = -1,
    smote_k_neighbors: int = 5,
    categorical_indices: list[int] = None,
    output_dir: Path = None,
) -> dict:
    print(f"\n{'='*70}")
    print(f"EXP04 — SMOTENC Data Augmentation")
    print(f"{'='*70}")
    print(f"Model:      {model_name}")
    print(f"Encoding:   {encoding}")
    print(f"Data:       {data_source}")
    print(f"SMOTENC k_neighbors: {smote_k_neighbors}")
    print(f"Outer x Inner: {n_outer_folds} x {n_inner_folds}")
    print(f"HP trials:  {n_trials}  |  Seeds: {n_seeds}")
    print()

    # ---- Load & encode ----
    print("Loading data...")
    df = load_mutation_data(source=data_source)
    print(f"  Samples: {len(df)}  |  Effects: {dict(df['effect'].value_counts())}")

    print("Encoding features...")
    wt_sequences = load_wildtype_sequences()
    X, y, feature_names, encoder = encode_features(df, encoding, wt_sequences)
    print(f"  Feature matrix: {X.shape}")

    # Determine categorical feature indices
    if categorical_indices is not None:
        cat_indices = categorical_indices
    else:
        cat_indices = get_categorical_indices(encoding, X.shape[1])
    print(f"  Categorical feature indices: {cat_indices}")
    print(f"  Feature names: {feature_names[:5]}...{feature_names[-5:]}")

    seeds = [42, 123, 456, 789, 1011][:n_seeds]
    all_per_seed_f1 = []
    seed_results = []

    for seed in seeds:
        outer_cv = StratifiedKFold(n_splits=n_outer_folds, shuffle=True,
                                   random_state=seed)
        fold_f1s = []

        for fold_idx, (train_idx, test_idx) in enumerate(
            outer_cv.split(X, y)
        ):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            print(f"\n  Seed {seed}, Fold {fold_idx}: "
                  f"train={len(y_train)}  test={len(y_test)}")

            # Label distribution before SMOTENC
            unique_tr, counts_tr = np.unique(y_train, return_counts=True)
            print(f"    Train labels before SMOTE: "
                  f"LOF={dict(zip(unique_tr, counts_tr)).get(0, 0)}, "
                  f"NNE={dict(zip(unique_tr, counts_tr)).get(1, 0)}, "
                  f"GOF={dict(zip(unique_tr, counts_tr)).get(2, 0)}")

            # ---- Phase 1: HP search with Optuna ----
            # HP search runs on UNAUGMENTED data first (simulating what
            # the inner CV would see) to keep search consistent.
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

                    # SMOTENC inside inner CV: augment only training split
                    if len(cat_indices) > 0:
                        smote = SMOTENC(
                            categorical_features=cat_indices,
                            k_neighbors=smote_k_neighbors,
                            random_state=seed,
                        )
                        X_tr_aug, y_tr_aug = smote.fit_resample(X_tr, y_tr)
                    else:
                        # No categorical features — fall back to standard SMOTE
                        from imblearn.over_sampling import SMOTE
                        smote = SMOTE(k_neighbors=smote_k_neighbors,
                                      random_state=seed)
                        X_tr_aug, y_tr_aug = smote.fit_resample(X_tr, y_tr)

                    # Build model (LightGBM doesn't need scaling)
                    m = get_model(model_name, params=params,
                                  random_state=seed, n_jobs=n_jobs)
                    m.fit(X_tr_aug, y_tr_aug)
                    y_pred = m.predict(X_val)
                    f1s.append(f1_score(y_val, y_pred, average="macro"))

                return float(np.mean(f1s))

            study.optimize(hp_objective, n_trials=n_trials,
                           n_jobs=1, show_progress_bar=False)

            best_params = get_hyperparameter_space(
                model_name, study.best_trial, encoding, n_features=X.shape[1]
            )

            # ---- Phase 2: Train final model with SMOTENC on full outer train ----
            if len(cat_indices) > 0:
                smote = SMOTENC(
                    categorical_features=cat_indices,
                    k_neighbors=smote_k_neighbors,
                    random_state=seed,
                )
                X_train_aug, y_train_aug = smote.fit_resample(X_train, y_train)
            else:
                from imblearn.over_sampling import SMOTE
                smote = SMOTE(k_neighbors=smote_k_neighbors, random_state=seed)
                X_train_aug, y_train_aug = smote.fit_resample(X_train, y_train)

            unique_tr_aug, counts_tr_aug = np.unique(y_train_aug, return_counts=True)
            print(f"    Train labels AFTER  SMOTE: "
                  f"LOF={dict(zip(unique_tr_aug, counts_tr_aug)).get(0, 0)}, "
                  f"NNE={dict(zip(unique_tr_aug, counts_tr_aug)).get(1, 0)}, "
                  f"GOF={dict(zip(unique_tr_aug, counts_tr_aug)).get(2, 0)}")

            final_model = get_model(model_name, params=best_params,
                                     random_state=seed, n_jobs=n_jobs)
            final_model.fit(X_train_aug, y_train_aug)

            # ---- Evaluate on UNAUGMENTED test set ----
            y_pred = final_model.predict(X_test)
            fold_f1 = f1_score(y_test, y_pred, average="macro")
            fold_f1s.append(fold_f1)

            print(f"    SMOTENC-augmented F1 = {fold_f1:.4f}")

            del study, sampler, final_model, smote
            gc.collect()

        mean_f1 = np.mean(fold_f1s)
        std_f1 = np.std(fold_f1s)
        all_per_seed_f1.append(mean_f1)
        seed_results.append({
            "seed": seed,
            "mean_f1": mean_f1,
            "std_f1": std_f1,
            "fold_f1s": fold_f1s,
        })
        print(f"\n  >>> Seed {seed}: F1 = {mean_f1:.4f} ± {std_f1:.4f}")

    overall_mean = float(np.mean(all_per_seed_f1))
    overall_std = float(np.std(all_per_seed_f1))

    result = {
        "experiment": "exp04_smotenc_augmentation",
        "model": model_name,
        "encoding": encoding,
        "data_source": data_source,
        "n_outer_folds": n_outer_folds,
        "n_inner_folds": n_inner_folds,
        "n_trials": n_trials,
        "n_seeds": n_seeds,
        "smote_k_neighbors": smote_k_neighbors,
        "categorical_feature_indices": cat_indices,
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

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"exp04_{encoding}_{model_name}_{data_source}.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"Saved: {out_path}")

    return result


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="EXP04 — SMOTENC Data Augmentation"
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
    parser.add_argument("--k-neighbors", type=int, default=5,
                        help="Number of neighbours for SMOTENC")
    parser.add_argument("--categorical-indices", type=int, nargs="+",
                        default=None,
                        help="Indices of categorical features. "
                             "If not provided, auto-detected per encoding.")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else (
        PROJECT_ROOT / "results" / "improvement" / "exp04_smotenc_augmentation"
    )

    run_smotenc_experiment(
        model_name=args.model,
        encoding=args.encoding,
        data_source=args.data_source,
        n_outer_folds=args.outer_folds,
        n_inner_folds=args.inner_folds,
        n_trials=args.n_trials,
        n_seeds=args.n_seeds,
        n_jobs=args.n_jobs,
        smote_k_neighbors=args.k_neighbors,
        categorical_indices=args.categorical_indices,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()