#!/usr/bin/env python3
"""
Experiment 0: Matched Baseline
==============================

Runs the standard nested CV pipeline (StratifiedKFold) from the main codebase
with the same parameters as improvement experiments exp01–04.

Output: results/improvement/exp00_baseline/exp00_combined_lightgbm_curated.json

Run:
    conda activate vep
    python scripts/experiments/improvement/exp00_baseline.py
    python scripts/experiments/improvement/exp00_baseline.py --n-seeds 10
"""

import argparse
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
from vep.training.cross_validation import nested_cross_validation


# ============================================================================
# FEATURE ENCODING (identical to exp01–04)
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
# MAIN
# ============================================================================

def run_baseline(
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
    print(f"EXP00 — Matched Baseline (Standard Nested CV)")
    print(f"{'='*70}")
    print(f"Model:      {model_name}")
    print(f"Encoding:   {encoding}")
    print(f"Data:       {data_source}")
    print(f"Outer x Inner: {n_outer_folds} x {n_inner_folds}")
    print(f"HP trials:  {n_trials}  |  Seeds: {n_seeds}")
    print()

    # ---- Load ----
    print("Loading data...")
    df = load_mutation_data(source=data_source)
    print(f"  Samples: {len(df)}  |  Effects: {dict(df['effect'].value_counts())}")

    print("Encoding features...")
    wt_sequences = load_wildtype_sequences()
    X, y, feature_names = encode_features(df, encoding, wt_sequences)
    print(f"  Feature matrix: {X.shape}")

    # ---- Seeds ----
    seeds = [42, 123, 456, 789, 1011][:n_seeds]

    # ---- Run standard nested CV ----
    result, _ = nested_cross_validation(
        X, y,
        model_name=model_name,
        encoding=encoding,
        dataset_name=data_source,
        n_outer_folds=n_outer_folds,
        n_inner_folds=n_inner_folds,
        seeds=seeds,
        n_trials=n_trials,
        n_jobs=n_jobs,
        verbose=1,
        save_predictions=False,
        feature_names=feature_names,
        compute_feature_importance=False,
    )

    print(f"\n{'='*70}")
    print(f"RESULT — Mean F1 = {result.overall_mean_f1:.4f} ± {result.overall_std_f1:.4f}")
    print(f"{'='*70}")

    # ---- Add matched fields to result dict ----
    result_dict = result.to_dict()
    result_dict["experiment"] = "exp00_baseline"
    result_dict["model"] = model_name
    result_dict["encoding"] = encoding
    result_dict["data_source"] = data_source
    result_dict["n_outer_folds"] = n_outer_folds
    result_dict["n_inner_folds"] = n_inner_folds
    result_dict["n_trials"] = n_trials
    result_dict["n_seeds"] = n_seeds
    result_dict["pdb_id"] = PDB_ID
    result_dict["timestamp"] = datetime.now().isoformat()

    # ---- Save ----
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"exp00_{encoding}_{model_name}_{data_source}.json"
        with open(out_path, "w") as f:
            import json
            json.dump(result_dict, f, indent=2, default=str)
        print(f"Saved: {out_path}")

    return result_dict


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="EXP00 — Matched Baseline (Standard Nested CV)"
    )
    parser.add_argument("--model", default="lightgbm",
                        choices=["logistic_regression", "svm_rbf", "svm_linear",
                                 "random_forest", "lightgbm", "knn", "mlp",
                                 "gaussian_nb", "xgboost", "catboost"])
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
        PROJECT_ROOT / "results" / "improvement" / "exp00_baseline"
    )

    run_baseline(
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