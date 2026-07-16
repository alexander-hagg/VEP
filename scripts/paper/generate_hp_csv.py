#!/usr/bin/env python3
"""
generate_hp_csv.py — Generate a comprehensive hyperparameter CSV table for all
v3 experiments (ablation + species_transfer).

The CSV documents every hyperparameter search space for each of the 10 v3
models, across all encodings, PDBs, and experiment types.  The output is
intended for inclusion in a paper supplement.

Additionally, when experiment results exist, the script reads the actual
selected hyperparameters from hps.csv files saved during training and
aggregates them (median for numeric params, mode for categorical params)
across seeds and folds.

Column layout (wide format):
    experiment, pdb, encoding, model, imbalance_strategy, requires_scaling,
    n_trials, outer_folds, inner_folds, cv_splitter, objective,
    hp_1_name, hp_1_type, hp_1_range, hp_1_selected,
    hp_2_name, hp_2_type, hp_2_range, hp_2_selected,
    ...

Usage:
    # Dry run — check which result files exist
    python scripts/paper/generate_hp_csv.py --dry-run

    # Generate with search spaces only (if no results yet)
    python scripts/paper/generate_hp_csv.py

    # Generate with actual selected values (after experiments)
    python scripts/paper/generate_hp_csv.py \\
        --results-dir results/zooimprovement_hpc_v3 \\
        --tag v3_hpc \\
        --pdbs 6BQN 6WTH 6WTH_6BQN \\
        --output results/zooimprovement_hpc_v3/hyperparameter_table.csv

Output:
    results/zooimprovement_hpc_v3/hyperparameter_table.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# =============================================================================
# Hyperparameter definitions
# =============================================================================
# Each model's HP space is defined as a list of tuples:
#   (name, type_str, {dim: range_string})
# where dim is one of "low", "medium", "high".
#
# Fixed (non-searched) parameters are included with type="fixed" and an
# identical range across all dimensions.

# Type: str
HpDef = Tuple[str, str, Dict[str, str]]

# ---------------------------------------------------------------------------
# Logistic Regression
# ---------------------------------------------------------------------------
HP_LOGISTIC_REGRESSION: List[HpDef] = [
    (
        "C",
        "float (log)",
        {
            "low": "[1e-4, 100.0]",
            "medium": "[1e-4, 100.0]",
            "high": "[1e-4, 1.0]",
        },
    ),
    (
        "l1_ratio",
        "float",
        {
            "low": "[0.0, 1.0]",
            "medium": "[0.0, 1.0]",
            "high": "[0.0, 1.0]",
        },
    ),
    (
        "solver",
        "fixed",
        {
            "low": "saga",
            "medium": "saga",
            "high": "saga",
        },
    ),
    (
        "max_iter",
        "int",
        {
            "low": "[500, 2000]",
            "medium": "[500, 2000]",
            "high": "[500, 2000]",
        },
    ),
]

# ---------------------------------------------------------------------------
# SVM (RBF)
# ---------------------------------------------------------------------------
HP_SVM_RBF: List[HpDef] = [
    (
        "gamma_type",
        "categorical",
        {
            "low": "[scale, auto, float]",
            "medium": "[scale, auto, float]",
            "high": "[scale, auto, float]",
        },
    ),
    (
        "C",
        "float (log)",
        {
            "low": "[1e-4, 1000.0]",
            "medium": "[1e-4, 1000.0]",
            "high": "[1e-4, 1.0]",
        },
    ),
    (
        "gamma",
        "conditional",
        {
            "low": "'scale'|'auto' or float_log(1e-5, 1)",
            "medium": "'scale'|'auto' or float_log(1e-5, 1)",
            "high": "'scale'|'auto' or float_log(1e-5, 1)",
        },
    ),
    (
        "kernel",
        "fixed",
        {
            "low": "rbf",
            "medium": "rbf",
            "high": "rbf",
        },
    ),
    (
        "max_iter",
        "fixed",
        {
            "low": "5000",
            "medium": "5000",
            "high": "5000",
        },
    ),
]

# ---------------------------------------------------------------------------
# SVM (Linear)
# ---------------------------------------------------------------------------
HP_SVM_LINEAR: List[HpDef] = [
    (
        "C",
        "float (log)",
        {
            "low": "[1e-4, 1000.0]",
            "medium": "[1e-4, 1000.0]",
            "high": "[1e-4, 1.0]",
        },
    ),
    (
        "kernel",
        "fixed",
        {
            "low": "linear",
            "medium": "linear",
            "high": "linear",
        },
    ),
    (
        "max_iter",
        "fixed",
        {
            "low": "5000",
            "medium": "5000",
            "high": "5000",
        },
    ),
]

# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------
HP_RANDOM_FOREST: List[HpDef] = [
    (
        "n_estimators",
        "int",
        {
            "low": "[50, 500]",
            "medium": "[50, 500]",
            "high": "[50, 500]",
        },
    ),
    (
        "max_depth",
        "int",
        {
            "low": "[2, 5]",
            "medium": "[2, 5]",
            "high": "[2, 4]",
        },
    ),
    (
        "min_samples_split",
        "float",
        {
            "low": "[0.05, 0.2]",
            "medium": "[0.05, 0.2]",
            "high": "[0.05, 0.2]",
        },
    ),
    (
        "min_samples_leaf",
        "float",
        {
            "low": "[0.05, 0.20]",
            "medium": "[0.05, 0.20]",
            "high": "[0.10, 0.20]",
        },
    ),
    (
        "max_features",
        "categorical",
        {
            "low": "[sqrt, log2, None]",
            "medium": "[sqrt, log2, None]",
            "high": "[sqrt, log2, None]",
        },
    ),
]

# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------
HP_LIGHTGBM: List[HpDef] = [
    (
        "n_estimators",
        "int",
        {
            "low": "[50, 300]",
            "medium": "[50, 300]",
            "high": "[50, 300]",
        },
    ),
    (
        "max_depth",
        "int",
        {
            "low": "[2, 6]",
            "medium": "[2, 6]",
            "high": "[2, 6]",
        },
    ),
    (
        "num_leaves",
        "int",
        {
            "low": "[3, 15]",
            "medium": "[3, 15]",
            "high": "[3, 10]",
        },
    ),
    (
        "learning_rate",
        "float (log)",
        {
            "low": "[0.01, 0.2]",
            "medium": "[0.01, 0.2]",
            "high": "[0.01, 0.2]",
        },
    ),
    (
        "min_child_samples",
        "int",
        {
            "low": "[2, 20]",
            "medium": "[2, 20]",
            "high": "[2, 10]",
        },
    ),
    (
        "subsample",
        "float",
        {
            "low": "[0.5, 0.9]",
            "medium": "[0.5, 0.9]",
            "high": "[0.5, 0.9]",
        },
    ),
    (
        "colsample_bytree",
        "float",
        {
            "low": "[0.5, 0.9]",
            "medium": "[0.5, 0.9]",
            "high": "[0.5, 0.9]",
        },
    ),
    (
        "reg_alpha",
        "float (log)",
        {
            "low": "[1e-5, 1.0]",
            "medium": "[1e-5, 1.0]",
            "high": "[1e-5, 1.0]",
        },
    ),
    (
        "reg_lambda",
        "float (log)",
        {
            "low": "[1e-5, 1.0]",
            "medium": "[1e-5, 1.0]",
            "high": "[1e-5, 1.0]",
        },
    ),
]

# ---------------------------------------------------------------------------
# KNN
# ---------------------------------------------------------------------------
HP_KNN: List[HpDef] = [
    (
        "n_neighbors",
        "int",
        {
            "low": "[3, 11]",
            "medium": "[3, 11]",
            "high": "[3, 9]",
        },
    ),
    (
        "weights",
        "categorical",
        {
            "low": "[uniform, distance]",
            "medium": "[uniform, distance]",
            "high": "[uniform, distance]",
        },
    ),
    (
        "metric",
        "categorical",
        {
            "low": "[euclidean, manhattan, minkowski]",
            "medium": "[euclidean, manhattan, minkowski]",
            "high": "[euclidean, manhattan, minkowski]",
        },
    ),
]

# ---------------------------------------------------------------------------
# XGBoost
# ---------------------------------------------------------------------------
HP_XGBOOST: List[HpDef] = [
    (
        "n_estimators",
        "int",
        {
            "low": "[50, 300]",
            "medium": "[50, 300]",
            "high": "[50, 300]",
        },
    ),
    (
        "max_depth",
        "int",
        {
            "low": "[1, 4]",
            "medium": "[1, 4]",
            "high": "[1, 3]",
        },
    ),
    (
        "learning_rate",
        "float (log)",
        {
            "low": "[0.01, 0.3]",
            "medium": "[0.01, 0.3]",
            "high": "[0.01, 0.3]",
        },
    ),
    (
        "subsample",
        "float",
        {
            "low": "[0.5, 1.0]",
            "medium": "[0.5, 1.0]",
            "high": "[0.5, 1.0]",
        },
    ),
    (
        "colsample_bytree",
        "float",
        {
            "low": "[0.5, 1.0]",
            "medium": "[0.5, 1.0]",
            "high": "[0.5, 1.0]",
        },
    ),
    (
        "reg_alpha",
        "float (log)",
        {
            "low": "[1e-5, 1.0]",
            "medium": "[1e-5, 1.0]",
            "high": "[1e-5, 1.0]",
        },
    ),
    (
        "reg_lambda",
        "float (log)",
        {
            "low": "[1e-5, 1.0]",
            "medium": "[1e-5, 1.0]",
            "high": "[1e-5, 1.0]",
        },
    ),
    (
        "min_child_weight",
        "int",
        {
            "low": "[1, 5]",
            "medium": "[1, 5]",
            "high": "[1, 5]",
        },
    ),
    (
        "gamma",
        "float (log)",
        {
            "low": "[1e-5, 1.0]",
            "medium": "[1e-5, 1.0]",
            "high": "[1e-5, 1.0]",
        },
    ),
    (
        "eval_metric",
        "fixed",
        {
            "low": "mlogloss",
            "medium": "mlogloss",
            "high": "mlogloss",
        },
    ),
    (
        "verbosity",
        "fixed",
        {
            "low": "0",
            "medium": "0",
            "high": "0",
        },
    ),
]

# ---------------------------------------------------------------------------
# CatBoost
# ---------------------------------------------------------------------------
HP_CATBOOST: List[HpDef] = [
    (
        "iterations",
        "int",
        {
            "low": "[50, 300]",
            "medium": "[50, 300]",
            "high": "[50, 300]",
        },
    ),
    (
        "depth",
        "int",
        {
            "low": "[1, 4]",
            "medium": "[1, 4]",
            "high": "[1, 2]",
        },
    ),
    (
        "learning_rate",
        "float (log)",
        {
            "low": "[0.01, 0.3]",
            "medium": "[0.01, 0.3]",
            "high": "[0.01, 0.3]",
        },
    ),
    (
        "l2_leaf_reg",
        "float (log)",
        {
            "low": "[1e-5, 10.0]",
            "medium": "[1e-5, 10.0]",
            "high": "[1e-5, 10.0]",
        },
    ),
    (
        "bagging_temperature",
        "float",
        {
            "low": "[0.0, 1.0]",
            "medium": "[0.0, 1.0]",
            "high": "[0.0, 1.0]",
        },
    ),
    (
        "random_strength",
        "float (log)",
        {
            "low": "[1e-5, 10.0]",
            "medium": "[1e-5, 10.0]",
            "high": "[1e-5, 10.0]",
        },
    ),
    (
        "border_count",
        "int",
        {
            "low": "[32, 128]",
            "medium": "[32, 128]",
            "high": "[32, 64]",
        },
    ),
]

# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------
HP_MLP: List[HpDef] = [
    (
        "n_units",
        "int",
        {
            "low": "[2, 16]",
            "medium": "[2, 16]",
            "high": "[2, 10]",
        },
    ),
    (
        "activation",
        "categorical",
        {
            "low": "[relu, tanh]",
            "medium": "[relu, tanh]",
            "high": "[relu, tanh]",
        },
    ),
    (
        "solver",
        "fixed",
        {
            "low": "adam",
            "medium": "adam",
            "high": "adam",
        },
    ),
    (
        "alpha",
        "float (log)",
        {
            "low": "[1e-3, 1.0]",
            "medium": "[1e-3, 1.0]",
            "high": "[1e-3, 10.0]",
        },
    ),
    (
        "learning_rate_init",
        "float (log)",
        {
            "low": "[1e-4, 1e-2]",
            "medium": "[1e-4, 1e-2]",
            "high": "[1e-4, 1e-2]",
        },
    ),
    (
        "batch_size",
        "categorical",
        {
            "low": "[8, 16, 32]",
            "medium": "[8, 16, 32]",
            "high": "[8, 16, 32]",
        },
    ),
    (
        "max_iter",
        "int",
        {
            "low": "[200, 500]",
            "medium": "[200, 500]",
            "high": "[200, 500]",
        },
    ),
    (
        "early_stopping",
        "fixed",
        {
            "low": "True",
            "medium": "True",
            "high": "True",
        },
    ),
    (
        "validation_fraction",
        "fixed",
        {
            "low": "0.1",
            "medium": "0.1",
            "high": "0.1",
        },
    ),
]

# ---------------------------------------------------------------------------
# Gaussian Naive Bayes
# ---------------------------------------------------------------------------
HP_GAUSSIAN_NB: List[HpDef] = [
    (
        "var_smoothing",
        "float (log)",
        {
            "low": "[1e-12, 1e-6]",
            "medium": "[1e-12, 1e-6]",
            "high": "[1e-12, 1e-6]",
        },
    ),
]

# =============================================================================
# Model registry
# =============================================================================

# Map from encoding name to dimension label.
ENCODING_TO_DIM: Dict[str, str] = {
    "ordinal": "low",
    "onehot": "medium",
    "fullseq": "high",
    "combined": "low",
}

# Map from model name to its HP space definition.
MODEL_HP_SPACES: Dict[str, List[HpDef]] = {
    "logistic_regression": HP_LOGISTIC_REGRESSION,
    "svm_rbf": HP_SVM_RBF,
    "svm_linear": HP_SVM_LINEAR,
    "random_forest": HP_RANDOM_FOREST,
    "lightgbm": HP_LIGHTGBM,
    "knn": HP_KNN,
    "xgboost": HP_XGBOOST,
    "catboost": HP_CATBOOST,
    "mlp": HP_MLP,
    "gaussian_nb": HP_GAUSSIAN_NB,
}

# Per-model metadata.
MODEL_META: Dict[str, Dict[str, str]] = {
    "logistic_regression": {
        "imbalance_strategy": "cost_sensitive",
        "requires_scaling": "True",
    },
    "svm_rbf": {
        "imbalance_strategy": "cost_sensitive",
        "requires_scaling": "True",
    },
    "svm_linear": {
        "imbalance_strategy": "cost_sensitive",
        "requires_scaling": "True",
    },
    "random_forest": {
        "imbalance_strategy": "brfc",
        "requires_scaling": "False",
    },
    "lightgbm": {
        "imbalance_strategy": "cost_sensitive",
        "requires_scaling": "False",
    },
    "knn": {
        "imbalance_strategy": "ros",
        "requires_scaling": "True",
    },
    "mlp": {
        "imbalance_strategy": "ros",
        "requires_scaling": "True",
    },
    "gaussian_nb": {
        "imbalance_strategy": "ros",
        "requires_scaling": "False",
    },
    "xgboost": {
        "imbalance_strategy": "xgb_inverse",
        "requires_scaling": "False",
    },
    "catboost": {
        "imbalance_strategy": "cost_sensitive",
        "requires_scaling": "False",
    },
}

# Order-preserving model list (10 models).
ALL_MODELS: List[str] = [
    "logistic_regression",
    "svm_rbf",
    "svm_linear",
    "random_forest",
    "lightgbm",
    "knn",
    "mlp",
    "gaussian_nb",
    "xgboost",
    "catboost",
]

# Experiment configurations.
# Ablation: 3 PDBs, combined encoding only.
ABLATION_PDBS: List[str] = ["6BQN", "6WTH", "6WTH_6BQN"]
ABLATION_ENCODINGS: List[str] = ["combined"]

# Species-transfer: 3 PDBs, all 4 encodings.
SPECIES_PDBS: List[str] = ["6BQN", "6WTH", "6WTH_6BQN"]
SPECIES_ENCODINGS: List[str] = ["ordinal", "onehot", "fullseq", "combined"]

# Fixed experiment-level parameters (HPC defaults).
N_TRIALS: int = 250
OUTER_FOLDS: int = 5
INNER_FOLDS: int = 5
CV_SPLITTER: str = "position_ssp"
OBJECTIVE: str = "macro_f1"

# Mapping from HP definition names to best_params JSON keys (for mismatches).
# The MLP HP def uses "n_units" but the actual best_params stores "hidden_layer_sizes".
HP_NAME_TO_BEST_PARAMS_KEY: Dict[str, Dict[str, str]] = {
    "mlp": {"n_units": "hidden_layer_sizes"},
}


def get_max_hp_count() -> int:
    """Return the maximum number of HPs across all models."""
    return max(len(hps) for hps in MODEL_HP_SPACES.values())


def _extract_param_value(
    best_params: Dict[str, Any],
    hp_name: str,
    model_name: str,
) -> Any:
    """Extract a single HP value from a best_params dict, handling name
    mismatches and list-valued parameters (e.g., MLP hidden_layer_sizes)."""
    # Resolve the actual key in best_params.
    key_map = HP_NAME_TO_BEST_PARAMS_KEY.get(model_name, {})
    actual_key = key_map.get(hp_name, hp_name)

    value = best_params.get(actual_key)
    if value is None:
        return None

    # Unwrap single-element lists (e.g., MLP hidden_layer_sizes=[5]).
    if isinstance(value, list) and len(value) == 1:
        return value[0]

    return value


def _aggregate_values(values: List[Any]) -> str:
    """Aggregate a list of parameter values into a single string.

    For numeric values, use the median.
    For categorical/string values, use the mode.
    For mixed types, fall back to the most common value.
    """
    if not values:
        return ""

    # Filter out None values.
    values = [v for v in values if v is not None]
    if not values:
        return ""

    # Check if all values are numeric (int or float).
    numeric_types = (int, float)
    if all(isinstance(v, numeric_types) for v in values):
        median_val = statistics.median(values)
        # Format: round floats to reasonable precision.
        if all(isinstance(v, int) for v in values):
            # Integer values — keep as integer.
            return str(int(round(median_val)))
        else:
            # Float values — use 6 significant digits.
            return f"{median_val:.6g}"

    # For categorical/string values, use the mode.
    try:
        mode_val = statistics.mode(values)
    except StatisticsError:
        # No unique mode — fall back to the most common, or first.
        from collections import Counter
        counter = Counter(values)
        mode_val = counter.most_common(1)[0][0]

    # Format the value nicely.
    if isinstance(mode_val, bool):
        return str(mode_val)
    if isinstance(mode_val, str):
        return mode_val
    return str(mode_val)


# =============================================================================
# Selected parameter collection
# =============================================================================

def collect_selected_params(
    results_dir: str,
    tag: str,
    pdbs: List[str],
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Read hps.csv files from experiment results and aggregate selected
    hyperparameter values across seeds and folds.

    Returns a nested dict:
        {experiment: {pdb: {encoding: {model: {condition: {param: value}}}}}}
    """
    selected: Dict[str, Any] = defaultdict(
        lambda: defaultdict(
            lambda: defaultdict(
                lambda: defaultdict(
                    lambda: defaultdict(dict)
                )
            )
        )
    )

    results_path = Path(results_dir)
    missing_files: List[str] = []

    # ── Species transfer ──
    species_base = results_path / "species_transfer"
    for pdb in pdbs:
        for encoding in SPECIES_ENCODINGS:
            # Directory layout: species_transfer/{pdb}/{tag}_species_ssp_{encoding}/hps.csv
            hps_path = species_base / pdb / f"{tag}_species_ssp_{encoding}" / "hps.csv"
            if not hps_path.exists():
                missing_files.append(str(hps_path))
                continue

            if dry_run:
                print(f"  [FOUND] species_transfer: {hps_path}")
                continue

            with open(hps_path, newline="") as f:
                reader = csv.DictReader(f)
                # Collect values per (model, condition, param).
                collector: Dict[Tuple[str, str, str], List[Any]] = defaultdict(list)

                for row in reader:
                    model = row["model"]
                    condition = row["condition"]
                    try:
                        params = json.loads(row["best_params"])
                    except (json.JSONDecodeError, KeyError):
                        continue

                    for hp_name, _, _ in MODEL_HP_SPACES.get(model, []):
                        value = _extract_param_value(params, hp_name, model)
                        if value is not None:
                            collector[(model, condition, hp_name)].append(value)

                # Aggregate collected values.
                for (model, condition, hp_name), values in collector.items():
                    selected["species_transfer"][pdb][encoding][model][condition][hp_name] = \
                        _aggregate_values(values)

    # ── Ablation ──
    ablation_base = results_path / "ablation"
    for pdb in pdbs:
        for model_name in ALL_MODELS:
            hps_path = ablation_base / pdb / f"{tag}_ablation_featuregroup_{model_name}" / "hps.csv"
            if not hps_path.exists():
                missing_files.append(str(hps_path))
                continue

            if dry_run:
                print(f"  [FOUND] ablation: {hps_path}")
                continue

            with open(hps_path, newline="") as f:
                reader = csv.DictReader(f)
                collector: Dict[Tuple[str, str], List[Any]] = defaultdict(list)

                for row in reader:
                    encoding = row["encoding"]
                    condition = row["condition"]
                    try:
                        params = json.loads(row["best_params"])
                    except (json.JSONDecodeError, KeyError):
                        continue

                    for hp_name, _, _ in MODEL_HP_SPACES.get(model_name, []):
                        value = _extract_param_value(params, hp_name, model_name)
                        if value is not None:
                            collector[(encoding, condition, hp_name)].append(value)

                # Aggregate collected values.
                for (encoding, condition, hp_name), values in collector.items():
                    selected["ablation"][pdb][encoding][model_name][condition][hp_name] = \
                        _aggregate_values(values)

    if missing_files and not dry_run:
        print(f"\nWarning: {len(missing_files)} hps.csv file(s) not found. "
              "Selected values columns will be empty for missing entries.")
        for fpath in missing_files:
            print(f"  MISSING: {fpath}")

    return selected


# =============================================================================
# Row generation
# =============================================================================

def generate_rows(
    selected_params: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, str]], List[str]]:
    """Generate all CSV rows.

    If *selected_params* is provided, the output includes ``hp_{i}_selected``
    columns with the aggregated best values.
    """
    rows: List[Dict[str, str]] = []
    max_hp = get_max_hp_count()

    # Determine the set of HP column names.
    hp_cols: List[str] = []
    for i in range(1, max_hp + 1):
        hp_cols.extend([f"hp_{i}_name", f"hp_{i}_type", f"hp_{i}_range", f"hp_{i}_selected"])

    base_cols = [
        "experiment",
        "pdb",
        "encoding",
        "model",
        "imbalance_strategy",
        "requires_scaling",
        "n_trials",
        "outer_folds",
        "inner_folds",
        "cv_splitter",
        "objective",
    ]

    fieldnames = base_cols + hp_cols

    # ── Ablation rows ──
    for pdb in ABLATION_PDBS:
        for encoding in ABLATION_ENCODINGS:
            dim = ENCODING_TO_DIM[encoding]
            for model_name in ALL_MODELS:
                row = _make_base_row(
                    "ablation", pdb, encoding, model_name, dim,
                )
                # Look up selected params (condition="full" for ablation).
                if selected_params is not None:
                    _fill_selected(
                        row, selected_params,
                        "ablation", pdb, encoding, model_name,
                        condition="full",
                    )
                rows.append(row)

    # ── Species-transfer rows ──
    for pdb in SPECIES_PDBS:
        for encoding in SPECIES_ENCODINGS:
            dim = ENCODING_TO_DIM[encoding]
            for model_name in ALL_MODELS:
                row = _make_base_row(
                    "species_transfer", pdb, encoding, model_name, dim,
                )
                # Look up selected params (condition="mixed" for main results).
                if selected_params is not None:
                    _fill_selected(
                        row, selected_params,
                        "species_transfer", pdb, encoding, model_name,
                        condition="mixed",
                    )
                rows.append(row)

    return rows, fieldnames


def _make_base_row(
    experiment: str,
    pdb: str,
    encoding: str,
    model_name: str,
    dim: str,
) -> Dict[str, str]:
    """Create a base row with search-space HP columns."""
    max_hp = get_max_hp_count()
    row: Dict[str, str] = {
        "experiment": experiment,
        "pdb": pdb,
        "encoding": encoding,
        "model": model_name,
        "imbalance_strategy": MODEL_META[model_name]["imbalance_strategy"],
        "requires_scaling": MODEL_META[model_name]["requires_scaling"],
        "n_trials": str(N_TRIALS),
        "outer_folds": str(OUTER_FOLDS),
        "inner_folds": str(INNER_FOLDS),
        "cv_splitter": CV_SPLITTER,
        "objective": OBJECTIVE,
    }

    # Fill HP columns (search space).
    model_hps = MODEL_HP_SPACES[model_name]
    for i, (hp_name, hp_type, hp_ranges) in enumerate(model_hps, start=1):
        row[f"hp_{i}_name"] = hp_name
        row[f"hp_{i}_type"] = hp_type
        row[f"hp_{i}_range"] = hp_ranges[dim]
        row[f"hp_{i}_selected"] = ""  # default empty

    # Pad remaining HP columns with empty strings.
    for i in range(len(model_hps) + 1, max_hp + 1):
        row[f"hp_{i}_name"] = ""
        row[f"hp_{i}_type"] = ""
        row[f"hp_{i}_range"] = ""
        row[f"hp_{i}_selected"] = ""

    return row


def _fill_selected(
    row: Dict[str, str],
    selected_params: Dict[str, Any],
    experiment: str,
    pdb: str,
    encoding: str,
    model_name: str,
    condition: str,
) -> None:
    """Fill ``hp_{i}_selected`` columns from the selected_params lookup."""
    model_hps = MODEL_HP_SPACES[model_name]
    params_for_model = (
        selected_params
        .get(experiment, {})
        .get(pdb, {})
        .get(encoding, {})
        .get(model_name, {})
        .get(condition, {})
    )
    for i, (hp_name, _, _) in enumerate(model_hps, start=1):
        value = params_for_model.get(hp_name)
        if value is not None:
            row[f"hp_{i}_selected"] = value


# =============================================================================
# CLI entry point
# =============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate hyperparameter CSV table for v3 experiments.",
    )
    parser.add_argument(
        "--results-dir",
        default="results/zooimprovement_hpc_v3",
        help="Path to experiment results directory (default: "
             "results/zooimprovement_hpc_v3)",
    )
    parser.add_argument(
        "--tag",
        default="v3_hpc",
        help="Experiment tag used in output directory names (default: v3_hpc)",
    )
    parser.add_argument(
        "--pdbs",
        nargs="+",
        default=["6BQN", "6WTH", "6WTH_6BQN"],
        help="PDB identifiers to process (default: 6BQN 6WTH 6WTH_6BQN)",
    )
    parser.add_argument(
        "--output",
        default="results/zooimprovement_hpc_v3/hyperparameter_table.csv",
        help="Output CSV path (default: "
             "results/zooimprovement_hpc_v3/hyperparameter_table.csv)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check which hps.csv files exist without processing them",
    )
    return parser.parse_args(argv)


def main() -> int:
    """Generate the hyperparameter CSV table."""
    args = parse_args()

    # Collect selected params from experiment results (if they exist).
    selected_params = None
    if not args.dry_run:
        selected_params = collect_selected_params(
            results_dir=args.results_dir,
            tag=args.tag,
            pdbs=args.pdbs,
            dry_run=False,
        )
        # Check if any data was actually collected.
        has_data = any(
            selected_params.get(exp, {})
            for exp in ("species_transfer", "ablation")
        )
        if not has_data:
            print("No experiment results found. Generating with search-space "
                  "definitions only (selected columns will be empty).")
            selected_params = None

    # Dry-run mode: just check which files exist.
    if args.dry_run:
        print(f"\nChecking for hps.csv files in: {args.results_dir}")
        print(f"Tag: {args.tag}")
        print(f"PDBs: {', '.join(args.pdbs)}\n")
        collect_selected_params(
            results_dir=args.results_dir,
            tag=args.tag,
            pdbs=args.pdbs,
            dry_run=True,
        )
        print("\nDry run complete. Run without --dry-run to generate the CSV.")
        return 0

    # Generate rows.
    rows, fieldnames = generate_rows(selected_params=selected_params)

    # Write output.
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Hyperparameter table written to: {output_path}")
    print(f"Total rows: {len(rows)}")
    print(f"Columns: {len(fieldnames)}")
    print(f"Models: {len(ALL_MODELS)}")
    print(f"Max HPs per model: {get_max_hp_count()}")
    if selected_params is not None:
        print("Selected values: aggregated from experiment results")
    else:
        print("Selected values: NOT AVAILABLE (no results found)")
    print()
    print("Row breakdown:")
    print(f"  Ablation:        {len(ABLATION_PDBS) * len(ABLATION_ENCODINGS) * len(ALL_MODELS)} "
          f"({len(ABLATION_PDBS)} PDBs × {len(ABLATION_ENCODINGS)} encodings × {len(ALL_MODELS)} models)")
    print(f"  Species transfer: {len(SPECIES_PDBS) * len(SPECIES_ENCODINGS) * len(ALL_MODELS)} "
          f"({len(SPECIES_PDBS)} PDBs × {len(SPECIES_ENCODINGS)} encodings × {len(ALL_MODELS)} models)")
    print()

    # Summary per model.
    print("Hyperparameter summary per model:")
    for model_name in ALL_MODELS:
        hps = MODEL_HP_SPACES[model_name]
        n_hps = len(hps)
        hp_names = ", ".join(hp[0] for hp in hps)
        print(f"  {model_name:25s}  ({n_hps:2d} HPs)  {hp_names}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())