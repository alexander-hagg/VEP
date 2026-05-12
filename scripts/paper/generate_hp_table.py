#!/usr/bin/env python3
"""Generate LaTeX Table S2: Hyperparameter search spaces and selected values.

Reads all *_hyperparams.json files for the paper-relevant encodings
(ordinal, onehot, fullseq, combined) from the cleaned_nodup dataset,
aggregates the best hyperparameters across seeds and folds (reporting
median for continuous, mode for categorical), and writes
paper/tables/hp_table.tex.
"""

import json
import os
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
RESULTS_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "species_transfer"
OUTPUT_FILE = Path(__file__).resolve().parent.parent.parent / "paper" / "tables" / "hp_table.tex"

DATASET = "cleaned_nodup"
ENCODINGS = ["ordinal", "onehot", "fullseq", "combined"]
MODELS = [
    "logistic_regression",
    "svm_linear",
    "svm_rbf",
    "knn",
    "gaussian_nb",
    "random_forest",
    "lightgbm",
    "xgboost",
    "catboost",
    "mlp",
]

MODEL_DISPLAY = {
    "logistic_regression": "LR",
    "svm_linear": "SVM-lin",
    "svm_rbf": "SVM-RBF",
    "knn": "KNN",
    "gaussian_nb": "GNB",
    "random_forest": "RF",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "mlp": "MLP",
}

# Which condition to report best HPs for (mixed is the main one)
CONDITION = "mixed"

# Search space definitions (from vep/models/registry.py)
SEARCH_SPACES: dict[str, dict[str, str]] = {
    "logistic_regression": {
        "C": r"$[10^{-4},\,10^{4}]$ (log)",
        "penalty": r"$\{$l1, l2$\}$",
    },
    "svm_linear": {
        "C": r"$[10^{-4},\,10^{3}]$ (log)",
    },
    "svm_rbf": {
        "C": r"$[10^{-4},\,10^{3}]$ (log)",
        "gamma": r"$\{$scale, auto$\}$ or $[10^{-5},\,1]$",
    },
    "knn": {
        "n_neighbors": "[5, 30]",
        "weights": r"$\{$uniform, distance$\}$",
        "metric": r"$\{$euclidean, manhattan, minkowski$\}$",
    },
    "gaussian_nb": {
        "var_smoothing": r"$[10^{-12},\,10^{-6}]$ (log)",
    },
    "random_forest": {
        "n_estimators": "[50, 500]",
        "max_depth": "[3, 15]",
        "min_samples_split": "[0.05, 0.2]",
        "min_samples_leaf": "[0.02, 0.1]",
        "max_features": r"$\{$sqrt, log2, None$\}$",
    },
    "lightgbm": {
        "n_estimators": "[50, 300]",
        "max_depth": "[3, 8]",
        "num_leaves": "[5, 64]",
        "learning_rate": "[0.01, 0.2] (log)",
        "min_child_samples": "[5, 50]",
        "subsample": "[0.5, 0.9]",
        "colsample_bytree": "[0.5, 0.9]",
        "reg_alpha": r"$[10^{-5},\,1]$ (log)",
        "reg_lambda": r"$[10^{-5},\,1]$ (log)",
    },
    "xgboost": {
        "n_estimators": "[50, 300]",
        "max_depth": "[3, 10]",
        "learning_rate": "[0.01, 0.3] (log)",
        "subsample": "[0.5, 1.0]",
        "colsample_bytree": "[0.5, 1.0]",
        "reg_alpha": r"$[10^{-5},\,1]$ (log)",
        "reg_lambda": r"$[10^{-5},\,1]$ (log)",
        "min_child_weight": "[1, 10]",
        "gamma": r"$[10^{-5},\,1]$ (log)",
    },
    "catboost": {
        "iterations": "[50, 300]",
        "depth": "[3, 10]",
        "learning_rate": "[0.01, 0.3] (log)",
        "l2_leaf_reg": r"$[10^{-5},\,10]$ (log)",
        "bagging_temperature": "[0, 1]",
        "random_strength": r"$[10^{-5},\,10]$ (log)",
        "border_count": "[32, 255]",
        "auto_class_weights": r"$\{$Balanced, SqrtBalanced, None$\}$",
    },
    "mlp": {
        "hidden_layer_sizes": r"[1, 3] layers $\times$ [32, 256] units",
        "activation": r"$\{$relu, tanh$\}$",
        "alpha": r"$[10^{-5},\,10^{-1}]$ (log)",
        "learning_rate_init": r"$[10^{-4},\,10^{-2}]$ (log)",
        "batch_size": r"$\{$16, 32, 64$\}$",
    },
}

# Parameters to skip in output (noise / fixed)
SKIP_PARAMS = {
    "verbose", "class_weight", "kernel", "max_iter", "solver",
    "use_label_encoder", "eval_metric", "early_stopping",
    "validation_fraction", "probability", "gamma_type",
    # MLP intermediate Optuna params (hidden_layer_sizes is the final param)
    "n_layers", "n_units_l0", "n_units_l1", "n_units_l2",
}


def collect_best_params(
    model: str, encoding: str, condition: str
) -> list[dict]:
    """Collect best_params dicts across all seeds × folds for one config."""
    fname = f"species_transfer_{encoding}_{model}_{DATASET}_hyperparams.json"
    fpath = RESULTS_DIR / fname
    if not fpath.exists():
        return []

    with open(fpath) as f:
        data = json.load(f)

    params_list: list[dict] = []
    for seed_key, seed_data in data.get("seeds", {}).items():
        folds = seed_data.get("folds", {})
        for fold_key, fold_data in folds.items():
            cond_data = fold_data.get(condition, {})
            bp = cond_data.get("best_params", {})
            if bp:
                params_list.append(bp)
    return params_list


def aggregate_params(params_list: list[dict]) -> dict[str, str]:
    """Aggregate a list of param dicts into median (continuous) / mode (categorical)."""
    if not params_list:
        return {}

    all_keys = set()
    for p in params_list:
        all_keys.update(p.keys())

    agg: dict[str, str] = {}
    for key in sorted(all_keys):
        if key in SKIP_PARAMS:
            continue
        vals = [p[key] for p in params_list if key in p and p[key] is not None]
        if not vals:
            agg[key] = "---"
            continue

        # Determine type
        if all(isinstance(v, (int, float)) for v in vals):
            med = median(vals)
            if all(isinstance(v, int) for v in vals):
                agg[key] = str(int(round(med)))
            else:
                # Format smartly
                if abs(med) < 0.001 or abs(med) > 1000:
                    agg[key] = f"{med:.2e}"
                elif abs(med) < 1:
                    agg[key] = f"{med:.4f}"
                else:
                    agg[key] = f"{med:.2f}"
        elif all(isinstance(v, str) for v in vals):
            # Mode for categorical
            counter = Counter(vals)
            mode_val = counter.most_common(1)[0][0]
            agg[key] = mode_val
        elif all(isinstance(v, bool) for v in vals):
            counter = Counter(vals)
            mode_val = counter.most_common(1)[0][0]
            agg[key] = str(mode_val)
        elif all(isinstance(v, (list, tuple)) for v in vals):
            # e.g. hidden_layer_sizes — report the mode as a readable string
            str_vals = [str(tuple(v) if isinstance(v, list) else v) for v in vals]
            counter = Counter(str_vals)
            mode_val = counter.most_common(1)[0][0]
            # Also report median layer count and median total units
            layer_counts = [len(v) for v in vals]
            med_layers = int(round(median(layer_counts)))
            # Flatten all unit counts, take median
            all_units = [u for v in vals for u in v]
            med_units = int(round(median(all_units)))
            agg[key] = f"{med_layers} layer(s), ~{med_units} units"
        else:
            # Mixed types — handle None vs value
            non_none = [v for v in vals if v is not None]
            none_count = len(vals) - len(non_none)
            if not non_none:
                agg[key] = "None"
            elif all(isinstance(v, (int, float)) for v in non_none):
                med = median(non_none)
                agg[key] = f"{med:.4f}" if abs(med) < 1 else f"{med:.2f}"
            else:
                counter = Counter(str(v) for v in non_none)
                agg[key] = counter.most_common(1)[0][0]
    return agg


def format_param_name(name: str) -> str:
    """Format parameter name for LaTeX."""
    replacements = {
        "C": r"$C$",
        "gamma": r"$\gamma$",
        "alpha": r"$\alpha$",
        "l2_leaf_reg": r"$\ell_2$ leaf reg.",
        "learning_rate": "lr",
        "learning_rate_init": "lr init",
        "n_estimators": r"$n_\mathrm{est}$",
        "n_neighbors": r"$k$",
        "max_depth": "depth",
        "num_leaves": "leaves",
        "min_samples_split": "min split",
        "min_samples_leaf": "min leaf",
        "max_features": "max feat.",
        "min_child_samples": "min child",
        "min_child_weight": "min child wt.",
        "subsample": "subsample",
        "colsample_bytree": "col sample",
        "reg_alpha": r"$\alpha$",
        "reg_lambda": r"$\lambda$",
        "bagging_temperature": "bag. temp.",
        "random_strength": "rand. str.",
        "border_count": "border ct.",
        "auto_class_weights": "class wt.",
        "var_smoothing": "var smooth.",
        "n_layers": r"$n_\mathrm{layers}$",
        "n_units_per_layer": r"$n_\mathrm{units}$",
        "hidden_layer_sizes": "layers",
        "activation": "activation",
        "batch_size": "batch",
        "penalty": "penalty",
        "weights": "weights",
        "metric": "metric",
        "iterations": "iterations",
        "depth": "depth",
    }
    return replacements.get(name, name.replace("_", " "))


def generate_table() -> str:
    """Generate the full LaTeX table."""
    lines: list[str] = []
    lines.append(r"% Auto-generated by scripts/generate_hp_table.py — do not edit")
    lines.append(r"% Median (continuous) / mode (categorical) of best HPs across 50 CV runs")
    lines.append(r"% Condition: mixed training")
    lines.append(r"\begin{longtable}{@{}llll@{}}")
    lines.append(r"\caption{Hyperparameter search spaces and selected values "
                 r"(median across 50 runs; mixed-training condition) for all ten "
                 r"classifiers with the features encoding on the cleaned\_nodup dataset.}")
    lines.append(r"\label{tab:hp_table} \\")
    lines.append(r"\toprule")
    lines.append(r"Model & Parameter & Search space & Selected \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\multicolumn{4}{l}{\emph{Table~S2 continued}} \\")
    lines.append(r"\toprule")
    lines.append(r"Model & Parameter & Search space & Selected \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    lines.append(r"\bottomrule")
    lines.append(r"\endfoot")

    for model in MODELS:
        display = MODEL_DISPLAY[model]
        space = SEARCH_SPACES.get(model, {})

        # Aggregate best params from the combined encoding (the richest)
        params_list = collect_best_params(model, "combined", CONDITION)
        agg = aggregate_params(params_list)

        # Determine rows
        param_keys = list(space.keys())
        # Also include any aggregated keys not in search space def but present in results
        for k in agg:
            if k not in param_keys and k not in SKIP_PARAMS:
                param_keys.append(k)

        if not param_keys:
            lines.append(f"{display} & \\multicolumn{{3}}{{l}}{{no tunable parameters}} \\\\")
            lines.append(r"\addlinespace")
            continue

        for i, pname in enumerate(param_keys):
            model_col = display if i == 0 else ""
            plabel = format_param_name(pname)
            search_range = space.get(pname, "---")
            selected = agg.get(pname, "---")
            # Escape underscores in selected values
            if isinstance(selected, str):
                selected = selected.replace("_", r"\_")
            lines.append(f"  {model_col} & {plabel} & {search_range} & {selected} \\\\")

        lines.append(r"\addlinespace")

    # Close table
    lines.append(r"\end{longtable}")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Main entry point."""
    table_tex = generate_table()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        f.write(table_tex)

    print(f"Wrote {OUTPUT_FILE}")
    print(f"Table length: {len(table_tex)} chars, {table_tex.count(chr(10))} lines")


if __name__ == "__main__":
    main()
