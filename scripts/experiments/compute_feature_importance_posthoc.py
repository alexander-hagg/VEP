#!/usr/bin/env python3
"""
Post-hoc feature importance for species transfer experiments.

Loads the joblib models saved by run_comparison.py (--save-models) and
computes SHAP / built-in importance on the held-out test sets, reproducing
the exact same CV splits that were used during training.

This is preferred over computing importance inline because the inline path
forces seeds to run sequentially (FeatureImportanceAnalyzer is not
fork-safe), which wastes most of the available CPU cores.

Usage
-----
Run after the main training job has finished:

    python scripts/experiments/compute_feature_importance_posthoc.py \
        --output-dir results/species_transfer_noconflict \
        --models random_forest lightgbm logistic_regression \
        --encodings ordinal onehot combined \
        --data-sources cleaned_noconflict \
        --seeds 42 123 456 789 1011 2024 3142 4269 5555 6789 \
        --outer-folds 5

Prerequisites
-------------
- The main experiment must have been run with --save-models.
- Saved models live at:
    {output_dir}/models/{model_name}_{encoding}_{data_source}/
    Named as: {condition}_seed{seed}_fold{fold_idx}.joblib

Output
------
For each (model, encoding, data_source, condition) tuple:
    {output_dir}/species_transfer_{encoding}_{model}_{data_source}_{condition}_importance.json
    {output_dir}/species_transfer_{encoding}_{model}_{data_source}_{condition}_importance.png (+ .pdf)
"""

import argparse
import gc
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
from joblib import load as joblib_load
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler

# Add repo root to Python path so vep imports work regardless of cwd
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

from vep.config import SPECIES_TRANSFER_SEEDS
from vep.data.loader import load_mutation_data, load_wildtype_sequences
from vep.models.registry import AVAILABLE_MODELS
from vep.training.evaluation import FeatureImportanceAnalyzer, is_tree_model
from vep.training.runner import _encode_features_with_species

CONDITIONS = ('human_only', 'mouse_only', 'mixed')


# =============================================================================
# CORE COMPUTATION
# =============================================================================

def compute_posthoc_importance(
    model_name: str,
    encoding: str,
    data_source: str,
    output_dir: Path,
    seeds: list[int],
    n_outer_folds: int,
    verbose: bool = True,
    models_dir: Path | None = None,
) -> None:
    """
    Compute and save post-hoc feature importance for one (model, encoding, data_source).

    Parameters
    ----------
    model_name : str
        Model registry name (e.g. 'random_forest').
    encoding : str
        Encoding name (e.g. 'ordinal').
    data_source : str
        Data source identifier (e.g. 'cleaned_noconflict').
    output_dir : Path
        Directory where importance outputs (JSON/PNG) are written.
    seeds : list[int]
        The same seeds that were used during training.
    n_outer_folds : int
        The same number of outer CV folds used during training.
    verbose : bool
        Whether to print progress.
    models_dir : Path | None
        Directory that contains the saved models/ subdirectory from training.
        Defaults to output_dir when not specified (legacy behaviour).
    """
    tag = f"{model_name}/{encoding}/{data_source}"

    # --- Check saved model directory ---
    _model_search_root = models_dir if models_dir is not None else output_dir
    model_dir = _model_search_root / 'models' / f'{model_name}_{encoding}_{data_source}'
    if not model_dir.exists():
        if verbose:
            print(f"  [{tag}] No saved models found — skipping")
        return

    # --- Skip if all importance files already exist ---
    out_files = {
        cond: output_dir / f'species_transfer_{encoding}_{model_name}_{data_source}_{cond}_importance.json'
        for cond in CONDITIONS
    }
    if all(f.exists() for f in out_files.values()):
        if verbose:
            print(f"  [{tag}] Importance already computed — skipping")
        return

    if verbose:
        print(f"  [{tag}] Computing post-hoc importance ...")

    # --- Load and encode data (same as training) ---
    df = load_mutation_data(source=data_source)
    wt_sequences = load_wildtype_sequences()
    X, y, species, n_features, feature_names = _encode_features_with_species(
        df, encoding, wt_sequences, verbose=0
    )

    human_mask = species == 'human'
    mouse_mask = species == 'mouse'
    human_indices = np.where(human_mask)[0]
    mouse_indices = np.where(mouse_mask)[0]

    X_human = X[human_indices]
    y_human = y[human_indices]
    X_mouse = X[mouse_indices]
    y_mouse = y[mouse_indices]

    needs_scaling = (
        AVAILABLE_MODELS[model_name].requires_scaling
        if model_name in AVAILABLE_MODELS else True
    )
    method = 'shap' if is_tree_model(model_name) else 'builtin'

    analyzers = {cond: FeatureImportanceAnalyzer(method=method) for cond in CONDITIONS}

    # --- Replay the same outer CV splits as training ---
    for seed in seeds:
        outer_cv = StratifiedKFold(n_splits=n_outer_folds, shuffle=True, random_state=seed)

        for fold_idx, (train_local, test_local) in enumerate(
            outer_cv.split(X_human, y_human)
        ):
            # Convert local human indices back to global indices
            train_global = human_indices[train_local]
            test_global = human_indices[test_local]

            X_test = X[test_global]
            y_test = y[test_global]

            for cond in CONDITIONS:
                # Skip conditions whose importance file already exists
                if out_files[cond].exists():
                    continue

                model_file = model_dir / f'{cond}_seed{seed}_fold{fold_idx}.joblib'
                if not model_file.exists():
                    if verbose:
                        print(f"    Missing model: {model_file.name} — skipping fold")
                    continue

                model = joblib_load(model_file)

                # Reconstruct training split to refit scaler
                if needs_scaling:
                    if cond == 'human_only':
                        X_train_for_scaler = X[train_global]
                    elif cond == 'mouse_only':
                        X_train_for_scaler = X_mouse
                    else:  # mixed
                        X_train_for_scaler = np.concatenate([X[train_global], X_mouse])

                    scaler = RobustScaler()
                    scaler.fit(X_train_for_scaler)
                    X_test_scaled = scaler.transform(X_test)
                else:
                    X_test_scaled = X_test

                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    analyzers[cond].add_fold_result(
                        model, X_test_scaled, feature_names, y_test=y_test
                    )

                del model
                gc.collect()

    # --- Aggregate and save ---
    for cond, analyzer in analyzers.items():
        if out_files[cond].exists():
            continue
        if not analyzer._fold_importances:
            if verbose:
                print(f"    [{cond}] No folds computed — skipping")
            continue

        result = analyzer.aggregate(model_name=model_name, encoding=encoding)
        result.save(out_files[cond])

        if verbose:
            top = result.to_dataframe().head(3)
            top_str = ', '.join(
                f"{row.feature}={row.importance_mean:.3f}"
                for _, row in top.iterrows()
            )
            print(f"    [{cond}] Saved → {out_files[cond].name}  (top: {top_str})")

        # Save plots
        try:
            from vep.training.evaluation import plot_feature_importance
            import matplotlib
            matplotlib.use('Agg')  # Non-interactive backend for HPC
            import matplotlib.pyplot as plt

            fig = plot_feature_importance(result, top_n=20)
            if fig is not None:
                base = out_files[cond].with_suffix('')
                fig.savefig(str(base) + '.png', dpi=150, bbox_inches='tight')
                fig.savefig(str(base) + '.pdf', bbox_inches='tight')
                plt.close(fig)
        except Exception as e:
            if verbose:
                print(f"    [{cond}] Plot failed: {e}")


# =============================================================================
# CLI
# =============================================================================

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='Post-hoc feature importance for species transfer experiments'
    )
    p.add_argument(
        '--output-dir', type=Path, required=True,
        help='Directory where importance outputs (JSON/PNG/PDF) are written',
    )
    p.add_argument(
        '--output-subdir', type=str, default=None,
        help=(
            'Subfolder under results/ (e.g. zooimprovement_hpc_v2).  '
            'If set, overrides --output-dir to --output-dir / --output-subdir.  '
            'Default: read env OUTPUT_SUBDIR, fall back to --output-dir.'
        ),
    )
    p.add_argument(
        '--models-dir', type=Path, default=None,
        help='Directory containing the saved models/ subdirectory from training '
             '(defaults to --output-dir for backwards compatibility)',
    )
    p.add_argument(
        '--models', nargs='+',
        default=['logistic_regression', 'svm_rbf', 'svm_linear', 'random_forest',
                 'lightgbm', 'knn', 'mlp', 'gaussian_nb', 'xgboost', 'catboost'],
        help='Models to compute importance for',
    )
    p.add_argument(
        '--encodings', nargs='+',
        default=['ordinal', 'onehot', 'fullseq', 'combined'],
        help='Encodings to compute importance for',
    )
    p.add_argument(
        '--data-sources', nargs='+', default=['cleaned_noconflict'],
        choices=['original', 'cleaned', 'cleaned_nodup', 'cleaned_noconflict', 'noah', 'curated'],
        help='Data sources to process',
    )
    p.add_argument(
        '--seeds', nargs='+', type=int, default=SPECIES_TRANSFER_SEEDS,
        help='Seeds used during training (must match)',
    )
    p.add_argument(
        '--outer-folds', type=int, default=5,
        help='Outer CV folds used during training (must match)',
    )
    p.add_argument(
        '--verbose', action='store_true', default=True,
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    # v2 plumbing: if --output-subdir is set (or the env var
    # OUTPUT_SUBDIR is set and the CLI flag was not), override the
    # output dir to ``args.output_dir / args.output_subdir`` so the
    # importance JSON / PNG / PDF do not land in the v1 subfolder.
    if args.output_subdir is None:
        args.output_subdir = os.environ.get("OUTPUT_SUBDIR")
    if args.output_subdir:
        args.output_dir = Path(args.output_dir) / args.output_subdir
        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"  --output-subdir honoured: output_dir = {args.output_dir}")

    combos = [
        (model, enc, ds)
        for model in args.models
        for enc in args.encodings
        for ds in args.data_sources
    ]

    print(f'Post-hoc feature importance: {len(combos)} combinations')
    print(f'Output dir: {args.output_dir}')
    print(f'Seeds: {args.seeds}')
    print()

    for i, (model, enc, ds) in enumerate(combos, 1):
        print(f'[{i}/{len(combos)}] {model} / {enc} / {ds}')
        try:
            compute_posthoc_importance(
                model_name=model,
                encoding=enc,
                data_source=ds,
                output_dir=args.output_dir,
                seeds=args.seeds,
                n_outer_folds=args.outer_folds,
                verbose=args.verbose,
                models_dir=args.models_dir,
            )
        except Exception as e:
            print(f'  ERROR: {e}')
            import traceback
            traceback.print_exc()

    print('\nDone.')


if __name__ == '__main__':
    main()
