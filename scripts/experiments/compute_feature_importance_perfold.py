#!/usr/bin/env python3
"""
Per-fold ``permutation_importance`` for species transfer experiments.

This is the v2 replacement for
:mod:`scripts.experiments.compute_feature_importance_posthoc`.  Instead
of refitting each model on the full data and computing SHAP / built-in
importance, we read the per-fold model files that
``run_comparison.py --save-models`` produced and call
``sklearn.inspection.permutation_importance(...)`` on the held-out
test set.

The E8 V1 winner (see ``results/zooimprovement/SUMMARY.md`` §exp08)
shows that the per-fold permutation top-5 is stable across seeds,
whereas the post-hoc SHAP refit top-5 is a leakage signature.  The
E8 stable top-2 features are ``noah_rsa`` and ``noah_cbeta_density``.

Output JSON shape mirrors the post-hoc script's output (so the
``scripts/paper/generate_paper_figures.py`` reader can be re-pointed
at it with a one-line glob change)::

    {
        "feature_names": [...],
        "importance_mean": [f0, f1, ...],   # mean across folds × seeds
        "importance_std":  [s0, s1, ...],   # std  across folds × seeds
        "n_folds":  int                     # total number of (seed, fold) cells
    }

Usage
-----
Run after the main training job has finished (which must have been
launched with ``--save-models``)::

    python scripts/experiments/compute_feature_importance_perfold.py \
        --output-dir results/zooimprovement_hpc_v2/species_transfer \
        --models logistic_regression xgboost random_forest lightgbm \
        --encodings combined \
        --data-sources curated \
        --seeds 42 43 44 45 46 \
        --outer-folds 5 \
        --n-repeats 30

A ``--quick`` flag is supported (1 seed, 3 outer folds) for the
smoke tests.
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
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler

# Add repo root to Python path so vep imports work regardless of cwd
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

from vep.config import DEFAULT_SEEDS
from vep.data.loader import load_mutation_data, load_wildtype_sequences
from vep.models.registry import AVAILABLE_MODELS
from vep.training.runner import _encode_features_with_species

CONDITIONS = ('human_only', 'mouse_only', 'mixed')


# =============================================================================
# CORE COMPUTATION
# =============================================================================

def compute_perfold_importance(
    model_name: str,
    encoding: str,
    data_source: str,
    output_dir: Path,
    seeds: list[int],
    n_outer_folds: int,
    verbose: bool = True,
    models_dir: Path | None = None,
    n_repeats: int = 30,
    scoring: str = "f1_macro",
    random_state_offset: int = 0,
) -> None:
    """
    Compute and save per-fold permutation feature importance for one
    (model, encoding, data_source).

    Parameters
    ----------
    model_name : str
        Model registry name (e.g. 'random_forest').
    encoding : str
        Encoding name (e.g. 'combined').
    data_source : str
        Data source identifier (e.g. 'cleaned_noconflict').
    output_dir : Path
        Directory where the importance JSON is written.
    seeds : list[int]
        The same seeds that were used during training.
    n_outer_folds : int
        The same number of outer CV folds used during training.
    verbose : bool
        Whether to print progress.
    models_dir : Path | None
        Directory that contains the saved ``models/`` subdirectory from
        training.  Defaults to ``output_dir`` when not specified.
    n_repeats : int
        Number of permutation repeats per fold (sklearn default 5;
        we use 30 by default for a stable estimate).
    scoring : str
        sklearn scoring name (default ``f1_macro``).
    random_state_offset : int
        Added to the per-seed random_state for ``permutation_importance``
        (lets you re-run with a different permutation sample without
        retraining the models).
    """
    tag = f"{model_name}/{encoding}/{data_source}"

    # --- Check saved model directory ---
    _model_search_root = models_dir if models_dir is not None else output_dir
    model_dir = _model_search_root / 'models' / f'{model_name}_{encoding}_{data_source}'
    if not model_dir.exists():
        if verbose:
            print(f"  [{tag}] No saved models found at {model_dir} — skipping")
        return

    # --- Skip if all importance files already exist ---
    out_files = {
        cond: output_dir / f'species_transfer_{encoding}_{model_name}_{data_source}_{cond}_permutation.json'
        for cond in CONDITIONS
    }
    if all(f.exists() for f in out_files.values()):
        if verbose:
            print(f"  [{tag}] Permutation importance already computed — skipping")
        return

    if verbose:
        print(f"  [{tag}] Computing per-fold permutation importance "
              f"(n_repeats={n_repeats}, scoring={scoring}) ...")

    # --- Load and encode data (same as training) ---
    df = load_mutation_data(source=data_source)
    wt_sequences = load_wildtype_sequences()
    X, y, species, n_features, feature_names = _encode_features_with_species(
        df, encoding, wt_sequences, verbose=0
    )

    # Sequence-based encodings (ordinal, onehot, fullseq) return
    # ``feature_names is None`` because the per-position columns
    # don't have human-readable names.  Generate default positional
    # names so the permutation JSON is still usable downstream (the
    # importance values are valid; the names are just f0..f{N-1}).
    if feature_names is None:
        feature_names = [f"f{i}" for i in range(n_features)]
        if verbose:
            print(f"  [{tag}] Encoder returned no feature names; "
                  f"using default positional names (f0..f{n_features - 1})")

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

    # Per-condition accumulators: list of (mean, std) per fold.
    accum: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {
        cond: [] for cond in CONDITIONS
    }

    # --- Replay the same outer CV splits as training ---
    for seed in seeds:
        outer_cv = StratifiedKFold(n_splits=n_outer_folds, shuffle=True, random_state=seed)

        for fold_idx, (train_local, test_local) in enumerate(
            outer_cv.split(X_human, y_human)
        ):
            train_global = human_indices[train_local]
            test_global = human_indices[test_local]

            X_test = X[test_global]
            y_test = y[test_global]

            # Reconstruct the training split to refit the scaler, so
            # permutation importance is computed on the same scaled
            # features the model was trained on.  The training split
            # depends on the condition, so this happens *inside* the
            # condition loop below.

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
                    result = permutation_importance(
                        model, X_test_scaled, y_test,
                        n_repeats=n_repeats,
                        random_state=seed + random_state_offset,
                        n_jobs=1,
                        scoring=scoring,
                    )

                accum[cond].append(
                    (result.importances_mean, result.importances_std)
                )

                del model
                gc.collect()

    # --- Aggregate and save ---
    for cond, items in accum.items():
        if out_files[cond].exists():
            continue
        if not items:
            if verbose:
                print(f"    [{cond}] No folds computed — skipping")
            continue

        # Mean / std across (seed, fold) cells.
        means = np.stack([m for m, _ in items], axis=0)
        stds = np.stack([s for _, s in items], axis=0)
        importance_mean = means.mean(axis=0).tolist()
        importance_std = stds.mean(axis=0).tolist()

        out = {
            "feature_names": list(feature_names),
            "importance_mean": importance_mean,
            "importance_std": importance_std,
            "n_folds": int(means.shape[0]),
            "n_repeats": int(n_repeats),
            "scoring": scoring,
            "method": "permutation_importance (per-fold)",
        }
        with open(out_files[cond], "w") as f:
            json.dump(out, f, indent=2)

        if verbose:
            # Show top-5 by mean importance
            order = np.argsort(importance_mean)[::-1]
            top = ", ".join(
                f"{feature_names[i]}={importance_mean[i]:.3f}"
                for i in order[:5]
            )
            print(f"    [{cond}] Saved → {out_files[cond].name}  "
                  f"(n_folds={out['n_folds']}, top: {top})")


# =============================================================================
# CLI
# =============================================================================

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='Per-fold permutation importance for species transfer experiments '
                    '(v2 replacement for compute_feature_importance_posthoc).'
    )
    p.add_argument(
        '--output-dir', type=Path, required=True,
        help='Directory where importance JSONs are written',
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
             '(defaults to --output-dir for backwards compatibility).',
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
        '--seeds', nargs='+', type=int, default=None,
        help='Seeds used during training (must match).  '
             'Default: 5 seeds from DEFAULT_SEEDS.',
    )
    p.add_argument(
        '--outer-folds', type=int, default=5,
        help='Outer CV folds used during training (must match)',
    )
    p.add_argument(
        '--n-repeats', type=int, default=30,
        help='Number of permutation repeats per fold (default 30; '
             'set to 10 for a fast smoke run).',
    )
    p.add_argument(
        '--quick', action='store_true',
        help='Smoke-run override: 1 seed (42), 3 outer folds, n_repeats=5.',
    )
    p.add_argument(
        '--verbose', action='store_true', default=True,
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    # v2 plumbing: honour --output-subdir / env OUTPUT_SUBDIR
    if args.output_subdir is None:
        args.output_subdir = os.environ.get("OUTPUT_SUBDIR")
    if args.output_subdir:
        args.output_dir = Path(args.output_dir) / args.output_subdir
        args.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"  --output-subdir honoured: output_dir = {args.output_dir}")

    # Quick-mode overrides
    if args.quick:
        if args.seeds is None:
            args.seeds = [42]
        else:
            args.seeds = args.seeds[:1]
        args.outer_folds = min(args.outer_folds, 3)
        args.n_repeats = min(args.n_repeats, 5)

    if args.seeds is None:
        args.seeds = list(DEFAULT_SEEDS)

    combos = [
        (model, enc, ds)
        for model in args.models
        for enc in args.encodings
        for ds in args.data_sources
    ]

    print(f'Per-fold permutation importance: {len(combos)} combinations')
    print(f'Output dir: {args.output_dir}')
    print(f'Seeds: {args.seeds}  Outer folds: {args.outer_folds}  '
          f'n_repeats: {args.n_repeats}')
    print()

    for i, (model, enc, ds) in enumerate(combos, 1):
        print(f'[{i}/{len(combos)}] {model} / {enc} / {ds}')
        try:
            compute_perfold_importance(
                model_name=model,
                encoding=enc,
                data_source=ds,
                output_dir=args.output_dir,
                seeds=args.seeds,
                n_outer_folds=args.outer_folds,
                verbose=args.verbose,
                models_dir=args.models_dir,
                n_repeats=args.n_repeats,
            )
        except Exception as e:
            print(f'  ERROR: {e}')
            import traceback
            traceback.print_exc()

    print('\nDone.')


if __name__ == '__main__':
    main()
