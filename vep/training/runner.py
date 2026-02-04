"""
Experiment runner for VEP.

This module provides:
- run_experiment: Run a single experiment configuration
- run_comparison: Run full comparison between approaches
- HPC/local execution support via command-line interface
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from vep.config import (
    Config,
    RESULTS_DIR,
    DEFAULT_SEEDS,
    PRIMARY_SEED,
)
from vep.data.loader import load_mutation_data, load_wildtype_sequences, get_dataset
from vep.data.encoders import get_encoder
from vep.features.engineered import EngineeredFeatureEncoder
from vep.features.noah_original import NoahOriginalFeatureEncoder, CombinedFeatureEncoder
from vep.models.registry import AVAILABLE_MODELS
from vep.training.cross_validation import nested_cross_validation, simple_cross_validation
from vep.training.evaluation import compute_metrics, aggregate_results


# =============================================================================
# FEATURE CACHE (avoids redundant feature extraction across experiments)
# =============================================================================

def _encode_features(
    df: pd.DataFrame,
    encoding: str,
    wt_sequences: dict,
    verbose: int = 0,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Encode features for a given encoding strategy.
    
    Returns
    -------
    tuple
        (X, y, n_features)
    """
    if encoding == 'engineered':
        encoder = EngineeredFeatureEncoder()
        X = encoder.fit_transform(df)
        if verbose:
            print(f"  Engineered features: {encoder.n_features_}")
    elif encoding == 'engineered_original':
        encoder = NoahOriginalFeatureEncoder()
        X = encoder.fit_transform(df)
        if verbose:
            print(f"  Noah's original features: {encoder.n_features_}")
    elif encoding == 'combined':
        encoder = CombinedFeatureEncoder()
        X = encoder.fit_transform(df)
        if verbose:
            print(f"  Combined features: {encoder.n_features_}")
    else:
        encoder = get_encoder(encoding, scale=False)
        X = encoder.fit_transform(df, wildtype_sequences=wt_sequences)
    
    y = encoder.get_labels(df)
    n_features = X.shape[1]
    
    return X, y, n_features


def precompute_feature_cache(
    df: pd.DataFrame,
    encodings: list[str],
    wt_sequences: dict,
    verbose: int = 0,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """
    Pre-compute features for all encodings to avoid redundant extraction.
    
    This is a major performance optimization - feature extraction (especially
    for noah_original and combined) involves loading PDB structures, MSA files,
    and computing structural features. Caching avoids repeating this for each model.
    
    Parameters
    ----------
    df : pd.DataFrame
        Mutation data
    encodings : list[str]
        List of encodings to precompute
    wt_sequences : dict
        Wildtype sequences for sequence-based encodings
    verbose : int
        Verbosity level
    
    Returns
    -------
    dict
        Mapping from encoding name to (X, y, n_features) tuple
    """
    cache = {}
    
    if verbose:
        print(f"\n📦 Pre-computing features for {len(encodings)} encodings...")
    
    for encoding in encodings:
        if verbose:
            print(f"  Computing {encoding}...", end=" ", flush=True)
        
        try:
            X, y, n_features = _encode_features(df, encoding, wt_sequences, verbose=0)
            cache[encoding] = (X, y, n_features)
            if verbose:
                print(f"✓ ({n_features} features)")
        except Exception as e:
            if verbose:
                print(f"✗ Error: {e}")
            # Don't cache failed encodings - will be computed on-demand
    
    if verbose:
        print(f"  ✓ Cached {len(cache)}/{len(encodings)} encodings\n")
    
    return cache


# =============================================================================
# EXPERIMENT RUNNER
# =============================================================================

def run_experiment(
    model_name: str,
    encoding: str,
    data_source: str = 'original',
    n_outer_folds: int = 5,
    n_inner_folds: int = 5,
    n_trials: int = 50,
    seeds: Optional[list[int]] = None,
    output_dir: Optional[str | Path] = None,
    n_jobs: int = -1,
    verbose: int = 1,
    _cached_features: Optional[tuple[np.ndarray, np.ndarray, int]] = None,
) -> dict:
    """
    Run a single experiment.
    
    Parameters
    ----------
    model_name : str
        Model to use (e.g., 'logistic_regression', 'svm_rbf')
    encoding : str
        Encoding strategy: 'ordinal', 'onehot', 'fullseq', 'engineered', 'engineered_original'
    data_source : str
        Data source: 'original', 'cleaned_nodup', 'noah'
    n_outer_folds : int
        Number of outer CV folds
    n_inner_folds : int
        Number of inner CV folds for HP optimization
    n_trials : int
        Number of Optuna trials per fold
    seeds : list[int]
        Random seeds for multi-seed evaluation
    output_dir : str or Path
        Directory to save results
    n_jobs : int
        Parallel jobs
    verbose : int
        Verbosity level
    _cached_features : tuple, optional
        Pre-computed (X, y, n_features) to skip feature extraction
    
    Returns
    -------
    dict
        Experiment results
    """
    if seeds is None:
        seeds = DEFAULT_SEEDS
    
    if output_dir is None:
        output_dir = RESULTS_DIR / 'experiments'
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Experiment: {model_name} / {encoding}")
        print(f"Data source: {data_source}")
        print(f"{'='*60}")
    
    # Use cached features if provided, otherwise compute them
    if _cached_features is not None:
        X, y, n_features = _cached_features
        if verbose:
            print(f"\n📦 Using cached features")
            print(f"  Encoding: {encoding}")
            print(f"  ✓ Feature matrix: {X.shape}")
            print(f"  Label distribution: loss={np.sum(y==0)}, no-net={np.sum(y==1)}, gain={np.sum(y==2)}")
    else:
        # Load data
        if verbose:
            print(f"\n📂 Loading data...")
            print(f"  Source: {data_source}")
        
        df = load_mutation_data(source=data_source)
        
        if verbose:
            print(f"  ✓ Loaded {len(df)} samples")
            print(f"  Species: {dict(df['species'].value_counts())}")
            print(f"  Subunits: {dict(df['protein_subunit'].value_counts())}")
            print(f"  Effects: {dict(df['effect'].value_counts())}")
        
        # Encode features
        if verbose:
            print(f"\n🔤 Encoding features...")
            print(f"  Encoding: {encoding}")
        
        wt_sequences = load_wildtype_sequences()
        X, y, n_features = _encode_features(df, encoding, wt_sequences, verbose=verbose)
        
        if verbose:
            print(f"  ✓ Feature matrix: {X.shape}")
            print(f"  Label distribution: loss={np.sum(y==0)}, no-net={np.sum(y==1)}, gain={np.sum(y==2)}")
    
    # Check if result already exists
    output_file = output_dir / f'{encoding}_{model_name}_{data_source}.json'
    if output_file.exists():
        if verbose:
            print(f"\n⏭️  SKIPPING - Result already exists")
            print(f"  File: {output_file.name}")
        # Load existing result
        import json
        with open(output_file, 'r') as f:
            existing = json.load(f)
            if verbose:
                mean_f1 = existing.get('overall_mean_f1', 'N/A')
                print(f"  Previous F1: {mean_f1:.4f}" if isinstance(mean_f1, float) else f"  Previous F1: {mean_f1}")
            return existing
    
    # Run nested CV
    if verbose:
        print(f"\n🔬 Starting nested cross-validation...")
        print(f"  Model: {model_name}")
        print(f"  Seeds: {seeds if seeds else DEFAULT_SEEDS}")
        print(f"  Outer folds: {n_outer_folds}")
        print(f"  Inner folds: {n_inner_folds}")
        print(f"  HP trials: {n_trials}")
        print(f"  Total model fits: {len(seeds if seeds else DEFAULT_SEEDS) * n_outer_folds * (n_inner_folds * n_trials + 1)}")
    
    result = nested_cross_validation(
        X, y,
        model_name=model_name,
        encoding=encoding,
        dataset_name=data_source,
        n_outer_folds=n_outer_folds,
        n_inner_folds=n_inner_folds,
        seeds=seeds,
        n_trials=n_trials,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    
    if verbose:
        print(f"\n✅ EXPERIMENT COMPLETE")
        print(f"  Mean F1: {result.overall_mean_f1:.4f} ± {result.overall_std_f1:.4f}")
        print(f"  Per-seed F1: {', '.join([f'{f:.4f}' for f in result.per_seed_f1])}")
    
    # Save results
    result.save(output_file)
    
    if verbose:
        print(f"  💾 Saved: {output_file.name}")
    
    return result.to_dict()


def run_comparison(
    models: Optional[list[str]] = None,
    encodings: Optional[list[str]] = None,
    data_source: str = 'original',
    n_outer_folds: int = 5,
    n_inner_folds: int = 5,
    n_trials: int = 50,
    seeds: Optional[list[int]] = None,
    output_dir: Optional[str | Path] = None,
    n_jobs: int = -1,
    verbose: int = 1,
) -> pd.DataFrame:
    """
    Run full comparison experiment.
    
    Parameters
    ----------
    models : list[str]
        Models to compare (defaults to all)
    encodings : list[str]
        Encodings to compare (defaults to all)
    data_source : str
        Data source to use
    n_outer_folds : int
        Number of outer CV folds
    n_inner_folds : int
        Number of inner CV folds
    n_trials : int
        Optuna trials per fold
    seeds : list[int]
        Random seeds
    output_dir : str or Path
        Output directory
    n_jobs : int
        Parallel jobs
    verbose : int
        Verbosity level
    
    Returns
    -------
    pd.DataFrame
        Comparison results
    """
    if models is None:
        # Use Noah's models by default
        models = ['logistic_regression', 'svm_rbf', 'random_forest', 'lightgbm']
    
    if encodings is None:
        # Compare all encodings
        encodings = ['ordinal', 'onehot', 'fullseq', 'engineered']
    
    if seeds is None:
        seeds = DEFAULT_SEEDS
    
    if output_dir is None:
        output_dir = RESULTS_DIR / 'comparison'
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Pre-compute features for all encodings (major performance optimization)
    import time
    df = load_mutation_data(source=data_source)
    wt_sequences = load_wildtype_sequences()
    feature_cache = precompute_feature_cache(df, encodings, wt_sequences, verbose=verbose)
    
    # Check which experiments are already done
    completed = []
    pending = []
    for model in models:
        for encoding in encodings:
            output_file = output_dir / f'{encoding}_{model}_{data_source}.json'
            if output_file.exists():
                completed.append((model, encoding))
            else:
                pending.append((model, encoding))
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"📊 EXPERIMENT STATUS: {data_source.upper()} DATASET")
        print(f"{'='*70}")
        print(f"  ✅ Completed: {len(completed)}/{len(models) * len(encodings)} experiments")
        print(f"  ⏳ Pending:   {len(pending)}/{len(models) * len(encodings)} experiments")
        if completed:
            print(f"\n  Completed experiments (will skip):")
            for i, (m, e) in enumerate(completed[:10], 1):
                print(f"    {i}. {m} / {e}")
            if len(completed) > 10:
                print(f"    ... and {len(completed)-10} more")
        if pending:
            print(f"\n  Pending experiments (will run):")
            for i, (m, e) in enumerate(pending[:10], 1):
                print(f"    {i}. {m} / {e}")
            if len(pending) > 10:
                print(f"    ... and {len(pending)-10} more")
        print(f"{'='*70}")
    
    results = []
    total = len(models) * len(encodings)
    start_time = time.time()
    
    for i, (model, encoding) in enumerate(
        [(m, e) for m in models for e in encodings]
    ):
        elapsed = time.time() - start_time
        completed_count = i
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"🔬 EXPERIMENT [{i+1}/{total}]: {model.upper()} / {encoding.upper()}")
            print(f"{'='*70}")
            if completed_count > 0:
                avg_time = elapsed / completed_count
                remaining = (total - i - 1) * avg_time
                print(f"  ⏱️  Elapsed: {elapsed/60:.1f}min | Avg: {avg_time/60:.1f}min/experiment")
                print(f"  ⏳ Est. remaining: {remaining/60:.1f}min ({(total-i-1)} experiments left)")
                print(f"  📈 Progress: {100*i/total:.1f}%")
            print()
        
        try:
            exp_start = time.time()
            # Use cached features if available
            cached_data = feature_cache.get(encoding)
            result = run_experiment(
                model_name=model,
                encoding=encoding,
                data_source=data_source,
                n_outer_folds=n_outer_folds,
                n_inner_folds=n_inner_folds,
                n_trials=n_trials,
                seeds=seeds,
                output_dir=output_dir,
                n_jobs=n_jobs,
                verbose=verbose,
                _cached_features=cached_data,  # Pass pre-computed features
            )
            exp_time = time.time() - exp_start
            if verbose:
                print(f"  ⏱️  Experiment time: {exp_time/60:.1f} minutes")
            results.append(result)
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({
                'model_name': model,
                'encoding': encoding,
                'error': str(e),
            })
    
    # Create summary DataFrame
    summary = pd.DataFrame([
        {
            'model': r['model_name'],
            'encoding': r['encoding'],
            'mean_f1': r.get('overall_mean_f1', np.nan),
            'std_f1': r.get('overall_std_f1', np.nan),
            'n_features': r.get('n_features', np.nan),
            'n_samples': r.get('n_samples', np.nan),
        }
        for r in results
    ])
    
    # Save summary
    summary_file = output_dir / 'comparison_summary.csv'
    
    # Check if file exists and append if it does
    if summary_file.exists():
        existing_df = pd.read_csv(summary_file)
        # Remove any duplicates (same model/encoding/dataset combination)
        # This prevents duplicates if re-running the same experiment
        summary_combined = pd.concat([existing_df, summary], ignore_index=True)
        # Drop duplicates based on model, encoding, and dataset (if present)
        if 'dataset' in summary_combined.columns:
            summary_combined = summary_combined.drop_duplicates(
                subset=['model', 'encoding', 'dataset'], keep='last'
            )
        else:
            summary_combined = summary_combined.drop_duplicates(
                subset=['model', 'encoding'], keep='last'
            )
        summary_combined.to_csv(summary_file, index=False)
        if verbose:
            print(f"\n📝 Updated summary (appended to existing)")
    else:
        summary.to_csv(summary_file, index=False)
        if verbose:
            print(f"\n📝 Created new summary")
    
    if verbose:
        print(f"\n{'='*60}")
        print("COMPARISON SUMMARY")
        print('='*60)
        print(summary.to_string(index=False))
        print(f"\nSaved to: {summary_file}")
    
    return summary


# =============================================================================
# COMMAND LINE INTERFACE
# =============================================================================

def create_parser() -> argparse.ArgumentParser:
    """Create argument parser for CLI."""
    parser = argparse.ArgumentParser(
        description='VEP Experiment Runner',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Single experiment
    single = subparsers.add_parser('single', help='Run single experiment')
    single.add_argument('--model', required=True, help='Model name')
    single.add_argument('--encoding', required=True, help='Encoding strategy')
    single.add_argument('--data-source', default='original', help='Data source')
    single.add_argument('--outer-folds', type=int, default=5, help='Outer CV folds')
    single.add_argument('--inner-folds', type=int, default=5, help='Inner CV folds')
    single.add_argument('--n-trials', type=int, default=50, help='Optuna trials')
    single.add_argument('--seeds', nargs='+', type=int, default=None, help='Random seeds')
    single.add_argument('--output-dir', type=str, default=None, help='Output directory')
    single.add_argument('--n-jobs', type=int, default=-1, help='Parallel jobs')
    single.add_argument('--verbose', type=int, default=1, help='Verbosity')
    
    # Comparison experiment
    compare = subparsers.add_parser('compare', help='Run comparison experiment')
    compare.add_argument('--models', nargs='+', default=None, help='Models to compare')
    compare.add_argument('--encodings', nargs='+', default=None, help='Encodings to compare')
    compare.add_argument('--data-source', default='original', help='Data source')
    compare.add_argument('--outer-folds', type=int, default=5, help='Outer CV folds')
    compare.add_argument('--inner-folds', type=int, default=5, help='Inner CV folds')
    compare.add_argument('--n-trials', type=int, default=50, help='Optuna trials')
    compare.add_argument('--seeds', nargs='+', type=int, default=None, help='Random seeds')
    compare.add_argument('--output-dir', type=str, default=None, help='Output directory')
    compare.add_argument('--n-jobs', type=int, default=-1, help='Parallel jobs')
    compare.add_argument('--verbose', type=int, default=1, help='Verbosity')
    
    # Aggregate results
    aggregate = subparsers.add_parser('aggregate', help='Aggregate results')
    aggregate.add_argument('--results-dir', required=True, help='Results directory')
    aggregate.add_argument('--output-file', default=None, help='Output CSV file')
    
    return parser


def main(args=None):
    """Main entry point."""
    parser = create_parser()
    parsed = parser.parse_args(args)
    
    if parsed.command == 'single':
        run_experiment(
            model_name=parsed.model,
            encoding=parsed.encoding,
            data_source=parsed.data_source,
            n_outer_folds=parsed.outer_folds,
            n_inner_folds=parsed.inner_folds,
            n_trials=parsed.n_trials,
            seeds=parsed.seeds,
            output_dir=parsed.output_dir,
            n_jobs=parsed.n_jobs,
            verbose=parsed.verbose,
        )
    
    elif parsed.command == 'compare':
        run_comparison(
            models=parsed.models,
            encodings=parsed.encodings,
            data_source=parsed.data_source,
            n_outer_folds=parsed.outer_folds,
            n_inner_folds=parsed.inner_folds,
            n_trials=parsed.n_trials,
            seeds=parsed.seeds,
            output_dir=parsed.output_dir,
            n_jobs=parsed.n_jobs,
            verbose=parsed.verbose,
        )
    
    elif parsed.command == 'aggregate':
        df = aggregate_results(
            results_dir=parsed.results_dir,
            output_file=parsed.output_file,
        )
        print(df.to_string(index=False))
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
