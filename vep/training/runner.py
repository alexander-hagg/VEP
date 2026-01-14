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
from vep.models.registry import AVAILABLE_MODELS
from vep.training.cross_validation import nested_cross_validation, simple_cross_validation
from vep.training.evaluation import compute_metrics, aggregate_results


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
) -> dict:
    """
    Run a single experiment.
    
    Parameters
    ----------
    model_name : str
        Model to use (e.g., 'logistic_regression', 'svm_rbf')
    encoding : str
        Encoding strategy: 'ordinal', 'onehot', 'fullseq', 'engineered'
    data_source : str
        Data source: 'original', 'cleaned', 'noah'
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
    
    # Load data
    df = load_mutation_data(source=data_source)
    
    if verbose:
        print(f"Loaded {len(df)} samples")
    
    # Encode features
    wt_sequences = load_wildtype_sequences()
    if encoding == 'engineered':
        encoder = EngineeredFeatureEncoder()
        X = encoder.fit_transform(df)
    else:
        encoder = get_encoder(encoding)
        X = encoder.fit_transform(df, wildtype_sequences=wt_sequences)
    
    y = encoder.get_labels(df)
    
    if verbose:
        print(f"Feature matrix shape: {X.shape}")
        print(f"Label distribution: {np.bincount(y)}")
    
    # Run nested CV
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
        print(f"\nResults:")
        print(f"  Mean F1: {result.overall_mean_f1:.4f} ± {result.overall_std_f1:.4f}")
        print(f"  Per-seed F1: {[f'{f:.4f}' for f in result.per_seed_f1]}")
    
    # Save results
    output_file = output_dir / f'{encoding}_{model_name}_{data_source}.json'
    result.save(output_file)
    
    if verbose:
        print(f"  Saved to: {output_file}")
    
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
    
    results = []
    total = len(models) * len(encodings)
    
    for i, (model, encoding) in enumerate(
        [(m, e) for m in models for e in encodings]
    ):
        if verbose:
            print(f"\n[{i+1}/{total}] Running {model} / {encoding}")
        
        try:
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
                verbose=verbose - 1,
            )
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
    summary.to_csv(summary_file, index=False)
    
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
