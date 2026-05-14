#!/usr/bin/env python
"""
Main experiment script for VEP comparison study.

This script runs the full comparison between:
- Domain-driven approach (engineered features from Noah's thesis)
- Data-driven approach (sequence encodings from postdoc's work)

Usage:
    # Run all experiments locally
    python scripts/run_comparison.py
    
    # Run specific models/encodings
    python scripts/run_comparison.py --models logistic_regression svm_rbf --encodings ordinal fullseq
    
    # Quick test run
    python scripts/run_comparison.py --quick
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Add parent directory to path for vep import
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from vep.config import DEFAULT_SEEDS, RESULTS_DIR, SPECIES_TRANSFER_SEEDS
from vep.training.runner import run_comparison, run_experiment, run_species_transfer_comparison
from vep.models.registry import AVAILABLE_MODELS


def main():
    parser = argparse.ArgumentParser(
        description='Run VEP comparison experiments',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        '--models',
        nargs='+',
        default=['logistic_regression', 'svm_rbf', 'random_forest', 'lightgbm'],
        help='Models to evaluate',
    )
    parser.add_argument(
        '--encodings',
        nargs='+',
        default=['ordinal', 'onehot', 'fullseq', 'engineered', 'engineered_original', 'combined'],
        help='Encoding strategies to compare',
    )
    parser.add_argument(
        '--data-sources',
        nargs='+',
        default=['cleaned_nodup'],
        choices=['original', 'cleaned', 'cleaned_nodup', 'cleaned_noconflict', 'noah'],
        help='Data sources to use (default: cleaned_nodup). Can specify multiple: --data-sources cleaned_nodup noah',
    )
    parser.add_argument(
        '--outer-folds',
        type=int,
        default=5,
        help='Number of outer CV folds',
    )
    parser.add_argument(
        '--inner-folds',
        type=int,
        default=5,
        help='Number of inner CV folds for hyperparameter optimization',
    )
    parser.add_argument(
        '--n-trials',
        type=int,
        default=50,
        help='Number of Optuna trials per inner fold',
    )
    parser.add_argument(
        '--seeds',
        nargs='+',
        type=int,
        default=None,
        help='Random seeds (default: 5 seeds from config)',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for results',
    )
    parser.add_argument(
        '--n-jobs',
        type=int,
        default=-1,
        help='Number of parallel jobs (-1 for all cores)',
    )
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Quick test run (1 seed, 10 trials, 3 folds)',
    )
    parser.add_argument(
        '--species-transfer',
        action='store_true',
        help='Run species transfer experiment (human-only vs mouse-only vs mixed)',
    )
    parser.add_argument(
        '--save-models',
        action='store_true',
        help='Save trained models (joblib) for each outer fold',
    )
    parser.add_argument(
        '--feature-importance',
        action='store_true',
        help='Compute SHAP / built-in feature importance for tree-based models',
    )
    parser.add_argument(
        '--verbose',
        type=int,
        default=1,
        help='Verbosity level (0-2)',
    )
    
    args = parser.parse_args()
    
    # Expand "all" keyword for models
    if 'all' in args.models:
        args.models = list(AVAILABLE_MODELS.keys())
    
    # Expand "all" keyword for encodings
    if 'all' in args.encodings:
        args.encodings = ['ordinal', 'onehot', 'fullseq', 'engineered', 'engineered_original', 'combined']
    
    # Apply quick settings
    if args.quick:
        args.seeds = [42]
        args.n_trials = 10
        args.outer_folds = 3
        args.inner_folds = 3
        print("Quick mode: 1 seed, 10 trials, 3 folds")
    
    # Run species transfer experiment if requested
    if args.species_transfer:
        print("\n" + "="*70)
        print("VEP SPECIES TRANSFER EXPERIMENT")
        print("="*70)
        print(f"Testing hypothesis: Does mouse data improve human prediction?")
        print(f"Models:     {args.models}")
        print(f"Encodings:  {args.encodings}")
        print(f"Datasets:   {args.data_sources}")
        print(f"Seeds:      {args.seeds or SPECIES_TRANSFER_SEEDS} (10 for robustness)")
        print("="*70 + "\n")
        
        for data_source in args.data_sources:
            summary = run_species_transfer_comparison(
                models=args.models,
                encodings=args.encodings,
                data_source=data_source,
                n_outer_folds=args.outer_folds,
                n_inner_folds=args.inner_folds,
                n_trials=args.n_trials,
                seeds=args.seeds,
                output_dir=args.output_dir,
                n_jobs=args.n_jobs,
                verbose=args.verbose,
                save_models=args.save_models,
                compute_feature_importance=args.feature_importance,
            )
        return
    
    print("\n" + "="*70)
    print("VEP COMPARISON STUDY")
    print("="*70)
    print(f"Models:     {args.models}")
    print(f"Encodings:  {args.encodings}")
    print(f"Datasets:   {args.data_sources}")
    print(f"CV:         {args.outer_folds} outer x {args.inner_folds} inner folds")
    print(f"HP trials:  {args.n_trials}")
    print(f"Seeds:      {args.seeds or DEFAULT_SEEDS}")
    print("="*70 + "\n")
    
    # Run comparison across all data sources
    all_summaries = []
    for data_source in args.data_sources:
        print(f"\n{'='*70}")
        print(f"Running experiments on: {data_source.upper()}")
        print(f"{'='*70}\n")
        
        summary = run_comparison(
            models=args.models,
            encodings=args.encodings,
            data_source=data_source,
            n_outer_folds=args.outer_folds,
            n_inner_folds=args.inner_folds,
            n_trials=args.n_trials,
            seeds=args.seeds,
            output_dir=args.output_dir,
            n_jobs=args.n_jobs,
            verbose=args.verbose,
            save_models=args.save_models,
            compute_feature_importance=args.feature_importance,
        )
        summary['dataset'] = data_source
        all_summaries.append(summary)
    
    # Combine all summaries
    summary = pd.concat(all_summaries, ignore_index=True)
    
    # Print final summary
    print("\n" + "="*70)
    print("FINAL RESULTS (sorted by mean F1)")
    print("="*70)
    
    # Sort by mean F1
    summary_sorted = summary.sort_values('mean_f1', ascending=False)
    print(summary_sorted[['dataset', 'model', 'encoding', 'mean_f1', 'std_f1', 'n_features']].to_string(index=False))
    
    # Check if we have valid results
    valid_results = summary.dropna(subset=['mean_f1'])
    if len(valid_results) == 0:
        print("\n⚠ No valid results - all experiments failed. Check errors above.")
        return
    
    # Best model per encoding
    print("\n" + "-"*70)
    print("Best model per encoding:")
    print("-"*70)
    for encoding in args.encodings:
        enc_results = valid_results[valid_results['encoding'] == encoding]
        if len(enc_results) > 0:
            best = enc_results.loc[enc_results['mean_f1'].idxmax()]
            print(f"  {encoding:12s}: {best['model']:20s} F1={best['mean_f1']:.4f} ± {best['std_f1']:.4f}")
        else:
            print(f"  {encoding:12s}: No valid results")
    
    # Domain vs Data-driven comparison
    print("\n" + "-"*70)
    print("Domain-driven vs Data-driven:")
    print("-"*70)
    
    domain_results = valid_results[valid_results['encoding'] == 'engineered']
    data_results = valid_results[valid_results['encoding'].isin(['ordinal', 'onehot', 'fullseq'])]
    
    if len(domain_results) > 0 and len(data_results) > 0:
        best_domain = domain_results.loc[domain_results['mean_f1'].idxmax()]
        best_data = data_results.loc[data_results['mean_f1'].idxmax()]
        
        print(f"  Best domain-driven:  {best_domain['model']:20s} F1={best_domain['mean_f1']:.4f}")
        print(f"  Best data-driven:    {best_data['model']:20s} ({best_data['encoding']}) F1={best_data['mean_f1']:.4f}")
        
        diff = best_data['mean_f1'] - best_domain['mean_f1']
        winner = "Data-driven" if diff > 0 else "Domain-driven"
        print(f"\n  Winner: {winner} (difference: {abs(diff):.4f})")
    else:
        print("  Insufficient results for comparison")
    
    # Save final combined summary
    from pathlib import Path
    output_dir = Path(args.output_dir) if args.output_dir else Path('results/comparison')
    final_summary_file = output_dir / 'comparison_summary_all_datasets.csv'
    summary.to_csv(final_summary_file, index=False)
    print(f"\n💾 Final combined summary saved to: {final_summary_file}")
    print("="*70)


if __name__ == '__main__':
    main()
