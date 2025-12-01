"""
Helper functions for analyzing detailed optimization results.

This module provides utilities to load and analyze the comprehensive
results saved by hyperparameter_optimization.py.
"""

import os
import json
import pickle
from glob import glob
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_cv_results(encoding: str, model: str, results_dir: str = None) -> pd.DataFrame:
    """Load all cross-validation results for a model × encoding combination.
    
    Parameters:
    -----------
    encoding : str
        Encoding name (e.g., 'Ordinal', 'One-Hot', 'Full Sequence')
    model : str
        Model name (e.g., 'Logistic Regression', 'SVM (RBF)')
    results_dir : str
        Base directory containing detailed results. If None, uses experiments/detailed_results
    
    Returns:
    --------
    DataFrame with columns: seed, fold_idx, sample_idx, true_label, predicted_label
    """
    if results_dir is None:
        # Default to experiments/detailed_results
        script_dir = os.path.dirname(os.path.abspath(__file__))
        results_dir = os.path.join(script_dir, 'detailed_results')
    
    model_dir = os.path.join(results_dir, encoding.replace(' ', '_'), model.replace(' ', '_'))
    cv_files = sorted(glob(os.path.join(model_dir, 'cv_results_seed*.npz')))
    
    if not cv_files:
        raise FileNotFoundError(f"No CV results found in {model_dir}")
    
    all_data = []
    
    for file in cv_files:
        data = np.load(file, allow_pickle=True)
        seed = int(data['seed'])
        
        # Create dataframe for this seed
        df = pd.DataFrame({
            'seed': seed,
            'fold_idx': [idx[0] for idx in data['fold_indices']],
            'sample_idx': [idx[1] for idx in data['fold_indices']],
            'true_label': data['true_labels'],
            'predicted_label': data['predictions']
        })
        all_data.append(df)
    
    return pd.concat(all_data, ignore_index=True)


def load_aggregated_results(encoding: str, model: str, results_dir: str = None) -> Dict:
    """Load aggregated results for a model × encoding combination.
    
    Parameters:
    -----------
    encoding : str
        Encoding name
    model : str
        Model name
    results_dir : str
        Base directory containing detailed results. If None, uses experiments/detailed_results
    
    Returns:
    --------
    Dictionary with aggregated metrics
    """
    if results_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        results_dir = os.path.join(script_dir, 'detailed_results')
    
    model_dir = os.path.join(results_dir, encoding.replace(' ', '_'), model.replace(' ', '_'))
    json_file = os.path.join(model_dir, 'aggregated_results.json')
    
    if not os.path.exists(json_file):
        raise FileNotFoundError(f"No aggregated results found: {json_file}")
    
    with open(json_file, 'r') as f:
        return json.load(f)


def load_optuna_study(encoding: str, model: str, studies_dir: str = None):
    """Load Optuna study object for a model × encoding combination.
    
    Parameters:
    -----------
    encoding : str
        Encoding name
    model : str
        Model name
    studies_dir : str
        Base directory containing Optuna studies. If None, uses experiments/optuna_studies
    
    Returns:
    --------
    Optuna Study object
    """
    if studies_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        studies_dir = os.path.join(script_dir, 'optuna_studies')
    
    study_dir = os.path.join(studies_dir, encoding.replace(' ', '_'))
    study_file = os.path.join(study_dir, f"{model.replace(' ', '_')}_study.pkl")
    
    if not os.path.exists(study_file):
        raise FileNotFoundError(f"No study found: {study_file}")
    
    with open(study_file, 'rb') as f:
        return pickle.load(f)


def analyze_prediction_consistency(encoding: str, model: str, results_dir: str = None) -> pd.DataFrame:
    """Analyze prediction consistency across seeds.
    
    Parameters:
    -----------
    encoding : str
        Encoding name
    model : str
        Model name
    results_dir : str
        Base directory containing detailed results. If None, uses experiments/detailed_results
    
    Returns:
    --------
    DataFrame with columns: sample_idx, true_label, n_unique_predictions, 
                           prediction_agreement, most_common_prediction
    """
    df = load_cv_results(encoding, model, results_dir)
    
    # Group by sample
    consistency = df.groupby('sample_idx').agg({
        'true_label': 'first',
        'predicted_label': lambda x: x.nunique(),  # Number of unique predictions
    }).rename(columns={'predicted_label': 'n_unique_predictions'})
    
    # Calculate agreement rate
    n_seeds = df['seed'].nunique()
    
    def calc_agreement(group):
        counts = group['predicted_label'].value_counts()
        return counts.iloc[0] / len(group) if len(counts) > 0 else 0
    
    def get_most_common(group):
        return group['predicted_label'].mode()[0] if len(group) > 0 else -1
    
    consistency['prediction_agreement'] = df.groupby('sample_idx').apply(calc_agreement)
    consistency['most_common_prediction'] = df.groupby('sample_idx').apply(get_most_common)
    
    return consistency.reset_index()


def compare_models(encoding: str, models: List[str], results_dir: str = None) -> pd.DataFrame:
    """Compare multiple models on the same encoding.
    
    Parameters:
    -----------
    encoding : str
        Encoding name
    models : list of str
        List of model names to compare
    results_dir : str
        Base directory containing detailed results. If None, uses experiments/detailed_results
    
    Returns:
    --------
    DataFrame with comparison metrics
    """
    comparison_data = []
    
    for model in models:
        try:
            agg = load_aggregated_results(encoding, model, results_dir)
            
            row = {
                'model': model,
                'mean_f1': agg['mean_f1_macro'],
                'std_f1': agg['std_f1_macro'],
                'mean_fold_score': agg['mean_fold_score'],
                'std_fold_score': agg['std_fold_score']
            }
            
            # Add per-class F1 scores
            for i, class_name in enumerate(['loss-of-function', 'no-net-effect', 'gain-of-function']):
                row[f'f1_{class_name}'] = agg['per_class_metrics']['f1_score'][i]
            
            comparison_data.append(row)
        except FileNotFoundError:
            print(f"Warning: No results found for {model}")
    
    return pd.DataFrame(comparison_data)


def plot_confusion_matrix(encoding: str, model: str, results_dir: str = None, 
                          class_names: List[str] = None):
    """Plot confusion matrix for a model.
    
    Parameters:
    -----------
    encoding : str
        Encoding name
    model : str
        Model name
    results_dir : str
        Base directory containing detailed results. If None, uses experiments/detailed_results
    class_names : list of str, optional
        Class labels for display
    """
    if class_names is None:
        class_names = ['Loss-of-function', 'No-net-effect', 'Gain-of-function']
    
    agg = load_aggregated_results(encoding, model, results_dir)
    conf_matrix = np.array(agg['confusion_matrix'])
    
    # Normalize
    conf_matrix_norm = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Raw counts
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=ax1)
    ax1.set_title(f'{model} - {encoding}\nConfusion Matrix (Counts)')
    ax1.set_ylabel('True Label')
    ax1.set_xlabel('Predicted Label')
    
    # Normalized
    sns.heatmap(conf_matrix_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax2)
    ax2.set_title(f'{model} - {encoding}\nConfusion Matrix (Normalized)')
    ax2.set_ylabel('True Label')
    ax2.set_xlabel('Predicted Label')
    
    plt.tight_layout()
    return fig


def plot_seed_stability(encoding: str, model: str, results_dir: str = None):
    """Plot F1 scores across different seeds and folds.
    
    Parameters:
    -----------
    encoding : str
        Encoding name
    model : str
        Model name
    results_dir : str
        Base directory containing detailed results. If None, uses experiments/detailed_results
    """
    agg = load_aggregated_results(encoding, model, results_dir)
    
    seed_results = agg['seed_results_summary']
    
    # Create dataframe
    data = []
    for sr in seed_results:
        for fold_idx, score in enumerate(sr['fold_scores']):
            data.append({
                'seed': sr['seed'],
                'fold': fold_idx,
                'f1_score': score
            })
    
    df = pd.DataFrame(data)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Box plot by seed
    df.boxplot(column='f1_score', by='seed', ax=ax1)
    ax1.set_title(f'{model} - {encoding}\nF1 Scores by Seed')
    ax1.set_xlabel('Seed')
    ax1.set_ylabel('F1 Score')
    plt.sca(ax1)
    plt.xticks(rotation=45)
    
    # Box plot by fold
    df.boxplot(column='f1_score', by='fold', ax=ax2)
    ax2.set_title(f'{model} - {encoding}\nF1 Scores by Fold')
    ax2.set_xlabel('Fold')
    ax2.set_ylabel('F1 Score')
    
    plt.suptitle('')  # Remove automatic title
    plt.tight_layout()
    return fig


def find_difficult_samples(encoding: str, model: str, results_dir: str = None,
                           threshold: float = 0.5) -> pd.DataFrame:
    """Find samples that are inconsistently predicted across seeds.
    
    Parameters:
    -----------
    encoding : str
        Encoding name
    model : str
        Model name
    results_dir : str
        Base directory containing detailed results. If None, uses experiments/detailed_results
    threshold : float
        Agreement threshold (samples with agreement < threshold are returned)
    
    Returns:
    --------
    DataFrame with difficult samples
    """
    consistency = analyze_prediction_consistency(encoding, model, results_dir)
    
    difficult = consistency[consistency['prediction_agreement'] < threshold].copy()
    difficult['is_correct'] = difficult['true_label'] == difficult['most_common_prediction']
    
    return difficult.sort_values('prediction_agreement')


def get_hyperparameter_importance(encoding: str, model: str, studies_dir: str = None,
                                  top_n: int = None) -> pd.DataFrame:
    """Get hyperparameter importance from Optuna study.
    
    Parameters:
    -----------
    encoding : str
        Encoding name
    model : str
        Model name
    studies_dir : str
        Base directory containing Optuna studies. If None, uses experiments/optuna_studies
    top_n : int, optional
        Return only top N most important parameters
    
    Returns:
    --------
    DataFrame with hyperparameter importances
    """
    from optuna.importance import get_param_importances
    
    study = load_optuna_study(encoding, model, studies_dir)
    importances = get_param_importances(study)
    
    df = pd.DataFrame([
        {'parameter': param, 'importance': imp}
        for param, imp in importances.items()
    ]).sort_values('importance', ascending=False)
    
    if top_n is not None:
        df = df.head(top_n)
    
    return df


def export_predictions_to_csv(encoding: str, model: str, output_file: str,
                               results_dir: str = None):
    """Export all predictions to CSV for external analysis.
    
    Parameters:
    -----------
    encoding : str
        Encoding name
    model : str
        Model name
    output_file : str
        Output CSV file path
    results_dir : str
        Base directory containing detailed results. If None, uses experiments/detailed_results
    """
    df = load_cv_results(encoding, model, results_dir)
    
    # Add correctness column
    df['is_correct'] = df['true_label'] == df['predicted_label']
    
    # Add class names
    class_map = {0: 'loss-of-function', 1: 'no-net-effect', 2: 'gain-of-function'}
    df['true_class'] = df['true_label'].map(class_map)
    df['predicted_class'] = df['predicted_label'].map(class_map)
    
    df.to_csv(output_file, index=False)
    print(f"Exported {len(df)} predictions to {output_file}")


# Example usage
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze optimization results")
    parser.add_argument('--encoding', type=str, required=True, help='Encoding name')
    parser.add_argument('--model', type=str, required=True, help='Model name')
    parser.add_argument('--action', type=str, required=True,
                       choices=['consistency', 'confusion', 'stability', 'difficult', 'importance', 'export'],
                       help='Analysis to perform')
    parser.add_argument('--output', type=str, help='Output file (for export action)')
    
    args = parser.parse_args()
    
    if args.action == 'consistency':
        consistency = analyze_prediction_consistency(args.encoding, args.model)
        print(consistency)
        print(f"\nSamples with 100% agreement: {(consistency['prediction_agreement'] == 1.0).sum()}")
        print(f"Samples with <80% agreement: {(consistency['prediction_agreement'] < 0.8).sum()}")
    
    elif args.action == 'confusion':
        fig = plot_confusion_matrix(args.encoding, args.model)
        plt.show()
    
    elif args.action == 'stability':
        fig = plot_seed_stability(args.encoding, args.model)
        plt.show()
    
    elif args.action == 'difficult':
        difficult = find_difficult_samples(args.encoding, args.model)
        print(f"Found {len(difficult)} difficult samples:")
        print(difficult)
    
    elif args.action == 'importance':
        importance = get_hyperparameter_importance(args.encoding, args.model)
        print("Hyperparameter importance:")
        print(importance)
    
    elif args.action == 'export':
        if not args.output:
            args.output = f"{args.encoding}_{args.model}_predictions.csv"
        export_predictions_to_csv(args.encoding, args.model, args.output)
