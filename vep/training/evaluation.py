"""
Evaluation metrics and result aggregation.

This module provides functions to compute metrics and aggregate results
across multiple experiments for comparison.
"""

from dataclasses import dataclass
from typing import Optional
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
)

from vep.config import LABEL_NAMES


# =============================================================================
# METRIC COMPUTATION
# =============================================================================

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = 'macro',
) -> dict:
    """
    Compute classification metrics.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    average : str
        Averaging strategy: 'macro', 'micro', 'weighted'
    
    Returns
    -------
    dict
        Dictionary of metrics
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'f1': f1_score(y_true, y_pred, average=average),
        'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'f1_per_class': f1_score(y_true, y_pred, average=None).tolist(),
        'precision_per_class': precision_score(y_true, y_pred, average=None, zero_division=0).tolist(),
        'recall_per_class': recall_score(y_true, y_pred, average=None, zero_division=0).tolist(),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
    }


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    """
    Compute per-class metrics as a DataFrame.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    
    Returns
    -------
    pd.DataFrame
        Metrics per class
    """
    report = classification_report(y_true, y_pred, output_dict=True)
    
    # Convert to DataFrame
    rows = []
    for label_int in sorted(set(y_true) | set(y_pred)):
        label_name = LABEL_NAMES.get(int(label_int), str(label_int))
        key = str(int(label_int))
        if key in report:
            rows.append({
                'class': label_name,
                'precision': report[key]['precision'],
                'recall': report[key]['recall'],
                'f1-score': report[key]['f1-score'],
                'support': report[key]['support'],
            })
    
    return pd.DataFrame(rows)


# =============================================================================
# RESULT AGGREGATION
# =============================================================================

def aggregate_results(
    results_dir: str | Path,
    output_file: Optional[str | Path] = None,
) -> pd.DataFrame:
    """
    Aggregate results from multiple JSON files into a summary DataFrame.
    
    Parameters
    ----------
    results_dir : str or Path
        Directory containing result JSON files
    output_file : str or Path, optional
        Path to save aggregated CSV
    
    Returns
    -------
    pd.DataFrame
        Aggregated results
    """
    results_dir = Path(results_dir)
    
    rows = []
    for json_file in results_dir.glob('**/*.json'):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            rows.append({
                'file': str(json_file.relative_to(results_dir)),
                'model': data.get('model_name', 'unknown'),
                'encoding': data.get('encoding', 'unknown'),
                'dataset': data.get('dataset_name', 'unknown'),
                'mean_f1': data.get('overall_mean_f1', np.nan),
                'std_f1': data.get('overall_std_f1', np.nan),
                'n_samples': data.get('n_samples', np.nan),
                'n_features': data.get('n_features', np.nan),
                'n_seeds': data.get('n_seeds', np.nan),
                'timestamp': data.get('timestamp', ''),
            })
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Warning: Could not parse {json_file}: {e}")
    
    df = pd.DataFrame(rows)
    
    if output_file:
        df.to_csv(output_file, index=False)
    
    return df


def compare_approaches(
    domain_driven_results: pd.DataFrame,
    data_driven_results: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare domain-driven and data-driven approaches.
    
    Parameters
    ----------
    domain_driven_results : pd.DataFrame
        Results from domain-driven (engineered features) approach
    data_driven_results : pd.DataFrame
        Results from data-driven (sequence encoding) approach
    
    Returns
    -------
    pd.DataFrame
        Comparison table with differences
    """
    # Merge on model and dataset
    domain_driven_results = domain_driven_results.copy()
    data_driven_results = data_driven_results.copy()
    
    domain_driven_results['approach'] = 'domain_driven'
    data_driven_results['approach'] = 'data_driven'
    
    combined = pd.concat([domain_driven_results, data_driven_results], ignore_index=True)
    
    # Pivot for comparison
    pivot = combined.pivot_table(
        index=['model', 'dataset'],
        columns='approach',
        values='mean_f1',
        aggfunc='first'
    ).reset_index()
    
    # Compute difference
    if 'domain_driven' in pivot.columns and 'data_driven' in pivot.columns:
        pivot['difference'] = pivot['data_driven'] - pivot['domain_driven']
        pivot['better_approach'] = np.where(
            pivot['difference'] > 0, 'data_driven', 'domain_driven'
        )
    
    return pivot


# =============================================================================
# STATISTICAL TESTS
# =============================================================================

def paired_comparison_test(
    scores_a: list[float],
    scores_b: list[float],
    test: str = 'wilcoxon',
) -> dict:
    """
    Perform paired statistical test between two sets of scores.
    
    Parameters
    ----------
    scores_a : list[float]
        Scores from first model/approach
    scores_b : list[float]
        Scores from second model/approach
    test : str
        Test type: 'wilcoxon', 'ttest', 'permutation'
    
    Returns
    -------
    dict
        Test statistic and p-value
    """
    from scipy import stats
    
    scores_a = np.array(scores_a)
    scores_b = np.array(scores_b)
    
    if len(scores_a) != len(scores_b):
        raise ValueError("Score arrays must have the same length for paired test")
    
    if test == 'wilcoxon':
        stat, p_value = stats.wilcoxon(scores_a, scores_b)
    elif test == 'ttest':
        stat, p_value = stats.ttest_rel(scores_a, scores_b)
    else:
        raise ValueError(f"Unknown test: {test}")
    
    return {
        'test': test,
        'statistic': float(stat),
        'p_value': float(p_value),
        'mean_a': float(np.mean(scores_a)),
        'mean_b': float(np.mean(scores_b)),
        'mean_difference': float(np.mean(scores_b - scores_a)),
        'significant_at_05': p_value < 0.05,
        'significant_at_01': p_value < 0.01,
    }
