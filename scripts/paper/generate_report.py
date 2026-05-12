#!/usr/bin/env python
"""
Generate an HTML report for VEP comparison study using matplotlib.

This script creates a self-contained HTML report with:
- Complete introduction based on the ENaC VEP project
- Clear explanation of datasets and encodings
- Matplotlib-generated static figures
- Statistical tests and effect sizes
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import warnings
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from scipy import stats

# Suppress warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 100
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9


# =============================================================================
# CONSTANTS
# =============================================================================

ENCODING_LABELS = {
    'ordinal': 'Ordinal',
    'onehot': 'One-Hot',
    'fullseq': 'Full Sequence',
    'engineered': 'Engineered',
    'engineered_original': "Noah's Original Features",
    'combined': 'Features',
}

ENCODING_DESCRIPTIONS = {
    'ordinal': 'Simple integer encoding: position + wild-type AA + variant AA + species (4 features)',
    'onehot': 'One-hot encoded amino acids at mutation site (45 features)',
    'fullseq': 'Integer-encoded full mutant protein sequence (699 features)',
    'engineered': 'Domain knowledge features: AA properties, BLOSUM scores, structural features (37 features)',
    'engineered_original': "Noah's exact 31 features: AA properties (16), AA changes (8), BLOSUM62 (1), aligned position (1), PDB structural features (5)",
    'combined': "Deduplicated feature encoding: 50 features (33 physicochemical, 8 structural, 9 sequential/evolutionary)",
}

MODEL_LABELS = {
    'logistic_regression': 'Logistic Regression',
    'svm_linear': 'SVM (Linear)',
    'svm_rbf': 'SVM (RBF)',
    'random_forest': 'Random Forest',
    'lightgbm': 'LightGBM',
    'knn': 'K-Nearest Neighbors',
    'xgboost': 'XGBoost',
    'catboost': 'CatBoost',
    'mlp': 'MLP Neural Network',
    'gaussian_nb': 'Gaussian Naive Bayes',
}

DATASET_LABELS = {
    'noah': "Noah's Dataset",
    'cleaned_nodup': 'Cleaned Dataset',
}

# Colors
ENCODING_COLORS = {
    'ordinal': '#1f77b4',
    'onehot': '#ff7f0e',
    'fullseq': '#2ca02c',
    'engineered': '#d62728',
    'engineered_original': '#9467bd',
    'combined': '#17becf',
}

MODEL_COLORS = {
    'logistic_regression': '#1f77b4',
    'svm_linear': '#ff7f0e',
    'svm_rbf': '#2ca02c',
    'random_forest': '#d62728',
    'lightgbm': '#9467bd',
    'knn': '#8c564b',
    'xgboost': '#e377c2',
    'catboost': '#7f7f7f',
    'mlp': '#bcbd22',
    'gaussian_nb': '#17becf',
}

# Canonical ordering: controls display order in plots and tables.
# Models/encodings not in this list are appended alphabetically.
MODEL_ORDER = list(MODEL_LABELS.keys())
ENCODING_ORDER = list(ENCODING_LABELS.keys())

MODEL_ABBREV = {
    'logistic_regression': 'LogReg',
    'svm_linear': 'SVM-L',
    'svm_rbf': 'SVM-R',
    'random_forest': 'RF',
    'lightgbm': 'LGBM',
    'knn': 'KNN',
    'xgboost': 'XGB',
    'catboost': 'CB',
    'mlp': 'MLP',
    'gaussian_nb': 'GNB',
}

ENCODING_ABBREV = {
    'ordinal': 'Ord',
    'onehot': 'OH',
    'fullseq': 'FullSeq',
    'engineered': 'Eng',
    'engineered_original': 'EngOrig',
    'combined': 'Feat',
}


def _sorted_keys(keys: list[str], canonical_order: list[str]) -> list[str]:
    """Sort *keys* according to *canonical_order*; unknowns appended alphabetically."""
    order_map = {k: i for i, k in enumerate(canonical_order)}
    return sorted(keys, key=lambda k: (order_map.get(k, len(canonical_order)), k))


# =============================================================================
# DATA LOADING
# =============================================================================

def load_summary_data(csv_path: Path) -> pd.DataFrame:
    """Load the comparison summary CSV."""
    if not isinstance(csv_path, Path):
        raise TypeError(f"csv_path must be Path, got {type(csv_path)}")
    if not csv_path.exists():
        raise FileNotFoundError(f"Summary CSV not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    df['model_label'] = df['model'].map(MODEL_LABELS)
    df['encoding_label'] = df['encoding'].map(ENCODING_LABELS)
    df['dataset_label'] = df['dataset'].map(DATASET_LABELS)
    
    return df


def load_per_seed_data(results_dir: Path) -> pd.DataFrame:
    """Load per-seed F1 scores from JSON files."""
    if not isinstance(results_dir, Path):
        raise TypeError(f"results_dir must be Path, got {type(results_dir)}")
    
    rows = []
    for json_file in results_dir.glob('*.json'):
        with open(json_file, 'r') as f:
            data = json.load(f)
        
        per_seed_f1 = data.get('per_seed_f1', [])
        for i, f1 in enumerate(per_seed_f1):
            rows.append({
                'model': data['model_name'],
                'encoding': data['encoding'],
                'dataset': data['dataset_name'],
                'seed_idx': i,
                'f1': f1,
            })
    
    return pd.DataFrame(rows)


# =============================================================================
# FEATURE IMPORTANCE DATA LOADING
# =============================================================================

# Encodings with meaningful, interpretable feature names
_INTERPRETABLE_ENCODINGS = {'engineered', 'engineered_original', 'combined'}

IMPORTANCE_METHOD_LABELS = {
    'shap': 'SHAP',
    'coefficient': 'Coefficient',
    'permutation': 'Permutation',
    'builtin': 'Built-in',
}


def load_feature_importance_data(
    results_dir: Path,
    filter_interpretable: bool = True,
) -> list[dict]:
    """
    Load feature importance JSON files from the results directory.

    Parameters
    ----------
    results_dir : Path
        Directory containing ``*_importance.json`` files.
    filter_interpretable : bool
        If True, only return results for encodings with named features
        (engineered, engineered_original, combined).

    Returns
    -------
    list[dict]
        Each dict has keys: model_name, encoding, method, n_folds,
        feature_names, importance_mean, importance_std.
    """
    if not isinstance(results_dir, Path):
        raise TypeError(f"results_dir must be Path, got {type(results_dir)}")

    records: list[dict] = []
    for json_file in sorted(results_dir.glob('*_importance.json')):
        # Skip species-transfer importance files (handled separately)
        if json_file.name.startswith('species_transfer_'):
            continue
        with open(json_file, 'r') as f:
            data = json.load(f)

        encoding = data.get('encoding', '')
        if filter_interpretable and encoding not in _INTERPRETABLE_ENCODINGS:
            continue

        records.append({
            'model_name': data['model_name'],
            'encoding': encoding,
            'method': data.get('method', 'unknown'),
            'n_folds': data.get('n_folds', 0),
            'feature_names': data['feature_names'],
            'importance_mean': np.array(data['importance_mean']),
            'importance_std': np.array(data['importance_std']),
        })

    return records


# =============================================================================
# SPECIES TRANSFER DATA LOADING
# =============================================================================

def load_species_transfer_data(results_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    """
    Load species transfer experiment results from JSON files.
    
    Parameters
    ----------
    results_dir : Path
        Directory containing species transfer JSON results
    
    Returns
    -------
    tuple
        (summary_df, raw_results) where summary_df has per-experiment stats
        and raw_results has full JSON data for detailed analysis
    """
    if not isinstance(results_dir, Path):
        results_dir = Path(results_dir)
    
    # Handle both cases: results_dir is parent dir or species_transfer dir itself
    if results_dir.name == 'species_transfer':
        species_transfer_dir = results_dir
    else:
        species_transfer_dir = results_dir / 'species_transfer'
    
    if not species_transfer_dir.exists():
        return pd.DataFrame(), []
    
    rows = []
    raw_results = []
    
    for json_file in species_transfer_dir.glob('species_transfer_*.json'):
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            raw_results.append(data)
            
            rows.append({
                'model': data['model_name'],
                'encoding': data['encoding'],
                'dataset': data['dataset_name'],
                'human_only_f1': data['human_only_mean_f1'],
                'human_only_std': data['human_only_std_f1'],
                'mouse_only_f1': data['mouse_only_mean_f1'],
                'mouse_only_std': data['mouse_only_std_f1'],
                'mixed_f1': data['mixed_mean_f1'],
                'mixed_std': data['mixed_std_f1'],
                'n_human': data['n_human_samples'],
                'n_mouse': data['n_mouse_samples'],
                'n_seeds': data['n_seeds'],
                # Per-seed scores for statistical tests
                'human_only_scores': data['human_only_per_seed_f1'],
                'mouse_only_scores': data['mouse_only_per_seed_f1'],
                'mixed_scores': data['mixed_per_seed_f1'],
            })
        except (json.JSONDecodeError, KeyError) as e:
            print(f"Warning: Could not parse {json_file}: {e}")
    
    df = pd.DataFrame(rows)
    
    # Add improvement metrics
    if len(df) > 0:
        df['mixed_vs_human'] = df['mixed_f1'] - df['human_only_f1']
        df['mouse_transfer_gap'] = df['human_only_f1'] - df['mouse_only_f1']
    
    return df, raw_results


def run_species_transfer_statistical_tests(df: pd.DataFrame) -> dict:
    """
    Run statistical tests on species transfer results.
    
    Tests the hypothesis: Does mouse data improve human prediction?
    
    Parameters
    ----------
    df : pd.DataFrame
        Species transfer summary with per-seed scores
    
    Returns
    -------
    dict
        Statistical test results
    """
    if len(df) == 0:
        return {}
    
    results = {
        'tests': [],
        'summary': {},
    }
    
    for _, row in df.iterrows():
        model = row['model']
        encoding = row['encoding']
        
        human_scores = row['human_only_scores']
        mouse_scores = row['mouse_only_scores']
        mixed_scores = row['mixed_scores']
        
        # Test: Mixed vs Human-only (main hypothesis)
        try:
            stat_mixed_human, p_mixed_human = stats.wilcoxon(mixed_scores, human_scores)
        except ValueError:
            stat_mixed_human, p_mixed_human = np.nan, np.nan
        
        # Test: Human-only vs Mouse-only (cross-species gap)
        try:
            stat_human_mouse, p_human_mouse = stats.wilcoxon(human_scores, mouse_scores)
        except ValueError:
            stat_human_mouse, p_human_mouse = np.nan, np.nan
        
        # Effect sizes (Cohen's d)
        def cohens_d(a, b):
            pooled_std = np.sqrt((np.std(a)**2 + np.std(b)**2) / 2)
            if pooled_std == 0:
                return 0
            return (np.mean(a) - np.mean(b)) / pooled_std
        
        results['tests'].append({
            'model': model,
            'encoding': encoding,
            'dataset': row['dataset'],
            'human_only_mean': np.mean(human_scores),
            'mouse_only_mean': np.mean(mouse_scores),
            'mixed_mean': np.mean(mixed_scores),
            'mixed_vs_human_diff': np.mean(mixed_scores) - np.mean(human_scores),
            'mixed_vs_human_p': p_mixed_human,
            'mixed_vs_human_significant': p_mixed_human < 0.05 if not np.isnan(p_mixed_human) else False,
            'mixed_vs_human_cohens_d': cohens_d(mixed_scores, human_scores),
            'human_vs_mouse_diff': np.mean(human_scores) - np.mean(mouse_scores),
            'human_vs_mouse_p': p_human_mouse,
            'human_vs_mouse_cohens_d': cohens_d(human_scores, mouse_scores),
        })
    
    # Summary across all experiments
    if results['tests']:
        results['summary'] = {
            'avg_mixed_vs_human': np.mean([t['mixed_vs_human_diff'] for t in results['tests']]),
            'n_significant': sum(1 for t in results['tests'] if t['mixed_vs_human_significant']),
            'n_total': len(results['tests']),
            'avg_cross_species_gap': np.mean([t['human_vs_mouse_diff'] for t in results['tests']]),
        }
    
    return results


# =============================================================================
# SPECIES TRANSFER PLOTS
# =============================================================================

def create_species_transfer_comparison_plot(df: pd.DataFrame) -> tuple[str, str]:
    """
    Create two separate plots:
    1. Overall comparison boxplots split by dataset
    2. Per-experiment bar charts split by dataset
    
    Returns tuple of (overall_plot, per_experiment_plot)
    """
    if len(df) == 0:
        return "", ""
    
    # Get unique datasets (reverse sorted so noah comes before cleaned_nodup)
    datasets = sorted(df['dataset'].unique(), reverse=True)
    n_datasets = len(datasets)
    
    # Use module-level abbreviated labels
    model_abbrev = MODEL_ABBREV
    encoding_abbrev = ENCODING_ABBREV
    
    # ========== PLOT 1: Overall comparison by dataset ==========
    fig1, axes1 = plt.subplots(1, n_datasets, figsize=(8 * n_datasets, 8))
    if n_datasets == 1:
        axes1 = [axes1]
    
    for idx, dataset in enumerate(datasets):
        ax = axes1[idx]
        
        # Get data for this dataset
        df_dataset = df[df['dataset'] == dataset]
        dataset_human = []
        dataset_mouse = []
        dataset_mixed = []
        
        for _, row in df_dataset.iterrows():
            dataset_human.extend(row['human_only_scores'])
            dataset_mouse.extend(row['mouse_only_scores'])
            dataset_mixed.extend(row['mixed_scores'])
        
        data = [dataset_human, dataset_mouse, dataset_mixed]
        labels = ['Human-only\n(baseline)', 'Mouse-only\n(transfer)', 'Mixed\n(augmented)']
        colors = ['#2ecc71', '#e74c3c', '#3498db']
        
        bp = ax.boxplot(data, labels=labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        # Add individual points
        for i, (scores, color) in enumerate(zip(data, colors)):
            x = np.random.normal(i + 1, 0.04, size=len(scores))
            ax.scatter(x, scores, alpha=0.4, color=color, edgecolors='black', s=20)
        
        # Add mean annotations
        for i, scores in enumerate(data):
            mean_val = np.mean(scores)
            ax.annotate(f'{mean_val:.3f}', xy=(i + 1, mean_val), 
                       xytext=(i + 1.25, mean_val),
                       fontsize=10, ha='left', va='center', fontweight='bold')
        
        ax.set_ylabel('Macro F1 Score', fontsize=11)
        ax.set_title(f'Species Transfer: {dataset}\n(All Models & Encodings)', fontsize=12)
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    overall_plot = fig_to_base64(fig1)
    
    # ========== PLOT 2: Per-experiment comparison by dataset ==========
    # Calculate dimensions - each dataset gets sufficient width
    experiments_per_dataset = [len(df[df['dataset'] == ds]) for ds in datasets]
    max_experiments = max(experiments_per_dataset)
    subplot_width = max(10, max_experiments * 0.3)  # At least 10 inches, or 0.3 inch per experiment
    
    fig2, axes2 = plt.subplots(1, n_datasets, figsize=(subplot_width * n_datasets, 8))
    if n_datasets == 1:
        axes2 = [axes2]
    
    for idx, dataset in enumerate(datasets):
        ax = axes2[idx]
        # Sort by all three training conditions (human, mouse, mixed) in descending order
        df_dataset = df[df['dataset'] == dataset].sort_values(
            ['human_only_f1', 'mouse_only_f1', 'mixed_f1'], 
            ascending=False
        ).reset_index(drop=True)
        
        x = np.arange(len(df_dataset))
        width = 0.25
        
        human_means = df_dataset['human_only_f1'].values
        mouse_means = df_dataset['mouse_only_f1'].values
        mixed_means = df_dataset['mixed_f1'].values
        
        ax.bar(x - width, human_means, width, label='Human-only', color='#2ecc71', alpha=0.8)
        ax.bar(x, mouse_means, width, label='Mouse-only', color='#e74c3c', alpha=0.8)
        ax.bar(x + width, mixed_means, width, label='Mixed', color='#3498db', alpha=0.8)
        
        # Error bars
        ax.errorbar(x - width, human_means, yerr=df_dataset['human_only_std'], fmt='none', color='black', capsize=3)
        ax.errorbar(x, mouse_means, yerr=df_dataset['mouse_only_std'], fmt='none', color='black', capsize=3)
        ax.errorbar(x + width, mixed_means, yerr=df_dataset['mixed_std'], fmt='none', color='black', capsize=3)
        
        plot_labels = [f"{model_abbrev.get(row['model'], row['model'])}\n{encoding_abbrev.get(row['encoding'], row['encoding'])}" 
                  for _, row in df_dataset.iterrows()]
        ax.set_xticks(x)
        ax.set_xticklabels(plot_labels, fontsize=7, rotation=90, ha='center')
        ax.set_ylabel('Macro F1 Score', fontsize=11)
        ax.set_title(f'Dataset: {dataset}', fontsize=12)
        if idx == 0:
            ax.legend(loc='upper right', fontsize=9)
        ax.grid(axis='y', alpha=0.3)
    
    plt.subplots_adjust(bottom=0.15, wspace=0.25)
    plt.tight_layout()
    per_experiment_plot = fig_to_base64(fig2)
    
    return overall_plot, per_experiment_plot


def create_species_transfer_improvement_plot(df: pd.DataFrame, stats: dict) -> str:
    """Create plot showing improvement from adding mouse data, split by dataset with encoding delimiters."""
    if len(df) == 0:
        return ""
    
    # Get unique datasets (sorted, reversed so cleaned_nodup on left, noah on right)
    datasets = sorted(df['dataset'].unique(), reverse=True)
    n_datasets = len(datasets)
    
    # Calculate figure dimensions
    max_experiments = max(len(df[df['dataset'] == ds]) for ds in datasets)
    fig_height = max(8, max_experiments * 0.35)
    fig_width = 10 * n_datasets
    
    fig, axes = plt.subplots(1, n_datasets, figsize=(fig_width, fig_height), squeeze=False)
    axes = axes[0]  # Get the row of axes
    
    # Process each dataset
    for idx, dataset in enumerate(datasets):
        ax = axes[idx]
        
        # Sort by encoding then model for better grouping
        df_dataset = df[df['dataset'] == dataset].sort_values(['encoding', 'model']).reset_index(drop=True)
        
        # Calculate improvement for each experiment
        improvements = df_dataset['mixed_vs_human'].values
        labels = [f"{row['model']}\n{row['encoding']}" for _, row in df_dataset.iterrows()]
        colors = ['#2ecc71' if imp > 0 else '#e74c3c' for imp in improvements]
        
        bars = ax.barh(range(len(improvements)), improvements, color=colors, alpha=0.8)
        
        # Add value labels
        for i, (bar, imp) in enumerate(zip(bars, improvements)):
            label = f'{imp:+.4f}'
            x_pos = imp + 0.002 if imp > 0 else imp - 0.002
            ha = 'left' if imp > 0 else 'right'
            ax.annotate(label, (x_pos, i), va='center', ha=ha, fontsize=7)
        
        # Add horizontal delimiter lines between encodings
        prev_encoding = None
        for i, row in df_dataset.iterrows():
            if prev_encoding is not None and row['encoding'] != prev_encoding:
                # Draw horizontal line between encoding groups
                ax.axhline(y=i - 0.5, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
            prev_encoding = row['encoding']
        
        ax.set_yticks(range(len(improvements)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
        ax.set_xlabel('F1 Score Change (Mixed - Human-only)', fontsize=10)
        ax.set_title(f'Dataset: {dataset}\n(Positive = Mouse data helps)', fontsize=11)
        ax.grid(axis='x', alpha=0.3)
        
        # Add summary annotation
        avg_improvement = np.mean(improvements)
        ax.annotate(f'Avg: {avg_improvement:+.4f}', 
                    xy=(0.98, 0.02), xycoords='axes fraction',
                    ha='right', va='bottom', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    return fig_to_base64(fig)


# =============================================================================
# DATASET COMPARISON ANALYSIS
# =============================================================================

def load_and_compare_datasets() -> dict:
    """
    Load Noah's and Cleaned datasets and perform detailed comparison.
    
    Returns
    -------
    dict
        Comparison results including:
        - Similarity metrics between datasets
        - Unique entries in each dataset
        - Common entries
        - Statistical comparisons
    """
    # Define file paths
    project_root = Path(__file__).parent.parent.parent
    noah_file = project_root / "data" / "processed" / "noah_cleaned.csv"
    cleaned_nodup_file = project_root / "data" / "processed" / "cleaned_mutations_nodup.csv"
    
    # Store file names for reporting
    noah_file_name = str(noah_file.relative_to(project_root))
    cleaned_file_name = str(cleaned_nodup_file.relative_to(project_root))
    
    # Load Noah's dataset
    noah_df = pd.read_csv(noah_file, sep=';')
    if noah_df['effect'].dtype in ['int64', 'int32']:
        label_map = {0: 'loss-of-function', 1: 'no-net-effect', 2: 'gain-of-function'}
        noah_df['effect'] = noah_df['effect'].map(label_map)
    
    # Load cleaned dataset (no duplicates)
    cleaned_df = pd.read_csv(cleaned_nodup_file, sep=';')
    
    # Standardize amino acids for both datasets
    for col in ['wildtype_aa', 'variant_aa']:
        if col in noah_df.columns:
            noah_df[col] = noah_df[col].str.upper().str.strip()
        if col in cleaned_df.columns:
            cleaned_df[col] = cleaned_df[col].str.upper().str.strip()
    
    # Remove duplicates from both datasets for fair comparison
    def create_mutation_key(row):
        """Create unique key for a mutation (excluding effect to detect duplicates with different effects)."""
        return (
            row['species'].lower().strip(),
            row['protein_subunit'].lower().strip(),
            int(row['mutation_position']),
            row['wildtype_aa'].upper().strip(),
            row['variant_aa'].upper().strip(),
        )
    
    # Check for duplicates
    noah_df['mutation_key'] = noah_df.apply(create_mutation_key, axis=1)
    cleaned_df['mutation_key'] = cleaned_df.apply(create_mutation_key, axis=1)
    
    noah_duplicates = noah_df[noah_df.duplicated(subset='mutation_key', keep=False)]
    cleaned_duplicates = cleaned_df[cleaned_df.duplicated(subset='mutation_key', keep=False)]
    
    # For comparison, drop duplicates keeping first occurrence
    noah_df_unique = noah_df.drop_duplicates(subset='mutation_key', keep='first')
    cleaned_df_unique = cleaned_df.drop_duplicates(subset='mutation_key', keep='first')
    
    # Create mutation identifiers for comparison (now using complete identifier)
    def create_mutation_id(row):
        """Create unique identifier for a mutation."""
        return (
            row['species'].lower().strip(),
            row['protein_subunit'].lower().strip(),
            int(row['mutation_position']),
            row['wildtype_aa'].upper().strip(),
            row['variant_aa'].upper().strip(),
        )
    
    noah_mutations = set(noah_df_unique.apply(create_mutation_id, axis=1))
    cleaned_mutations = set(cleaned_df_unique.apply(create_mutation_id, axis=1))
    
    # Calculate set operations
    common_mutations = noah_mutations.intersection(cleaned_mutations)
    only_in_noah = noah_mutations - cleaned_mutations
    only_in_cleaned = cleaned_mutations - noah_mutations
    
    # Calculate similarity metrics
    jaccard_similarity = len(common_mutations) / len(noah_mutations.union(cleaned_mutations)) if len(noah_mutations.union(cleaned_mutations)) > 0 else 0
    overlap_coefficient = len(common_mutations) / min(len(noah_mutations), len(cleaned_mutations)) if min(len(noah_mutations), len(cleaned_mutations)) > 0 else 0
    
    # Convert back to DataFrames for detailed inspection
    def mutation_id_to_dict(mut_id):
        # Get the first matching row from the dataframe
        mask = (noah_df_unique['species'].str.lower() == mut_id[0]) & \
               (noah_df_unique['protein_subunit'].str.lower() == mut_id[1]) & \
               (noah_df_unique['mutation_position'] == mut_id[2]) & \
               (noah_df_unique['wildtype_aa'].str.upper() == mut_id[3]) & \
               (noah_df_unique['variant_aa'].str.upper() == mut_id[4])
        if mask.any():
            row = noah_df_unique[mask].iloc[0]
            effect = row['effect']
        else:
            mask = (cleaned_df_unique['species'].str.lower() == mut_id[0]) & \
                   (cleaned_df_unique['protein_subunit'].str.lower() == mut_id[1]) & \
                   (cleaned_df_unique['mutation_position'] == mut_id[2]) & \
                   (cleaned_df_unique['wildtype_aa'].str.upper() == mut_id[3]) & \
                   (cleaned_df_unique['variant_aa'].str.upper() == mut_id[4])
            if mask.any():
                row = cleaned_df_unique[mask].iloc[0]
                effect = row['effect']
            else:
                effect = 'unknown'
        
        return {
            'species': mut_id[0],
            'protein_subunit': mut_id[1],
            'mutation_position': mut_id[2],
            'wildtype_aa': mut_id[3],
            'variant_aa': mut_id[4],
            'effect': effect,
        }
    
    only_noah_df = pd.DataFrame([mutation_id_to_dict(m) for m in only_in_noah])
    only_cleaned_df = pd.DataFrame([mutation_id_to_dict(m) for m in only_in_cleaned])
    common_df = pd.DataFrame([mutation_id_to_dict(m) for m in common_mutations])
    
    # Sort for better readability
    for df in [only_noah_df, only_cleaned_df, common_df]:
        if len(df) > 0:
            df.sort_values(['species', 'protein_subunit', 'mutation_position'], inplace=True)
            df.reset_index(drop=True, inplace=True)
    
    # Analyze differences by category
    def analyze_subset(df, name):
        if len(df) == 0:
            return {
                'count': 0,
                'species': {},
                'subunits': {},
                'effects': {},
            }
        return {
            'count': len(df),
            'species': df['species'].value_counts().to_dict(),
            'subunits': df['protein_subunit'].value_counts().to_dict(),
            'effects': df['effect'].value_counts().to_dict(),
        }
    
    return {
        'noah_file': noah_file_name,
        'cleaned_file': cleaned_file_name,
        'noah_unique': len(noah_mutations),
        'cleaned_unique': len(cleaned_mutations),
        'noah_duplicates_count': len(noah_df) - len(noah_df_unique),
        'cleaned_duplicates_count': len(cleaned_df) - len(cleaned_df_unique),
        'common_count': len(common_mutations),
        'only_noah_count': len(only_in_noah),
        'only_cleaned_count': len(only_in_cleaned),
        'jaccard_similarity': jaccard_similarity,
        'overlap_coefficient': overlap_coefficient,
        'only_noah_df': only_noah_df,
        'only_cleaned_df': only_cleaned_df,
        'common_df': common_df,
        'only_noah_analysis': analyze_subset(only_noah_df, 'Only in Noah'),
        'only_cleaned_analysis': analyze_subset(only_cleaned_df, 'Only in Cleaned'),
        'common_analysis': analyze_subset(common_df, 'Common'),
    }


def load_all_datasets() -> dict:
    """
    Load both datasets (Noah and Cleaned) and compute comprehensive comparison.
    
    Returns comprehensive statistics for both datasets including:
    - Sample counts
    - Class distributions
    - Species/subunit distributions
    """
    project_root = Path(__file__).parent.parent.parent
    
    # Load datasets
    noah_file = project_root / "data" / "processed" / "noah_cleaned.csv"
    cleaned_nodup_file = project_root / "data" / "processed" / "cleaned_mutations_nodup.csv"
    
    noah_df = pd.read_csv(noah_file, sep=';')
    cleaned_nodup_df = pd.read_csv(cleaned_nodup_file, sep=';')
    
    # Convert Noah's numeric labels if needed
    if noah_df['effect'].dtype in ['int64', 'int32']:
        label_map = {0: 'loss-of-function', 1: 'no-net-effect', 2: 'gain-of-function'}
        noah_df['effect'] = noah_df['effect'].map(label_map)
    
    def get_dataset_stats(df, name):
        """Get comprehensive stats for a dataset."""
        return {
            'name': name,
            'total_samples': len(df),
            'species_dist': df['species'].value_counts().to_dict() if 'species' in df.columns else {},
            'subunit_dist': df['protein_subunit'].value_counts().to_dict() if 'protein_subunit' in df.columns else {},
            'effect_dist': df['effect'].value_counts().to_dict(),
            'effect_pct': (df['effect'].value_counts() / len(df) * 100).to_dict(),
        }
    
    return {
        'noah': get_dataset_stats(noah_df, "Noah's Dataset"),
        'cleaned_nodup': get_dataset_stats(cleaned_nodup_df, "Cleaned Dataset"),
    }


# =============================================================================
# STATISTICAL ANALYSIS
# =============================================================================

def compute_effect_size(group1: np.ndarray, group2: np.ndarray) -> float:
    """Compute Cohen's d effect size."""
    n1, n2 = len(group1), len(group2)
    if n1 < 2 or n2 < 2:
        return 0.0
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    pooled_std = np.sqrt(((n1-1)*var1 + (n2-1)*var2) / (n1+n2-2))
    if pooled_std == 0:
        return 0.0
    return (np.mean(group1) - np.mean(group2)) / pooled_std


def interpret_effect_size(d: float) -> str:
    """Interpret Cohen's d effect size."""
    d = abs(d)
    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


def run_statistical_tests(seed_df: pd.DataFrame, summary_df: pd.DataFrame) -> dict:
    """Run statistical comparisons."""
    results = {}
    
    # Get all available datasets dynamically
    available_datasets = summary_df['dataset'].unique().tolist()
    
    # Domain vs Data-driven comparison (per dataset) - using 'engineered'
    for dataset in available_datasets:
        ds_seed = seed_df[seed_df['dataset'] == dataset]
        
        # Find models that have BOTH engineered and data-driven encodings
        eng_models = set(ds_seed[ds_seed['encoding'] == 'engineered']['model'].unique())
        
        # Best data-driven encoding for this dataset
        best_data = summary_df[
            (summary_df['dataset'] == dataset) & 
            (summary_df['encoding'].isin(['ordinal', 'onehot', 'fullseq']))
        ].sort_values('mean_f1', ascending=False).iloc[0]['encoding'] if len(summary_df[
            (summary_df['dataset'] == dataset) & 
            (summary_df['encoding'].isin(['ordinal', 'onehot', 'fullseq']))
        ]) > 0 else None
        
        if best_data is None:
            continue
        
        data_models = set(ds_seed[ds_seed['encoding'] == best_data]['model'].unique())
        
        # Use only models that have both encodings
        common_models = eng_models.intersection(data_models)
        
        if len(common_models) == 0:
            continue
        
        # Get scores only for common models
        eng_scores = ds_seed[
            (ds_seed['encoding'] == 'engineered') & 
            (ds_seed['model'].isin(common_models))
        ]['f1'].values
        
        best_data_scores = ds_seed[
            (ds_seed['encoding'] == best_data) & 
            (ds_seed['model'].isin(common_models))
        ]['f1'].values
        
        if len(eng_scores) >= 2 and len(best_data_scores) >= 2 and len(eng_scores) == len(best_data_scores):
            t_stat, p_value = stats.ttest_rel(eng_scores, best_data_scores)
            try:
                w_stat, w_pvalue = stats.wilcoxon(eng_scores, best_data_scores)
            except ValueError:
                w_stat, w_pvalue = np.nan, np.nan
            
            effect_d = compute_effect_size(eng_scores, best_data_scores)
            
            results[f'domain_vs_data_{dataset}'] = {
                'domain_mean': np.mean(eng_scores),
                'domain_std': np.std(eng_scores),
                'data_driven_encoding': best_data,
                'data_driven_mean': np.mean(best_data_scores),
                'data_driven_std': np.std(best_data_scores),
                't_statistic': t_stat,
                'p_value': p_value,
                'wilcoxon_p': w_pvalue,
                'cohens_d': effect_d,
                'effect_interpretation': interpret_effect_size(effect_d),
                'significant': p_value < 0.05,
                'n_models': len(common_models),
            }
    
    # Original features vs Data-driven comparison (per dataset) - using 'engineered_original'
    for dataset in available_datasets:
        ds_seed = seed_df[seed_df['dataset'] == dataset]
        
        # Find models that have BOTH engineered_original and data-driven encodings
        orig_models = set(ds_seed[ds_seed['encoding'] == 'engineered_original']['model'].unique())
        
        # Best data-driven encoding for this dataset
        best_data = summary_df[
            (summary_df['dataset'] == dataset) & 
            (summary_df['encoding'].isin(['ordinal', 'onehot', 'fullseq']))
        ].sort_values('mean_f1', ascending=False).iloc[0]['encoding'] if len(summary_df[
            (summary_df['dataset'] == dataset) & 
            (summary_df['encoding'].isin(['ordinal', 'onehot', 'fullseq']))
        ]) > 0 else None
        
        if best_data is None or len(orig_models) == 0:
            continue
        
        data_models = set(ds_seed[ds_seed['encoding'] == best_data]['model'].unique())
        
        # Use only models that have both encodings
        common_models = orig_models.intersection(data_models)
        
        if len(common_models) == 0:
            continue
        
        # Get scores only for common models
        orig_scores = ds_seed[
            (ds_seed['encoding'] == 'engineered_original') & 
            (ds_seed['model'].isin(common_models))
        ]['f1'].values
        
        best_data_scores = ds_seed[
            (ds_seed['encoding'] == best_data) & 
            (ds_seed['model'].isin(common_models))
        ]['f1'].values
        
        if len(orig_scores) >= 2 and len(best_data_scores) >= 2 and len(orig_scores) == len(best_data_scores):
            t_stat, p_value = stats.ttest_rel(orig_scores, best_data_scores)
            try:
                w_stat, w_pvalue = stats.wilcoxon(orig_scores, best_data_scores)
            except ValueError:
                w_stat, w_pvalue = np.nan, np.nan
            
            effect_d = compute_effect_size(orig_scores, best_data_scores)
            
            results[f'original_vs_data_{dataset}'] = {
                'original_mean': np.mean(orig_scores),
                'original_std': np.std(orig_scores),
                'data_driven_encoding': best_data,
                'data_driven_mean': np.mean(best_data_scores),
                'data_driven_std': np.std(best_data_scores),
                't_statistic': t_stat,
                'p_value': p_value,
                'wilcoxon_p': w_pvalue,
                'cohens_d': effect_d,
                'effect_interpretation': interpret_effect_size(effect_d),
                'significant': p_value < 0.05,
                'n_models': len(common_models),
            }
    
    # Engineered vs Original features comparison (per dataset)
    available_datasets = summary_df['dataset'].unique().tolist()
    for dataset in available_datasets:
        ds_seed = seed_df[seed_df['dataset'] == dataset]
        
        # Find models that have BOTH engineered and engineered_original
        eng_models = set(ds_seed[ds_seed['encoding'] == 'engineered']['model'].unique())
        orig_models = set(ds_seed[ds_seed['encoding'] == 'engineered_original']['model'].unique())
        
        # Use only models that have both encodings
        common_models = eng_models.intersection(orig_models)
        
        if len(common_models) == 0:
            continue
        
        # Get scores only for common models
        eng_scores = ds_seed[
            (ds_seed['encoding'] == 'engineered') & 
            (ds_seed['model'].isin(common_models))
        ]['f1'].values
        
        orig_scores = ds_seed[
            (ds_seed['encoding'] == 'engineered_original') & 
            (ds_seed['model'].isin(common_models))
        ]['f1'].values
        
        if len(eng_scores) >= 2 and len(orig_scores) >= 2 and len(eng_scores) == len(orig_scores):
            t_stat, p_value = stats.ttest_rel(eng_scores, orig_scores)
            try:
                w_stat, w_pvalue = stats.wilcoxon(eng_scores, orig_scores)
            except ValueError:
                w_stat, w_pvalue = np.nan, np.nan
            
            effect_d = compute_effect_size(eng_scores, orig_scores)
            
            results[f'engineered_vs_original_{dataset}'] = {
                'engineered_mean': np.mean(eng_scores),
                'engineered_std': np.std(eng_scores),
                'original_mean': np.mean(orig_scores),
                'original_std': np.std(orig_scores),
                't_statistic': t_stat,
                'p_value': p_value,
                'wilcoxon_p': w_pvalue,
                'cohens_d': effect_d,
                'effect_interpretation': interpret_effect_size(effect_d),
                'significant': p_value < 0.05,
                'n_models': len(common_models),
            }
    
    # Three-way comparison: Engineered vs Original vs Data-driven (per dataset)
    for dataset in available_datasets:
        ds_seed = seed_df[seed_df['dataset'] == dataset]
        
        # Find models that have ALL THREE encoding types
        eng_models = set(ds_seed[ds_seed['encoding'] == 'engineered']['model'].unique())
        orig_models = set(ds_seed[ds_seed['encoding'] == 'engineered_original']['model'].unique())
        
        # Best data-driven encoding
        best_data = summary_df[
            (summary_df['dataset'] == dataset) & 
            (summary_df['encoding'].isin(['ordinal', 'onehot', 'fullseq']))
        ].sort_values('mean_f1', ascending=False).iloc[0]['encoding'] if len(summary_df[
            (summary_df['dataset'] == dataset) & 
            (summary_df['encoding'].isin(['ordinal', 'onehot', 'fullseq']))
        ]) > 0 else None
        
        if best_data is None:
            continue
        
        data_models = set(ds_seed[ds_seed['encoding'] == best_data]['model'].unique())
        
        # Use only models that have all three encodings
        common_models = eng_models.intersection(orig_models).intersection(data_models)
        
        if len(common_models) == 0:
            continue
        
        # Get scores for all three approaches
        eng_scores = ds_seed[
            (ds_seed['encoding'] == 'engineered') & 
            (ds_seed['model'].isin(common_models))
        ]['f1'].values
        
        orig_scores = ds_seed[
            (ds_seed['encoding'] == 'engineered_original') & 
            (ds_seed['model'].isin(common_models))
        ]['f1'].values
        
        data_scores = ds_seed[
            (ds_seed['encoding'] == best_data) & 
            (ds_seed['model'].isin(common_models))
        ]['f1'].values
        
        if len(eng_scores) >= 2 and len(orig_scores) >= 2 and len(data_scores) >= 2:
            # ANOVA to test if there are differences among the three groups
            try:
                f_stat, anova_p = stats.f_oneway(eng_scores, orig_scores, data_scores)
            except ValueError:
                f_stat, anova_p = np.nan, np.nan
            
            results[f'three_way_{dataset}'] = {
                'engineered_mean': np.mean(eng_scores),
                'engineered_std': np.std(eng_scores),
                'original_mean': np.mean(orig_scores),
                'original_std': np.std(orig_scores),
                'data_driven_encoding': best_data,
                'data_driven_mean': np.mean(data_scores),
                'data_driven_std': np.std(data_scores),
                'f_statistic': f_stat,
                'anova_p': anova_p,
                'significant': anova_p < 0.05 if not np.isnan(anova_p) else False,
                'n_models': len(common_models),
                'best_approach': max(
                    [('Engineered', np.mean(eng_scores)),
                     ('Noah\'s Original', np.mean(orig_scores)),
                     ('Data-Driven', np.mean(data_scores))],
                    key=lambda x: x[1]
                )[0]
            }
    
    # Dataset size effect (Noah vs Extended)
    dataset_effects = []
    for model in summary_df['model'].unique():
        for encoding in summary_df['encoding'].unique():
            noah_scores = seed_df[
                (seed_df['model'] == model) & 
                (seed_df['encoding'] == encoding) & 
                (seed_df['dataset'] == 'noah')
            ]['f1'].values
            
            cleaned_scores = seed_df[
                (seed_df['model'] == model) & 
                (seed_df['encoding'] == encoding) & 
                (seed_df['dataset'] == 'cleaned_nodup')
            ]['f1'].values
            
            if len(noah_scores) > 0 and len(cleaned_scores) > 0:
                t_stat, p_value = stats.ttest_ind(noah_scores, cleaned_scores)
                effect_d = compute_effect_size(cleaned_scores, noah_scores)
                
                dataset_effects.append({
                    'model': model,
                    'encoding': encoding,
                    'noah_mean': np.mean(noah_scores),
                    'cleaned_mean': np.mean(cleaned_scores),
                    'improvement': np.mean(cleaned_scores) - np.mean(noah_scores),
                    'p_value': p_value,
                    'cohens_d': effect_d,
                })
    
    results['dataset_effects'] = pd.DataFrame(dataset_effects)
    
    return results


# =============================================================================
# FEATURE IMPORTANCE PLOTS & TABLES
# =============================================================================

def _group_importance_by_encoding(
    importance_records: list[dict],
) -> tuple[dict[str, list[dict]], list[str]]:
    """Group importance records by encoding and return sorted encoding keys."""
    by_encoding: dict[str, list[dict]] = {}
    for rec in importance_records:
        by_encoding.setdefault(rec['encoding'], []).append(rec)
    encoding_order = _sorted_keys(list(by_encoding.keys()), ENCODING_ORDER)
    return by_encoding, encoding_order


def _per_model_ranks(
    recs: list[dict],
) -> tuple[list[str], dict[str, dict[str, int]], int]:
    """
    For a list of importance records (single encoding), compute per-model
    feature ranks (1 = most important).

    Returns
    -------
    model_names : list[str]
        Sorted model names.
    ranks : dict[model_name, dict[feature_name, rank]]
        Per-model feature rankings.
    n_features : int
        Total number of unique features across models.
    """
    model_names = _sorted_keys([r['model_name'] for r in recs], MODEL_ORDER)
    ranks: dict[str, dict[str, int]] = {}
    all_features: set[str] = set()
    for rec in recs:
        sorted_idx = np.argsort(-rec['importance_mean'])  # descending
        model_ranks = {}
        for rank, fi in enumerate(sorted_idx, start=1):
            model_ranks[rec['feature_names'][fi]] = rank
        ranks[rec['model_name']] = model_ranks
        all_features.update(rec['feature_names'])
    return model_names, ranks, len(all_features)


def create_importance_heatmap(importance_records: list[dict]) -> str:
    """
    Create a **rank-based** heatmap of feature importance.

    Each cell shows the feature's rank (1 = most important) within that model.
    This makes columns directly comparable despite different importance scales
    (SHAP vs coefficients vs permutation).

    Parameters
    ----------
    importance_records : list[dict]
        Records from :func:`load_feature_importance_data`.

    Returns
    -------
    str
        Base64-encoded PNG image string, or empty string if no data.
    """
    if not importance_records:
        return ""

    by_encoding, encoding_order = _group_importance_by_encoding(importance_records)
    n_enc = len(encoding_order)
    if n_enc == 0:
        return ""

    top_n = 15  # features to show per encoding

    fig, axes = plt.subplots(1, n_enc, figsize=(7 * n_enc, max(6, top_n * 0.45)),
                             squeeze=False)
    axes = axes[0]

    for idx, enc in enumerate(encoding_order):
        ax = axes[idx]
        recs = by_encoding[enc]
        model_names, ranks, n_total = _per_model_ranks(recs)

        # Compute mean rank per feature and pick top-N (lowest mean rank)
        all_features: set[str] = set()
        for r in ranks.values():
            all_features.update(r.keys())

        mean_rank = {
            f: np.mean([ranks[m].get(f, n_total) for m in model_names])
            for f in all_features
        }
        top_features = sorted(mean_rank, key=mean_rank.get)[:top_n]

        # Build matrix: rows=features, cols=models (values are ranks)
        matrix = np.zeros((len(top_features), len(model_names)))
        for i, feat in enumerate(top_features):
            for j, model in enumerate(model_names):
                matrix[i, j] = ranks[model].get(feat, n_total)

        # Reversed colormap: low rank (1) = dark/important, high rank = light
        im = ax.imshow(matrix, cmap='YlOrRd_r', aspect='auto',
                       vmin=1, vmax=max(top_n, matrix.max()))

        ax.set_xticks(np.arange(len(model_names)))
        ax.set_xticklabels(
            [MODEL_ABBREV.get(m, m) for m in model_names],
            rotation=45, ha='right',
        )
        ax.set_yticks(np.arange(len(top_features)))
        ax.set_yticklabels(top_features, fontsize=8)
        ax.set_title(ENCODING_LABELS.get(enc, enc), fontsize=12, fontweight='bold')

        # Annotate cells with rank number
        for i in range(len(top_features)):
            for j in range(len(model_names)):
                rank_val = int(matrix[i, j])
                text_color = 'white' if rank_val <= 5 else 'black'
                ax.text(j, i, str(rank_val), ha='center', va='center',
                        fontsize=8, fontweight='bold', color=text_color)

        # Collect methods for subtitle
        methods = sorted({r['method'] for r in recs})
        method_labels = [IMPORTANCE_METHOD_LABELS.get(m, m) for m in methods]
        ax.set_xlabel(f'Methods: {", ".join(method_labels)}', fontsize=9, color='#666')

    fig.suptitle('Feature Importance Ranks: Top Features × Models\n'
                 '(1 = most important within each model)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    return fig_to_base64(fig)


def create_importance_bump_chart(importance_records: list[dict], top_n: int = 10) -> str:
    """
    Create a bump chart showing how top features' ranks change across models.

    Each line represents a feature; the x-axis shows models and the y-axis
    shows rank (1 at top).  Flat lines = consistent importance; steep lines =
    model-specific importance.

    Parameters
    ----------
    importance_records : list[dict]
        Records from :func:`load_feature_importance_data`.
    top_n : int
        Number of top features to show per encoding.

    Returns
    -------
    str
        Base64-encoded PNG image string, or empty string if no data.
    """
    if not importance_records:
        return ""

    by_encoding, encoding_order = _group_importance_by_encoding(importance_records)
    n_enc = len(encoding_order)
    if n_enc == 0:
        return ""

    fig, axes = plt.subplots(1, n_enc, figsize=(6 * n_enc, max(5, top_n * 0.5)),
                             squeeze=False)
    axes = axes[0]

    # Use a colormap with enough distinct colours
    cmap = plt.cm.get_cmap('tab10' if top_n <= 10 else 'tab20', top_n)

    for idx, enc in enumerate(encoding_order):
        ax = axes[idx]
        recs = by_encoding[enc]
        model_names, ranks, n_total = _per_model_ranks(recs)

        # Compute mean rank to select top-N features
        all_features: set[str] = set()
        for r in ranks.values():
            all_features.update(r.keys())

        mean_rank = {
            f: np.mean([ranks[m].get(f, n_total) for m in model_names])
            for f in all_features
        }
        top_features = sorted(mean_rank, key=mean_rank.get)[:top_n]

        x = np.arange(len(model_names))

        for fi, feat in enumerate(top_features):
            y = [ranks[m].get(feat, n_total) for m in model_names]
            color = cmap(fi)
            ax.plot(x, y, marker='o', linewidth=2, markersize=6,
                    color=color, label=feat, alpha=0.85, zorder=3)
            # Label the rightmost point
            ax.annotate(feat, xy=(x[-1], y[-1]),
                        xytext=(6, 0), textcoords='offset points',
                        fontsize=7, va='center', color=color,
                        fontweight='bold')

        ax.set_xticks(x)
        ax.set_xticklabels(
            [MODEL_ABBREV.get(m, m) for m in model_names],
            rotation=45, ha='right', fontsize=10,
        )
        ax.set_ylabel('Rank (1 = most important)', fontsize=10)
        ax.set_title(ENCODING_LABELS.get(enc, enc), fontsize=12, fontweight='bold')
        ax.invert_yaxis()  # Rank 1 at top
        ax.set_ylim(top_n + 1.5, 0.5)  # A little padding
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_xlim(-0.3, len(model_names) - 1 + 0.3)

        # Expand right margin for labels
        ax.margins(x=0.15)

        # Methods subtitle
        methods = sorted({r['method'] for r in recs})
        method_labels = [IMPORTANCE_METHOD_LABELS.get(m, m) for m in methods]
        ax.set_xlabel(f'Methods: {", ".join(method_labels)}', fontsize=9, color='#666')

    fig.suptitle('Feature Rank Consistency Across Models\n'
                 '(flat lines = robust importance across model types)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 0.88, 0.92])
    return fig_to_base64(fig)


def create_consensus_features_table(importance_records: list[dict], top_n: int = 10) -> str:
    """
    Create an HTML table showing consensus top features across models.

    For each encoding, features are ranked per model, then a consensus score
    (mean rank) is computed.  Features that appear in the top-10 for multiple
    models are highlighted.

    Parameters
    ----------
    importance_records : list[dict]
        Records from :func:`load_feature_importance_data`.
    top_n : int
        Number of consensus features to show per encoding.

    Returns
    -------
    str
        HTML table string, or empty string if no data.
    """
    if not importance_records:
        return ""

    by_encoding: dict[str, list[dict]] = {}
    for rec in importance_records:
        by_encoding.setdefault(rec['encoding'], []).append(rec)

    encoding_order = _sorted_keys(list(by_encoding.keys()), ENCODING_ORDER)
    tables_html: list[str] = []

    for enc in encoding_order:
        recs = by_encoding[enc]
        n_models = len(recs)

        # For each model, rank features by importance (rank 1 = most important)
        per_model_ranks: dict[str, dict[str, int]] = {}
        for rec in recs:
            sorted_idx = np.argsort(-rec['importance_mean'])  # descending
            ranks = {}
            for rank, fi in enumerate(sorted_idx, start=1):
                ranks[rec['feature_names'][fi]] = rank
            per_model_ranks[rec['model_name']] = ranks

        # Gather all features
        all_features = set()
        for ranks in per_model_ranks.values():
            all_features.update(ranks.keys())

        # Compute consensus score = mean rank (lower = more important)
        consensus: list[dict] = []
        for feat in all_features:
            ranks_list = [
                per_model_ranks[m].get(feat, len(all_features))
                for m in per_model_ranks
            ]
            top10_count = sum(1 for r in ranks_list if r <= 10)

            # Also get mean importance for display
            imp_vals = []
            for rec in recs:
                if feat in rec['feature_names']:
                    fi = list(rec['feature_names']).index(feat)
                    imp_vals.append(float(rec['importance_mean'][fi]))
            mean_imp = np.mean(imp_vals) if imp_vals else 0.0

            consensus.append({
                'feature': feat,
                'mean_rank': np.mean(ranks_list),
                'top10_count': top10_count,
                'mean_importance': mean_imp,
            })

        consensus.sort(key=lambda x: x['mean_rank'])
        top = consensus[:top_n]

        # Collect methods present
        methods = sorted({r['method'] for r in recs})
        method_labels = [IMPORTANCE_METHOD_LABELS.get(m, m) for m in methods]

        rows = []
        for i, item in enumerate(top, start=1):
            highlight = ' style="background-color: #e8f5e9; font-weight: bold;"' if item['top10_count'] == n_models else ''
            rows.append(
                f'<tr{highlight}>'
                f'<td>{i}</td>'
                f'<td>{item["feature"]}</td>'
                f'<td>{item["mean_rank"]:.1f}</td>'
                f'<td>{item["top10_count"]}/{n_models}</td>'
                f'<td>{item["mean_importance"]:.4f}</td>'
                f'</tr>'
            )

        tables_html.append(f"""
        <h4>{ENCODING_LABELS.get(enc, enc)} <span style="font-size: 0.8rem; color: #666; font-weight: normal;">({', '.join(method_labels)})</span></h4>
        <table class="stats-table" style="margin-bottom: 20px;">
            <thead>
                <tr>
                    <th>Rank</th>
                    <th>Feature</th>
                    <th>Mean Rank</th>
                    <th>In Top-10</th>
                    <th>Mean Importance</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
        """)

    return '\n'.join(tables_html)


# =============================================================================
# MATPLOTLIB PLOTTING FUNCTIONS
# =============================================================================

def fig_to_base64(fig):
    """Convert matplotlib figure to base64-encoded PNG."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return f'data:image/png;base64,{img_base64}'


def create_heatmap_model_encoding(summary_df: pd.DataFrame, dataset: str) -> str:
    """Create heatmap of model × encoding performance."""
    df = summary_df[summary_df['dataset'] == dataset].copy()
    
    # Check if we have data for this dataset
    if len(df) == 0:
        # Return placeholder image if no data
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.text(0.5, 0.5, f'No data available for {DATASET_LABELS.get(dataset, dataset)} dataset',
                ha='center', va='center', fontsize=16, color='gray')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        plt.tight_layout()
        return fig_to_base64(fig)
    
    # Pivot for heatmap
    pivot = df.pivot(index='model', columns='encoding', values='mean_f1')
    
    # Reorder dynamically based on available data
    model_order = _sorted_keys(list(pivot.index), MODEL_ORDER)
    encoding_order = _sorted_keys(list(pivot.columns), ENCODING_ORDER)
    pivot = pivot.reindex(index=model_order, columns=encoding_order)
    
    # Create figure — width/height scale with number of models/encodings
    fig_w = max(12, len(encoding_order) * 2.2)
    fig_h = max(5, len(model_order) * 0.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    
    # Create heatmap
    im = ax.imshow(pivot.values, cmap='RdYlGn', aspect='auto', vmin=0.3, vmax=0.7)
    
    # Set ticks
    ax.set_xticks(np.arange(len(encoding_order)))
    ax.set_yticks(np.arange(len(model_order)))
    ax.set_xticklabels([ENCODING_LABELS[e] for e in encoding_order])
    ax.set_yticklabels([MODEL_LABELS[m] for m in model_order])
    
    # Rotate the tick labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add text annotations
    for i in range(len(model_order)):
        for j in range(len(encoding_order)):
            value = pivot.values[i, j]
            if not np.isnan(value):
                text = ax.text(j, i, f'{value:.3f}',
                             ha="center", va="center", color="black", fontsize=9)
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('F1 Score', rotation=270, labelpad=20)
    
    ax.set_xlabel('Feature Encoding')
    ax.set_ylabel('Model')
    ax.set_title(f'Model × Encoding Performance\n{DATASET_LABELS[dataset]} (n={df.iloc[0]["n_samples"]})')
    
    plt.tight_layout()
    return fig_to_base64(fig)


def create_grouped_bar_comparison(summary_df: pd.DataFrame) -> str:
    """Create grouped bar chart comparing datasets."""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    encodings = _sorted_keys(list(summary_df['encoding'].unique()), ENCODING_ORDER)
    x = np.arange(len(encodings))
    width = 0.35
    
    noah_means = []
    noah_stds = []
    cleaned_means = []
    cleaned_stds = []
    
    for encoding in encodings:
        noah_df = summary_df[(summary_df['dataset'] == 'noah') & (summary_df['encoding'] == encoding)]
        cleaned_df = summary_df[(summary_df['dataset'] == 'cleaned_nodup') & (summary_df['encoding'] == encoding)]
        
        noah_means.append(noah_df['mean_f1'].mean())
        noah_stds.append(noah_df['mean_f1'].std())
        cleaned_means.append(cleaned_df['mean_f1'].mean())
        cleaned_stds.append(cleaned_df['mean_f1'].std())
    
    ax.bar(x - width/2, noah_means, width, label="Noah's Dataset",
           color='#1f77b4', yerr=noah_stds, capsize=5, alpha=0.8)
    ax.bar(x + width/2, cleaned_means, width, label='Cleaned Dataset',
           color='#ff7f0e', yerr=cleaned_stds, capsize=5, alpha=0.8)
    
    ax.set_xlabel('Feature Encoding')
    ax.set_ylabel('Mean F1 Score')
    ax.set_title('Encoding Performance by Dataset\n(Averaged Across All Models)')
    ax.set_xticks(x)
    ax.set_xticklabels([ENCODING_LABELS[e] for e in encodings])
    ax.legend()
    ax.set_ylim(0, 0.7)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    return fig_to_base64(fig)


def create_box_plots(seed_df: pd.DataFrame, dataset: str) -> str:
    """Create box plots showing variance across seeds."""
    df = seed_df[seed_df['dataset'] == dataset].copy()
    
    encodings = _sorted_keys(list(df['encoding'].unique()), ENCODING_ORDER)
    models = _sorted_keys(list(df['model'].unique()), MODEL_ORDER)
    
    if not models:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, f'No data for {DATASET_LABELS.get(dataset, dataset)}',
                ha='center', va='center', fontsize=12)
        ax.axis('off')
        return fig_to_base64(fig)
    
    n_cols = min(3, len(models))
    n_rows = max(1, -(-len(models) // n_cols))  # ceil division
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5 * n_rows))
    axes = np.atleast_1d(axes).flatten()
    
    for idx, model in enumerate(models):
        ax = axes[idx]
        model_df = df[df['model'] == model]
        
        data = []
        labels = []
        colors_list = []
        for encoding in encodings:
            enc_data = model_df[model_df['encoding'] == encoding]['f1'].values
            if len(enc_data) > 0:
                data.append(enc_data)
                labels.append(ENCODING_LABELS[encoding])
                colors_list.append(ENCODING_COLORS[encoding])
        
        if data:
            bp = ax.boxplot(data, labels=labels, patch_artist=True, widths=0.6)
            for patch, color in zip(bp['boxes'], colors_list):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
        
        ax.set_ylabel('F1 Score')
        ax.set_title(MODEL_LABELS.get(model, model))
        ax.set_ylim(0.2, 0.75)
        ax.grid(axis='y', alpha=0.3)
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    
    # Hide unused subplots
    for idx in range(len(models), len(axes)):
        axes[idx].set_visible(False)
    
    fig.suptitle(f'F1 Score Distribution Across Seeds\n{DATASET_LABELS.get(dataset, dataset)}', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    return fig_to_base64(fig)


def create_model_ranking_chart(summary_df: pd.DataFrame) -> str:
    """Create horizontal bar chart ranking models."""
    model_avg = summary_df.groupby('model').agg({
        'mean_f1': ['mean', 'std']
    }).round(4)
    model_avg.columns = ['avg_f1', 'std_f1']
    model_avg = model_avg.sort_values('avg_f1', ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    y_pos = np.arange(len(model_avg))
    colors = [MODEL_COLORS[m] for m in model_avg.index]
    
    ax.barh(y_pos, model_avg['avg_f1'], xerr=model_avg['std_f1'],
            color=colors, alpha=0.8, capsize=5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_LABELS[m] for m in model_avg.index])
    ax.set_xlabel('Mean F1 Score')
    ax.set_title('Model Ranking\n(Averaged Across All Conditions)')
    ax.set_xlim(0, 0.7)
    ax.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (idx, row) in enumerate(model_avg.iterrows()):
        ax.text(row['avg_f1'] + 0.01, i, f'{row["avg_f1"]:.3f}',
                va='center', fontsize=9)
    
    plt.tight_layout()
    return fig_to_base64(fig)


def create_domain_vs_data_chart(summary_df: pd.DataFrame) -> str:
    """Create comparison chart for domain vs data-driven approaches."""
    # Get available datasets
    datasets = sorted(summary_df['dataset'].unique())
    n_datasets = len(datasets)
    
    # Create subplots - one per dataset
    fig, axes = plt.subplots(1, n_datasets, figsize=(7*n_datasets, 6), sharey=True)
    if n_datasets == 1:
        axes = [axes]
    
    for ax, dataset in zip(axes, datasets):
        df = summary_df[summary_df['dataset'] == dataset]
        
        # Domain-driven (engineered)
        domain = df[df['encoding'] == 'engineered'].sort_values('model')
        
        # Data-driven (best of ordinal, onehot, fullseq per model)
        data_driven = df[df['encoding'].isin(['ordinal', 'onehot', 'fullseq'])]
        
        # Check if we have data-driven results
        if len(data_driven) == 0 or len(domain) == 0:
            ax.text(0.5, 0.5, 'No data available\nfor comparison', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=12, style='italic')
            ax.set_title(f'{DATASET_LABELS.get(dataset, dataset.capitalize())}')
            continue
            
        data_best = data_driven.loc[data_driven.groupby('model')['mean_f1'].idxmax()].sort_values('model')
        
        # Align models between domain and data-driven
        common_models = set(domain['model'].values).intersection(set(data_best['model'].values))
        if len(common_models) == 0:
            ax.text(0.5, 0.5, 'No common models\nfor comparison', 
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=12, style='italic')
            ax.set_title(f'{DATASET_LABELS.get(dataset, dataset.capitalize())}')
            continue
            
        domain = domain[domain['model'].isin(common_models)].sort_values('model')
        data_best = data_best[data_best['model'].isin(common_models)].sort_values('model')
        
        x = np.arange(len(domain))
        width = 0.35
        
        ax.bar(x - width/2, domain['mean_f1'].values, width, 
               label='Domain-Driven (Engineered)', color='#d62728', alpha=0.8)
        ax.bar(x + width/2, data_best['mean_f1'].values, width,
               label='Data-Driven (Best)', color='#1f77b4', alpha=0.8)
        
        ax.set_xlabel('Model')
        ax.set_ylabel('F1 Score' if ax == axes[0] else '')
        ax.set_title(f'{DATASET_LABELS.get(dataset, dataset.capitalize())}\n(n={df.iloc[0]["n_samples"]})')
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in domain['model'].values], 
                          rotation=45, ha='right')
        ax.set_ylim(0, 0.7)
        ax.grid(axis='y', alpha=0.3)
        if ax == axes[0]:
            ax.legend()
    
    fig.suptitle('Domain-Driven vs Best Data-Driven Encoding', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig_to_base64(fig)


def create_original_vs_data_chart(summary_df: pd.DataFrame) -> str:
    """Create comparison chart for Noah's original features vs data-driven approaches."""
    # Get available datasets
    datasets = sorted(summary_df['dataset'].unique())
    n_datasets = len(datasets)
    
    # Create subplots - one per dataset
    fig, axes = plt.subplots(1, n_datasets, figsize=(7*n_datasets, 6), sharey=True)
    if n_datasets == 1:
        axes = [axes]
    
    for ax, dataset in zip(axes, datasets):
        df = summary_df[summary_df['dataset'] == dataset]
        
        # Noah's original features
        original = df[df['encoding'] == 'engineered_original'].sort_values('model')
        
        if len(original) == 0:
            continue
        
        # Data-driven (best of ordinal, onehot, fullseq per model)
        data_driven = df[df['encoding'].isin(['ordinal', 'onehot', 'fullseq'])]
        data_best = data_driven.loc[data_driven.groupby('model')['mean_f1'].idxmax()].sort_values('model')
        
        # Align models
        common_models = set(original['model'].values).intersection(set(data_best['model'].values))
        original = original[original['model'].isin(common_models)].sort_values('model')
        data_best = data_best[data_best['model'].isin(common_models)].sort_values('model')
        
        if len(original) == 0:
            continue
        
        x = np.arange(len(original))
        width = 0.35
        
        ax.bar(x - width/2, original['mean_f1'].values, width, 
               label="Noah's Original (31 features)", color='#9467bd', alpha=0.8)
        ax.bar(x + width/2, data_best['mean_f1'].values, width,
               label='Data-Driven (Best)', color='#1f77b4', alpha=0.8)
        
        ax.set_xlabel('Model')
        ax.set_ylabel('F1 Score' if ax == axes[0] else '')
        ax.set_title(f'{DATASET_LABELS.get(dataset, dataset.capitalize())}\n(n={df.iloc[0]["n_samples"]})')
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in original['model'].values], 
                          rotation=45, ha='right')
        ax.set_ylim(0, 0.7)
        ax.grid(axis='y', alpha=0.3)
        if ax == axes[0]:
            ax.legend()
    
    fig.suptitle("Noah's Original Features vs Best Data-Driven Encoding", 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig_to_base64(fig)


def create_three_way_comparison_chart(summary_df: pd.DataFrame) -> str:
    """Create side-by-side comparison of all three feature approaches."""
    # Get available datasets
    datasets = sorted(summary_df['dataset'].unique())
    n_datasets = len(datasets)
    
    # Create subplots - one per dataset
    fig, axes = plt.subplots(1, n_datasets, figsize=(8*n_datasets, 6), sharey=True)
    if n_datasets == 1:
        axes = [axes]
    
    for ax, dataset in zip(axes, datasets):
        df = summary_df[summary_df['dataset'] == dataset]
        
        # Get all three approaches
        engineered = df[df['encoding'] == 'engineered'].sort_values('model')
        original = df[df['encoding'] == 'engineered_original'].sort_values('model')
        
        # Data-driven: best of ordinal, onehot, fullseq per model
        data_driven = df[df['encoding'].isin(['ordinal', 'onehot', 'fullseq'])]
        data_best = data_driven.loc[data_driven.groupby('model')['mean_f1'].idxmax()].sort_values('model')
        
        # Find common models across all three
        common_models = (set(engineered['model'].values)
                        .intersection(set(original['model'].values))
                        .intersection(set(data_best['model'].values)))
        
        if len(common_models) == 0:
            continue
        
        # Filter to common models
        engineered = engineered[engineered['model'].isin(common_models)].sort_values('model')
        original = original[original['model'].isin(common_models)].sort_values('model')
        data_best = data_best[data_best['model'].isin(common_models)].sort_values('model')
        
        x = np.arange(len(engineered))
        width = 0.25
        
        ax.bar(x - width, engineered['mean_f1'].values, width, 
               label='Engineered (37 features)', color='#d62728', alpha=0.8)
        ax.bar(x, original['mean_f1'].values, width,
               label="Noah's Original (31 features)", color='#9467bd', alpha=0.8)
        ax.bar(x + width, data_best['mean_f1'].values, width,
               label='Data-Driven (Best)', color='#1f77b4', alpha=0.8)
        
        ax.set_xlabel('Model')
        ax.set_ylabel('F1 Score' if ax == axes[0] else '')
        ax.set_title(f'{DATASET_LABELS.get(dataset, dataset.capitalize())}\n(n={df.iloc[0]["n_samples"]})')
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in engineered['model'].values], 
                          rotation=45, ha='right')
        ax.set_ylim(0, 0.7)
        ax.grid(axis='y', alpha=0.3)
        if ax == axes[0]:
            ax.legend(fontsize=9)
    
    fig.suptitle('Three-Way Comparison: All Feature Engineering Approaches', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig_to_base64(fig)


def create_dataset_improvement_chart(stats_results: dict) -> str:
    """Create heatmap showing improvement from Noah to Cleaned dataset."""
    effects_df = stats_results.get('dataset_effects', pd.DataFrame())
    
    if len(effects_df) == 0 or 'improvement' not in effects_df.columns:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, 'Dataset improvement data not available\n(requires both Noah and Cleaned datasets)',
                ha='center', va='center', fontsize=11)
        ax.axis('off')
        return fig_to_base64(fig)
    
    # Pivot for visualization
    pivot = effects_df.pivot(index='model', columns='encoding', values='improvement')
    
    model_order = _sorted_keys(list(pivot.index), MODEL_ORDER)
    encoding_order = _sorted_keys(list(pivot.columns), ENCODING_ORDER)
    pivot = pivot.reindex(index=model_order, columns=encoding_order)
    
    fig_w = max(12, len(encoding_order) * 2.2)
    fig_h = max(5, len(model_order) * 0.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    
    # Determine vmin/vmax for symmetric colormap
    abs_max = max(abs(pivot.values.min()), abs(pivot.values.max()))
    
    im = ax.imshow(pivot.values, cmap='RdBu', aspect='auto', 
                   vmin=-abs_max, vmax=abs_max)
    
    ax.set_xticks(np.arange(len(encoding_order)))
    ax.set_yticks(np.arange(len(model_order)))
    ax.set_xticklabels([ENCODING_LABELS[e] for e in encoding_order])
    ax.set_yticklabels([MODEL_LABELS[m] for m in model_order])
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add text annotations
    for i in range(len(model_order)):
        for j in range(len(encoding_order)):
            value = pivot.values[i, j]
            if not np.isnan(value):
                color = 'white' if abs(value) > abs_max * 0.5 else 'black'
                text = ax.text(j, i, f'{value:+.3f}',
                             ha="center", va="center", color=color, fontsize=9)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Δ F1 Score', rotation=270, labelpad=20)
    
    ax.set_xlabel('Feature Encoding')
    ax.set_ylabel('Model')
    ax.set_title('Performance Improvement: Cleaned Dataset vs Noah Dataset\n(Positive values = better on cleaned dataset)')
    
    plt.tight_layout()
    return fig_to_base64(fig)


# =============================================================================
# HTML COMPONENTS
# =============================================================================

def create_executive_summary_cards(
    summary_df: pd.DataFrame,
    stats_results: dict,
    species_transfer_df: Optional[pd.DataFrame] = None,
    species_transfer_stats: Optional[dict] = None,
) -> str:
    """Create HTML cards for executive summary."""
    # Check for data availability
    noah_df = summary_df[summary_df['dataset'] == 'noah'].sort_values('mean_f1', ascending=False)
    cleaned_df = summary_df[summary_df['dataset'] == 'cleaned_nodup'].sort_values('mean_f1', ascending=False)
    
    has_standard = len(noah_df) > 0 or len(cleaned_df) > 0
    has_st = species_transfer_df is not None and len(species_transfer_df) > 0

    if not has_standard and not has_st:
        return """
        <div class="summary-cards">
            <div class="card">
                <h3>⚠️ No Data Available</h3>
                <div class="detail">No results found in summary data</div>
            </div>
        </div>
        """
    
    cards = []

    if has_standard:
        # Get best results if available
        best_noah = noah_df.iloc[0] if len(noah_df) > 0 else None
        best_cleaned = cleaned_df.iloc[0] if len(cleaned_df) > 0 else None
        
        noah_stats_res = stats_results.get('domain_vs_data_noah', {})
        cleaned_stats_res = stats_results.get('domain_vs_data_cleaned_nodup', {})
        
        # Noah dataset card
        if best_noah is not None:
            cards.append(f"""
            <div class="card">
                <h3>🏆 Best on Noah Dataset</h3>
                <div class="metric">{best_noah['mean_f1']:.3f}</div>
                <div class="detail">{MODEL_LABELS[best_noah['model']]}</div>
                <div class="detail">{ENCODING_LABELS[best_noah['encoding']]}</div>
            </div>
            """)
        
        # Cleaned dataset card
        if best_cleaned is not None:
            cards.append(f"""
            <div class="card">
                <h3>🏆 Best on Cleaned Dataset</h3>
                <div class="metric">{best_cleaned['mean_f1']:.3f}</div>
                <div class="detail">{MODEL_LABELS[best_cleaned['model']]}</div>
                <div class="detail">{ENCODING_LABELS[best_cleaned['encoding']]}</div>
            </div>
            """)
        
        # Domain vs Data-Driven card
        if cleaned_stats_res:
            cards.append(f"""
            <div class="card">
                <h3>📊 Domain vs Data-Driven</h3>
                <div class="metric">{'Data-Driven' if cleaned_stats_res.get('data_driven_mean', 0) > cleaned_stats_res.get('domain_mean', 0) else 'Domain'}</div>
                <div class="detail">p = {cleaned_stats_res.get('p_value', 1):.4f}</div>
                <div class="detail">Effect: {cleaned_stats_res.get('effect_interpretation', 'N/A')}</div>
            </div>
            """)
        
        # Dataset size effect card
        if best_noah is not None and best_cleaned is not None:
            cards.append(f"""
            <div class="card">
                <h3>📈 Dataset Size Effect</h3>
                <div class="metric">+{(best_cleaned['mean_f1'] - best_noah['mean_f1']):.3f}</div>
                <div class="detail">Cleaned vs Noah</div>
            </div>
            """)

    if has_st:
        # Species transfer summary cards
        best_st = species_transfer_df.sort_values('mixed_f1', ascending=False).iloc[0]
        cards.append(f"""
        <div class="card">
            <h3>🌍 Best Mixed Transfer</h3>
            <div class="metric">{best_st['mixed_f1']:.3f}</div>
            <div class="detail">{MODEL_LABELS.get(best_st['model'], best_st['model'])}</div>
            <div class="detail">{ENCODING_LABELS.get(best_st['encoding'], best_st['encoding'])}</div>
        </div>
        """)
        if species_transfer_stats and "summary" in species_transfer_stats:
            s = species_transfer_stats["summary"]
            improvement = s.get("avg_mixed_vs_human", 0)
            n_sig = s.get("n_significant", 0)
            n_total = s.get("n_total", 0)
            cards.append(f"""
            <div class="card">
                <h3>📊 Mixed vs Human-only</h3>
                <div class="metric">{improvement:+.3f}</div>
                <div class="detail">Avg F1 improvement</div>
                <div class="detail">{n_sig}/{n_total} significant</div>
            </div>
            """)
    
    cards_html = f"""
    <div class="summary-cards">
        {''.join(cards)}
    </div>
    """
    return cards_html


def create_statistical_table(stats_results: dict) -> str:
    """Create HTML table for statistical test results."""
    pairwise_rows = []
    threeway_rows = []
    
    # Domain-driven (engineered) vs Data-driven comparison
    available_datasets = [d for d in ['noah', 'cleaned_nodup'] if f'domain_vs_data_{d}' in stats_results]
    for dataset in available_datasets:
        key = f'domain_vs_data_{dataset}'
        if key in stats_results:
            s = stats_results[key]
            sig_marker = '✓' if s['significant'] else '✗'
            pairwise_rows.append(f"""
            <tr>
                <td>{DATASET_LABELS[dataset]}</td>
                <td>Engineered vs {ENCODING_LABELS[s['data_driven_encoding']]}</td>
                <td>{s['domain_mean']:.4f} ± {s['domain_std']:.4f}</td>
                <td>{s['data_driven_mean']:.4f} ± {s['data_driven_std']:.4f}</td>
                <td>{s['t_statistic']:.3f}</td>
                <td>{s['p_value']:.4f}</td>
                <td>{s['cohens_d']:.3f} ({s['effect_interpretation']})</td>
                <td class="{'sig-yes' if s['significant'] else 'sig-no'}">{sig_marker}</td>
            </tr>
            """)
    
    # Noah's original features vs Data-driven comparison
    for dataset in available_datasets:
        key = f'original_vs_data_{dataset}'
        if key in stats_results:
            s = stats_results[key]
            sig_marker = '✓' if s['significant'] else '✗'
            pairwise_rows.append(f"""
            <tr>
                <td>{DATASET_LABELS[dataset]}</td>
                <td>Noah's Original vs {ENCODING_LABELS[s['data_driven_encoding']]}</td>
                <td>{s['original_mean']:.4f} ± {s['original_std']:.4f}</td>
                <td>{s['data_driven_mean']:.4f} ± {s['data_driven_std']:.4f}</td>
                <td>{s['t_statistic']:.3f}</td>
                <td>{s['p_value']:.4f}</td>
                <td>{s['cohens_d']:.3f} ({s['effect_interpretation']})</td>
                <td class="{'sig-yes' if s['significant'] else 'sig-no'}">{sig_marker}</td>
            </tr>
            """)
    
    # Engineered vs Original comparison
    for dataset in available_datasets:
        key = f'engineered_vs_original_{dataset}'
        if key in stats_results:
            s = stats_results[key]
            sig_marker = '✓' if s['significant'] else '✗'
            pairwise_rows.append(f"""
            <tr>
                <td>{DATASET_LABELS[dataset]}</td>
                <td>Engineered vs Noah's Original</td>
                <td>{s['engineered_mean']:.4f} ± {s['engineered_std']:.4f}</td>
                <td>{s['original_mean']:.4f} ± {s['original_std']:.4f}</td>
                <td>{s['t_statistic']:.3f}</td>
                <td>{s['p_value']:.4f}</td>
                <td>{s['cohens_d']:.3f} ({s['effect_interpretation']})</td>
                <td class="{'sig-yes' if s['significant'] else 'sig-no'}">{sig_marker}</td>
            </tr>
            """)
    
    # Three-way comparisons
    for dataset in available_datasets:
        key = f'three_way_{dataset}'
        if key in stats_results:
            s = stats_results[key]
            sig_marker = '✓' if s['significant'] else '✗'
            threeway_rows.append(f"""
            <tr>
                <td>{DATASET_LABELS[dataset]}</td>
                <td>{s['engineered_mean']:.4f} ± {s['engineered_std']:.4f}</td>
                <td>{s['original_mean']:.4f} ± {s['original_std']:.4f}</td>
                <td>{s['data_driven_mean']:.4f} ± {s['data_driven_std']:.4f}<br/>({ENCODING_LABELS[s['data_driven_encoding']]})</td>
                <td>{s['f_statistic']:.3f}</td>
                <td>{s['anova_p']:.4f}</td>
                <td class="{'sig-yes' if s['significant'] else 'sig-no'}">{sig_marker}</td>
                <td><strong>{s['best_approach']}</strong></td>
            </tr>
            """)
    
    table_html = f"""
    <h4>Pairwise Comparisons</h4>
    <table id="pairwiseTable" class="stats-table">
        <thead>
            <tr>
                <th onclick="sortTable('pairwiseTable', 0)">Dataset ↕</th>
                <th onclick="sortTable('pairwiseTable', 1)">Comparison ↕</th>
                <th onclick="sortTable('pairwiseTable', 2)">Approach 1 ↕</th>
                <th onclick="sortTable('pairwiseTable', 3)">Approach 2 ↕</th>
                <th onclick="sortTable('pairwiseTable', 4)">t-statistic ↕</th>
                <th onclick="sortTable('pairwiseTable', 5)">p-value ↕</th>
                <th onclick="sortTable('pairwiseTable', 6)">Cohen's d ↕</th>
                <th onclick="sortTable('pairwiseTable', 7)">Sig. (α=0.05) ↕</th>
            </tr>
        </thead>
        <tbody>
            {''.join(pairwise_rows)}
        </tbody>
    </table>
    
    <h4>Three-Way Comparison (ANOVA)</h4>
    <table id="threewayTable" class="stats-table">
        <thead>
            <tr>
                <th onclick="sortTable('threewayTable', 0)">Dataset ↕</th>
                <th onclick="sortTable('threewayTable', 1)">Engineered (37) ↕</th>
                <th onclick="sortTable('threewayTable', 2)">Noah's Original (31) ↕</th>
                <th onclick="sortTable('threewayTable', 3)">Data-Driven (Best) ↕</th>
                <th onclick="sortTable('threewayTable', 4)">F-statistic ↕</th>
                <th onclick="sortTable('threewayTable', 5)">ANOVA p-value ↕</th>
                <th onclick="sortTable('threewayTable', 6)">Sig. (α=0.05) ↕</th>
                <th onclick="sortTable('threewayTable', 7)">Best Approach ↕</th>
            </tr>
        </thead>
        <tbody>
            {''.join(threeway_rows)}
        </tbody>
    </table>
    """
    return table_html


def create_full_results_table(summary_df: pd.DataFrame) -> str:
    """Create sortable HTML table with all results."""
    df = summary_df.sort_values(['dataset', 'mean_f1'], ascending=[True, False]).copy()
    
    rows = []
    for _, row in df.iterrows():
        rows.append(f"""
        <tr>
            <td>{row['dataset']}</td>
            <td>{MODEL_LABELS[row['model']]}</td>
            <td>{ENCODING_LABELS[row['encoding']]}</td>
            <td><strong>{row['mean_f1']:.4f}</strong></td>
            <td>± {row['std_f1']:.4f}</td>
            <td>{row['n_features']}</td>
            <td>{row['n_samples']}</td>
        </tr>
        """)
    
    table_html = f"""
    <table class="results-table" id="resultsTable">
        <thead>
            <tr>
                <th onclick="sortTable('resultsTable', 0)">Dataset ↕</th>
                <th onclick="sortTable('resultsTable', 1)">Model ↕</th>
                <th onclick="sortTable('resultsTable', 2)">Encoding ↕</th>
                <th onclick="sortTable('resultsTable', 3)">Mean F1 ↕</th>
                <th>Std F1</th>
                <th onclick="sortTable('resultsTable', 5)">Features ↕</th>
                <th onclick="sortTable('resultsTable', 6)">Samples ↕</th>
            </tr>
        </thead>
        <tbody>
            {''.join(rows)}
        </tbody>
    </table>
    """
    return table_html


# =============================================================================
# HTML REPORT GENERATION
# =============================================================================

def create_dataset_comparison_plots() -> tuple:
    """
    Create dataset comparison visualizations by reading CSV files directly.
    
    Returns
    -------
    tuple
        (class_balance_plot, distribution_plot)
    """
    try:
        # Try to load CSV files directly
        base_path = Path(__file__).parent.parent.parent / "data" / "processed"
        noah_file = base_path / "noah_cleaned.csv"
        cleaned_file = base_path / "cleaned_mutations_nodup.csv"
        
        if not noah_file.exists() or not cleaned_file.exists():
            raise FileNotFoundError(f"Dataset CSV files not found: {noah_file} or {cleaned_file}")
        
        # Read CSV files (they use semicolon as delimiter)
        noah_df = pd.read_csv(noah_file, sep=';')
        cleaned_df = pd.read_csv(cleaned_file, sep=';')
        
        # Noah's dataset uses numeric codes for effects (0, 1, 2), convert to text labels
        effect_mapping = {0: 'loss-of-function', 1: 'no-net-effect', 2: 'gain-of-function'}
        if noah_df['effect'].dtype in ['int64', 'int32', 'float64']:
            noah_df['effect'] = noah_df['effect'].map(effect_mapping)
        
        # Compute statistics for both datasets
        datasets = {'noah': noah_df, 'cleaned_nodup': cleaned_df}
        dataset_labels = ["Noah's Dataset", "Cleaned Dataset"]
        
        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Class Balance Comparison
        effects = ['loss-of-function', 'no-net-effect', 'gain-of-function']
        effect_labels = ['Loss-of-Function', 'No-Net-Effect', 'Gain-of-Function']
        colors = ['#d62728', '#7f7f7f', '#2ca02c']
        
        x = np.arange(len(datasets))
        width = 0.25
        
        for i, effect in enumerate(effects):
            percentages = []
            for dataset_name, df in datasets.items():
                # Count effect occurrences (lowercase column name)
                effect_count = len(df[df['effect'] == effect])
                total_count = len(df)
                pct = (effect_count / total_count * 100) if total_count > 0 else 0
                percentages.append(pct)
            
            offset = width * (i - 1)
            ax1.bar(x + offset, percentages, width, label=effect_labels[i], color=colors[i], alpha=0.8)
        
        ax1.set_xlabel('Dataset', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold')
        ax1.set_title('Class Balance Across Datasets', fontsize=12, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(dataset_labels)
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_ylim(0, 60)
        
        # Plot 2: Subunit Distribution Comparison
        subunits = ['alpha', 'beta', 'gamma']
        subunit_labels = ['Alpha (α)', 'Beta (β)', 'Gamma (γ)']
        colors_sub = ['#1f77b4', '#ff7f0e', '#2ca02c']
        
        for i, subunit in enumerate(subunits):
            percentages = []
            for dataset_name, df in datasets.items():
                # Count subunit occurrences (column name is 'protein_subunit')
                subunit_count = len(df[df['protein_subunit'] == subunit])
                total_count = len(df)
                pct = (subunit_count / total_count * 100) if total_count > 0 else 0
                percentages.append(pct)
            
            offset = width * (i - 1)
            ax2.bar(x + offset, percentages, width, label=subunit_labels[i], color=colors_sub[i], alpha=0.8)
        
        ax2.set_xlabel('Dataset', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold')
        ax2.set_title('Subunit Distribution Across Datasets', fontsize=12, fontweight='bold')
        ax2.set_xticks(x)
        ax2.set_xticklabels(dataset_labels)
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        ax2.set_ylim(0, 60)
        
        plt.tight_layout()
        
        img_data = BytesIO()
        plt.savefig(img_data, format='png', dpi=150, bbox_inches='tight')
        img_data.seek(0)
        plt.close()
        
        img_base64 = base64.b64encode(img_data.read()).decode()
        
        return f'data:image/png;base64,{img_base64}'
    
    except (FileNotFoundError, KeyError, ValueError, pd.errors.ParserError) as e:
        # Return placeholder image if data not available
        print(f"Warning: Could not create dataset comparison plots: {e}")
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.text(0.5, 0.5, 'Dataset comparison data not available', 
                ha='center', va='center', fontsize=14, color='gray')
        ax.axis('off')
        
        img_data = BytesIO()
        plt.savefig(img_data, format='png', dpi=150, bbox_inches='tight')
        img_data.seek(0)
        plt.close()
        
        img_base64 = base64.b64encode(img_data.read()).decode()
        return f'data:image/png;base64,{img_base64}'


def create_dataset_comparison() -> str:
    """Create comprehensive comparison visualization of both datasets."""
    try:
        stats = load_all_datasets()
    except Exception as e:
        print(f"Warning: Could not load datasets: {e}")
        # Return empty image if datasets not available
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.text(0.5, 0.5, 'Cleaned dataset not yet generated', 
                ha='center', va='center', fontsize=14)
        ax.axis('off')
        img_data = BytesIO()
        plt.savefig(img_data, format='png', dpi=150, bbox_inches='tight')
        img_data.seek(0)
        plt.close()
        img_base64 = base64.b64encode(img_data.read()).decode()
        return f'data:image/png;base64,{img_base64}'
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    datasets = ['noah', 'cleaned_nodup']
    dataset_names = ["Noah's\\nDataset", "Cleaned\\nDataset"]
    colors_scheme = ['#9467bd', '#1f77b4']
    
    # 1. Sample counts comparison
    ax = axes[0, 0]
    sample_counts = [stats[ds]['total_samples'] for ds in datasets]
    bars = ax.bar(dataset_names, sample_counts, color=colors_scheme, alpha=0.7, edgecolor='black', linewidth=1.5)
    for bar, count in zip(bars, sample_counts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 3,
                f'{count}',
                ha='center', va='bottom', fontweight='bold', fontsize=11)
    ax.set_ylabel('Number of Samples', fontsize=11, fontweight='bold')
    ax.set_title('Total Sample Count', fontsize=12, fontweight='bold')
    ax.set_ylim(0, max(sample_counts) * 1.15)
    ax.grid(axis='y', alpha=0.3)
    
    # 2. Class distribution
    ax = axes[0, 1]
    effects = ['loss-of-function', 'no-net-effect', 'gain-of-function']
    effect_labels = ['Loss', 'No-Net', 'Gain']
    x = np.arange(len(effects))
    width = 0.35
    
    for i, ds in enumerate(datasets):
        counts = [stats[ds]['effect_dist'].get(eff, 0) for eff in effects]
        ax.bar(x + i*width - width/2, counts, width, label=dataset_names[i].replace('\\n', ' '),
               color=colors_scheme[i], alpha=0.7, edgecolor='black', linewidth=1)
    
    ax.set_ylabel('Number of Mutations', fontsize=11, fontweight='bold')
    ax.set_title('Class Distribution', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(effect_labels)
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    
    # 3. Class balance percentages
    ax = axes[1, 0]
    x_pos = np.arange(len(datasets))
    
    for i, effect in enumerate(effects):
        percentages = [stats[ds]['effect_pct'].get(effect, 0) for ds in datasets]
        if i == 0:
            bottom = np.zeros(len(datasets))
        ax.bar(x_pos, percentages, 0.6, label=effect_labels[i], bottom=bottom if i > 0 else None,
               alpha=0.8, edgecolor='white', linewidth=1.5)
        if i == 0:
            bottom = np.array(percentages)
        else:
            bottom += np.array(percentages)
    
    ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold')
    ax.set_title('Class Balance (% of total)', fontsize=12, fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(dataset_names)
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    
    # 4. Filtering summary
    ax = axes[1, 1]
    ax.axis('off')
    
    summary_text = f"""
    DATASET COMPARISON SUMMARY
    
    Noah's Dataset: {stats['noah']['total_samples']} samples
    • Pre-cleaned by Noah for thesis
    • May contain some duplicate mutations
    
    Cleaned Dataset: {stats['cleaned_nodup']['total_samples']} samples
    • Extended mutation collection
    • Duplicates removed (keeping first occurrence)
    • Additional {stats['cleaned_nodup']['total_samples'] - stats['noah']['total_samples']} samples (+{((stats['cleaned_nodup']['total_samples'] - stats['noah']['total_samples'])/stats['noah']['total_samples']*100):.1f}%)
    
    KEY DIFFERENCES:
    • Sample count: {stats['cleaned_nodup']['total_samples']} vs {stats['noah']['total_samples']}
    • Additional mutations: +{stats['cleaned_nodup']['total_samples'] - stats['noah']['total_samples']}
    • Increase: +{((stats['cleaned_nodup']['total_samples'] - stats['noah']['total_samples'])/stats['noah']['total_samples']*100):.1f}%
    """
    
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    
    img_data = BytesIO()
    plt.savefig(img_data, format='png', dpi=150, bbox_inches='tight')
    img_data.seek(0)
    plt.close()
    
    img_base64 = base64.b64encode(img_data.read()).decode()
    
    return f'data:image/png;base64,{img_base64}'


def create_dataset_similarity_venn() -> str:
    """Create Venn diagram showing dataset overlap between Noah's and Cleaned datasets."""
    from matplotlib.patches import Circle
    
    # Two-way Venn diagram
    comparison = load_and_compare_datasets()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Noah's dataset circle (left)
    noah_circle = Circle((0.35, 0.5), 0.25, color='#1f77b4', alpha=0.3, label="Noah's Dataset")
    ax.add_patch(noah_circle)
    
    # Cleaned dataset circle (right)
    cleaned_circle = Circle((0.65, 0.5), 0.25, color='#2ca02c', alpha=0.3, label='Cleaned Dataset')
    ax.add_patch(cleaned_circle)
    
    # Add text labels
    # Only in Noah
    ax.text(0.2, 0.5, f"{comparison['only_noah_count']}\nOnly in\nNoah's", 
            ha='center', va='center', fontsize=14, fontweight='bold')
    
    # Overlap
    ax.text(0.5, 0.5, f"{comparison['common_count']}\nCommon", 
            ha='center', va='center', fontsize=14, fontweight='bold')
    
    # Only in Cleaned
    ax.text(0.8, 0.5, f"{comparison['only_cleaned_count']}\nOnly in\nCleaned", 
            ha='center', va='center', fontsize=14, fontweight='bold')
    
    # Add titles
    noah_title = f"Noah's Dataset\n({comparison['noah_unique']} unique"
    if comparison['noah_duplicates_count'] > 0:
        noah_title += f", {comparison['noah_duplicates_count']} duplicates"
    noah_title += ")"
    
    ax.text(0.35, 0.82, noah_title, 
            ha='center', va='center', fontsize=11, fontweight='bold', color='#1f77b4')
    
    cleaned_title = f"Cleaned Dataset\n({comparison['cleaned_unique']} unique"
    if comparison['cleaned_duplicates_count'] > 0:
        cleaned_title += f", {comparison['cleaned_duplicates_count']} duplicates"
    cleaned_title += ")"
    
    ax.text(0.65, 0.82, cleaned_title, 
            ha='center', va='center', fontsize=11, fontweight='bold', color='#2ca02c')
    
    # Add similarity metrics
    metrics_text = (
        f"Jaccard Similarity: {comparison['jaccard_similarity']:.2%}\n"
        f"Overlap Coefficient: {comparison['overlap_coefficient']:.2%}"
    )
    ax.text(0.5, 0.15, metrics_text, ha='center', va='center', 
            fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.set_title('Dataset Overlap Analysis (Unique Mutations)', fontsize=14, fontweight='bold', pad=20)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.axis('off')
    
    plt.tight_layout()
    
    img_data = BytesIO()
    plt.savefig(img_data, format='png', dpi=150, bbox_inches='tight')
    img_data.seek(0)
    plt.close()
    
    img_base64 = base64.b64encode(img_data.read()).decode()
    
    return f'data:image/png;base64,{img_base64}'


def create_unique_mutations_comparison() -> str:
    """Create bar chart comparing unique mutations by category."""
    comparison = load_and_compare_datasets()
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # Plot 1: By Effect
    ax1 = axes[0]
    effects = ['loss-of-function', 'no-net-effect', 'gain-of-function']
    effect_labels = ['Loss-of-Function', 'No-Net-Effect', 'Gain-of-Function']
    
    noah_only_effects = [comparison['only_noah_analysis']['effects'].get(e, 0) for e in effects]
    cleaned_only_effects = [comparison['only_cleaned_analysis']['effects'].get(e, 0) for e in effects]
    
    x = np.arange(len(effects))
    width = 0.35
    
    ax1.bar(x - width/2, noah_only_effects, width, label="Only in Noah's", color='#1f77b4', alpha=0.7)
    ax1.bar(x + width/2, cleaned_only_effects, width, label='Only in Cleaned', color='#2ca02c', alpha=0.7)
    
    ax1.set_xlabel('Effect', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Count', fontsize=11, fontweight='bold')
    ax1.set_title('Unique Mutations by Effect', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(effect_labels, rotation=15, ha='right')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Plot 2: By Subunit
    ax2 = axes[1]
    subunits = ['alpha', 'beta', 'gamma']
    subunit_labels = ['Alpha (α)', 'Beta (β)', 'Gamma (γ)']
    
    noah_only_subunits = [comparison['only_noah_analysis']['subunits'].get(s, 0) for s in subunits]
    cleaned_only_subunits = [comparison['only_cleaned_analysis']['subunits'].get(s, 0) for s in subunits]
    
    x = np.arange(len(subunits))
    
    ax2.bar(x - width/2, noah_only_subunits, width, label="Only in Noah's", color='#1f77b4', alpha=0.7)
    ax2.bar(x + width/2, cleaned_only_subunits, width, label='Only in Cleaned', color='#2ca02c', alpha=0.7)
    
    ax2.set_xlabel('Subunit', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Count', fontsize=11, fontweight='bold')
    ax2.set_title('Unique Mutations by Subunit', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(subunit_labels)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    # Plot 3: By Species
    ax3 = axes[2]
    species = ['mouse', 'human']
    species_labels = ['Mouse', 'Human']
    
    noah_only_species = [comparison['only_noah_analysis']['species'].get(s, 0) for s in species]
    cleaned_only_species = [comparison['only_cleaned_analysis']['species'].get(s, 0) for s in species]
    
    x = np.arange(len(species))
    
    ax3.bar(x - width/2, noah_only_species, width, label="Only in Noah's", color='#1f77b4', alpha=0.7)
    ax3.bar(x + width/2, cleaned_only_species, width, label='Only in Cleaned', color='#2ca02c', alpha=0.7)
    
    ax3.set_xlabel('Species', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Count', fontsize=11, fontweight='bold')
    ax3.set_title('Unique Mutations by Species', fontsize=12, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(species_labels)
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    img_data = BytesIO()
    plt.savefig(img_data, format='png', dpi=150, bbox_inches='tight')
    img_data.seek(0)
    plt.close()
    
    img_base64 = base64.b64encode(img_data.read()).decode()
    
    return f'data:image/png;base64,{img_base64}'


def format_mutation_effect(effect: str) -> str:
    """Format effect string for display."""
    return effect.replace("-", " ").title()


def create_mutations_table_html(df: pd.DataFrame) -> str:
    """Create HTML table rows for mutations dataframe."""
    if len(df) == 0:
        return ""
    
    rows = []
    for _, row in df.iterrows():
        effect_formatted = format_mutation_effect(row["effect"])
        rows.append(f'''
                        <tr>
                            <td>{row["species"].capitalize()}</td>
                            <td>{row["protein_subunit"].capitalize()}</td>
                            <td>{row["mutation_position"]}</td>
                            <td>{row["wildtype_aa"]}</td>
                            <td>{row["variant_aa"]}</td>
                            <td>{effect_formatted}</td>
                        </tr>
        ''')
    return ''.join(rows)


def generate_html_report(
    summary_df: pd.DataFrame,
    seed_df: pd.DataFrame,
    stats_results: dict,
    output_path: Path,
    species_transfer_df: Optional[pd.DataFrame] = None,
    species_transfer_stats: Optional[dict] = None,
    importance_records: Optional[list[dict]] = None,
) -> None:
    """Generate the complete HTML report."""
    
    # Check if we have standard comparison data
    has_standard_data = len(summary_df) > 0 and len(seed_df) > 0
    
    # Generate standard comparison plots only if data exists
    if has_standard_data:
        print("Generating plots...")
        heatmap_noah = create_heatmap_model_encoding(summary_df, 'noah')
        heatmap_cleaned = create_heatmap_model_encoding(summary_df, 'cleaned_nodup')
        bar_comparison = create_grouped_bar_comparison(summary_df)
        box_noah = create_box_plots(seed_df, 'noah')
        box_cleaned = create_box_plots(seed_df, 'cleaned_nodup')
        model_ranking = create_model_ranking_chart(summary_df)
        domain_vs_data = create_domain_vs_data_chart(summary_df)
        original_vs_data = create_original_vs_data_chart(summary_df)
        three_way_comparison = create_three_way_comparison_chart(summary_df)
        improvement_chart = create_dataset_improvement_chart(stats_results)
    else:
        print("Skipping standard comparison plots (no data)...")
        heatmap_noah = heatmap_cleaned = bar_comparison = ""
        box_noah = box_cleaned = model_ranking = ""
        domain_vs_data = original_vs_data = three_way_comparison = ""
        improvement_chart = ""
    
    # Generate species transfer plots if data available
    species_transfer_comparison_overall = ""
    species_transfer_comparison_per_exp = ""
    species_transfer_improvement_plot = ""
    has_species_transfer = species_transfer_df is not None and len(species_transfer_df) > 0
    
    if has_species_transfer:
        print("Generating species transfer plots...")
        species_transfer_comparison_overall, species_transfer_comparison_per_exp = create_species_transfer_comparison_plot(species_transfer_df)
        species_transfer_improvement_plot = create_species_transfer_improvement_plot(
            species_transfer_df, species_transfer_stats or {}
        )
    
    print("Generating dataset comparison plots...")
    dataset_comparison = create_dataset_comparison_plots()
    two_dataset_comparison = create_dataset_comparison()
    
    print("Loading dataset comparison data...")
    dataset_comp_data = load_and_compare_datasets()
    
    print("Generating dataset similarity plots...")
    dataset_venn = create_dataset_similarity_venn()
    unique_mutations_plot = create_unique_mutations_comparison()
    
    print("Generating HTML components...")
    summary_cards = create_executive_summary_cards(
        summary_df, stats_results,
        species_transfer_df=species_transfer_df,
        species_transfer_stats=species_transfer_stats,
    )
    stats_table = create_statistical_table(stats_results)
    results_table = create_full_results_table(summary_df)
    
    # Build conditional sections as strings
    standard_results_section = ""
    standard_model_section = ""
    standard_encoding_section = ""
    standard_stats_section = ""
    
    if has_standard_data:
        standard_results_section = f'''
        <section class="section">
            <h2>📈 Results by Dataset</h2>
            
            <h3>Noah's Datase</h3>
            <img src="{heatmap_noah}" alt="Heatmap Noah Dataset">
            <img src="{box_noah}" alt="Box Plots Noah Dataset">
            
            <h3>Cleaned Dataset</h3>
            <img src="{heatmap_cleaned}" alt="Heatmap Extended Dataset">
            <img src="{box_cleaned}" alt="Box Plots Extended Dataset">
        </section>
        '''
        
        standard_model_section = f'''
        <section class="section">
            <h2>🤖 Model Comparison</h2>
            
            <img src="{model_ranking}" alt="Model Ranking">
            
            <div class="key-finding">
                <h4>📌 Model Insights</h4>
                <p>Tree-based ensemble methods (LightGBM, Random Forest) and KNN consistently outperform 
                linear models (Logistic Regression, SVM) across both datasets and encoding strategies. This suggests 
                the decision boundary for variant effect prediction is non-linear and requires flexible models to 
                capture complex genotype-phenotype relationships.</p>
            </div>
        </section>
        '''
        
        standard_encoding_section = f'''
        <section class="section">
            <h2>🔤 Encoding Comparison</h2>
            
            <h3>Dataset Comparison by Encoding</h3>
            <img src="{bar_comparison}" alt="Encoding Comparison">
            
            <h3>Three-Way Comparison: All Feature Engineering Approaches</h3>
            <img src="{three_way_comparison}" alt="Three-Way Comparison">
            <p style="font-size: 0.9rem; color: #666; margin-top: 10px;">
            <strong>Complete Comparison:</strong> This visualization compares all three feature engineering strategies:
            <ul style="margin-left: 20px; font-size: 0.9rem; color: #666;">
                <li><strong style="color: #d62728;">Engineered (37 features):</strong> Simpler expert-designed features without PDB data</li>
                <li><strong style="color: #9467bd;">Noah's Original (31 features):</strong> PDB-enhanced features from thesis (includes RSA, C-beta density, B-factor)</li>
                <li><strong style="color: #1f77b4;">Data-Driven (Best):</strong> Pure sequence-based approaches (ordinal/onehot/fullseq)</li>
            </ul>
            This directly answers: <em>Which feature engineering approach performs best overall?</em>
            </p>
            
            <h3>Domain-Driven vs Data-Driven</h3>
            <img src="{domain_vs_data}" alt="Domain vs Data Driven">
            
            <h3>Noah's Original Features vs Data-Driven</h3>
            <img src="{original_vs_data}" alt="Original Features vs Data Driven">
            <p style="font-size: 0.9rem; color: #666; margin-top: 10px;">
            <strong>Note:</strong> Noah's original features (31) include PDB-derived structural features 
            (RSA, C-beta density, B-factor) that were the top-3 most important features in his thesis. 
            These are compared against pure sequence-based data-driven approaches to assess whether 
            3D structural information justifies the additional complexity.
            </p>
            
            <div class="key-finding">
                <h4>📊 Encoding Insights</h4>
                <p>Data-driven encodings (particularly one-hot and ordinal) achieve competitive or slightly better 
                performance compared to domain-driven engineered features when paired with flexible models like 
                ensemble methods. However, engineered features show more consistent performance across different 
                models and may offer better interpretability.</p>
            </div>
        </section>
        '''
        
        effects_df = stats_results.get('dataset_effects', pd.DataFrame())
        if len(effects_df) > 0 and 'improvement' in effects_df.columns:
            avg_improvement = effects_df['improvement'].mean()
        else:
            avg_improvement = 0.0
        standard_stats_section = f'''
        <section class="section">
            <h2>📊 Statistical Analysis</h2>
            
            <h3>Comprehensive Feature Engineering Comparison</h3>
            <p>Complete statistical analysis comparing all three feature engineering approaches:</p>
            <ul style="margin-left: 20px; font-size: 0.95rem;">
                <li><strong>Pairwise Comparisons:</strong> Paired t-tests for each pair of approaches</li>
                <li><strong>Three-Way ANOVA:</strong> Overall test to determine if there are significant differences among all three approaches</li>
            </ul>
            {stats_table}
            <p style="font-size: 0.9rem; color: #666; margin-top: 10px;">
            <strong>Interpretation:</strong> 
            <ul style="margin-left: 20px; font-size: 0.9rem; color: #666;">
                <li>Pairwise comparisons show Cohen's d effect sizes: small (0.2), medium (0.5), large (0.8+)</li>
                <li>Three-way ANOVA F-statistic tests if any approach is significantly different from others</li>
                <li>"Best Approach" shows which has highest mean F1 score across all models</li>
            </ul>
            </p>
            
            <h3>Dataset Size Effect</h3>
            <p>Performance improvement when using the larger cleaned dataset compared to 
            Noah's original dataset.</p>
            <img src="{improvement_chart}" alt="Dataset Improvement">
            
            <div class="key-finding">
                <h4>📈 Statistical Insights</h4>
                <p>The larger dataset consistently improves performance with an average improvement of 
                <strong>+{avg_improvement:.3f}</strong> F1 points 
                across all model-encoding combinations. This demonstrates that <strong>data quantity matters</strong> 
                for variant effect prediction, and collecting more validated mutation data can significantly improve 
                model accuracy.</p>
            </div>
        </section>
        '''
    
    # ---- Feature Importance section ----
    feature_importance_section = ""
    if importance_records:
        print("Generating feature importance plots...")
        importance_heatmap = create_importance_heatmap(importance_records)
        importance_bump = create_importance_bump_chart(importance_records)
        consensus_table = create_consensus_features_table(importance_records)
        
        # Pre-compute img tags (avoids nested f-string issues)
        if importance_heatmap:
            heatmap_img_tag = f'<img src="{importance_heatmap}" alt="Feature Importance Rank Heatmap">'
        else:
            heatmap_img_tag = '<p><em>No importance data available for heatmap.</em></p>'
        if importance_bump:
            bump_img_tag = f'<img src="{importance_bump}" alt="Feature Importance Bump Chart">'
        else:
            bump_img_tag = '<p><em>No importance data available for bump chart.</em></p>'
        
        # Build methods summary text
        methods_found = sorted({r['method'] for r in importance_records})
        methods_desc_parts = []
        for m in methods_found:
            if m == 'shap':
                methods_desc_parts.append('<strong>SHAP</strong> (tree-based models: LightGBM, Random Forest)')
            elif m == 'coefficient':
                methods_desc_parts.append('<strong>Coefficient magnitude</strong> (linear models: Logistic Regression, SVM-Linear)')
            elif m == 'permutation':
                methods_desc_parts.append('<strong>Permutation importance</strong> (non-linear models without built-in importance: SVM-RBF, KNN)')
            elif m == 'builtin':
                methods_desc_parts.append('<strong>Built-in feature importance</strong> (tree-based models)')
        methods_list_html = ''.join(f'<li>{p}</li>' for p in methods_desc_parts)
        
        n_models = len({r['model_name'] for r in importance_records})
        n_encodings = len({r['encoding'] for r in importance_records})
        encoding_list = ', '.join(
            ENCODING_LABELS.get(e, e)
            for e in _sorted_keys(list({r['encoding'] for r in importance_records}), ENCODING_ORDER)
        )
        
        feature_importance_section = f'''
        <section class="section">
            <h2>🔍 Feature Importance Analysis</h2>
            
            <p>Feature importance was computed for <strong>{n_models} models</strong> across 
            <strong>{n_encodings} interpretable encodings</strong> ({encoding_list}).
            Different importance methods were used depending on the model type:</p>
            <ul style="margin-left: 20px; font-size: 0.95rem; margin-bottom: 15px;">
                {methods_list_html}
            </ul>
            <p style="font-size: 0.9rem; color: #666;">Note: Only encodings with named, interpretable features 
            are shown. Sequence-based encodings (ordinal, one-hot, full-sequence) are omitted as their feature 
            indices lack biological meaning.</p>
            
            <h3>Feature Rank Heatmap</h3>
            <p>Each cell shows the feature's <strong>rank</strong> within that model (1 = most important).
            Using ranks instead of raw importance values makes columns directly comparable despite different
            importance scales across methods (SHAP, coefficients, permutation). Darker cells indicate higher importance.</p>
            {heatmap_img_tag}
            
            <h3>Rank Consistency Across Models</h3>
            <p>The bump chart below tracks how each feature's rank changes across models.
            <strong>Flat lines</strong> indicate features that are consistently important regardless of model type —
            these are the most robust predictors. <strong>Steep lines</strong> indicate features that are important
            for specific model types only.</p>
            {bump_img_tag}
            
            <h3>Consensus Top Features</h3>
            <p>Features ranked by mean rank across all models for each encoding. 
            <span style="background-color: #e8f5e9; padding: 2px 6px;">Highlighted rows</span> indicate 
            features that appear in the top-10 for <em>all</em> models — these are the most robustly important 
            features regardless of model choice.</p>
            {consensus_table}
            
            <div class="key-finding">
                <h4>🔍 Feature Importance Insights</h4>
                <p>Features that consistently rank highly across different model types (SHAP for trees, 
                coefficients for linear models, permutation for others) represent the most robust 
                predictors of variant effects. Cross-model agreement strengthens confidence that 
                these features capture genuine biological signal rather than model-specific artefacts.</p>
            </div>
        </section>
        '''
    
    # Format mutation tables
    only_cleaned_table = create_mutations_table_html(dataset_comp_data['only_cleaned_df'])
    only_noah_table = create_mutations_table_html(dataset_comp_data['only_noah_df'])
    
    # Create Noah unique section
    if dataset_comp_data['only_noah_count'] == 0:
        noah_unique_section = "<p>All mutations in Noah's dataset are also present in the Cleaned dataset.</p>"
    else:
        noah_unique_section = f"""<p>These {dataset_comp_data['only_noah_count']} mutations appear in Noah's dataset but are not in the Cleaned dataset. 
            This could indicate differences in data sources or additional filtering criteria applied to the Cleaned dataset:</p>
            
            <div style="max-height: 400px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; margin: 20px 0;">
                <table style="font-size: 0.85rem; margin: 0;">
                    <thead style="position: sticky; top: 0; background: var(--bg-light); z-index: 1;">
                        <tr>
                            <th>Species</th>
                            <th>Subunit</th>
                            <th>Position</th>
                            <th>WT</th>
                            <th>Variant</th>
                            <th>Effect</th>
                        </tr>
                    </thead>
                    <tbody>
                        {only_noah_table}
                    </tbody>
                </table>
            </div>
            """
    
    # Get best overall model if standard data exists
    if has_standard_data and len(summary_df) > 0:
        best_overall = summary_df.sort_values('mean_f1', ascending=False).iloc[0]
        best_model_text = f"{MODEL_LABELS[best_overall['model']]}"
        best_encoding_text = f"{ENCODING_LABELS[best_overall['encoding']]}"
        best_dataset_text = f"{best_overall['dataset']}"
        best_f1_text = f"{best_overall['mean_f1']:.4f}"
    elif has_species_transfer and species_transfer_df is not None and len(species_transfer_df) > 0:
        # Derive best model from species-transfer results (using mixed_f1)
        best_st = species_transfer_df.sort_values('mixed_f1', ascending=False).iloc[0]
        best_model_text = f"{MODEL_LABELS.get(best_st['model'], best_st['model'])}"
        best_encoding_text = f"{ENCODING_LABELS.get(best_st['encoding'], best_st['encoding'])}"
        best_dataset_text = f"{best_st['dataset']}"
        best_f1_text = f"{best_st['mixed_f1']:.4f}"
    else:
        best_overall = None
        best_model_text = "N/A"
        best_encoding_text = "N/A"
        best_dataset_text = "N/A"
        best_f1_text = "N/A"
    
    # ---- Dynamic methodology variables ----
    if has_standard_data:
        n_models = len(summary_df['model'].unique())
        n_encodings = len(summary_df['encoding'].unique())
        n_datasets = len(summary_df['dataset'].unique())
        models_in_results = _sorted_keys(list(summary_df['model'].unique()), MODEL_ORDER)
    elif has_species_transfer:
        n_models = len(species_transfer_df['model'].unique())
        n_encodings = len(species_transfer_df['encoding'].unique())
        n_datasets = len(species_transfer_df['dataset'].unique())
        models_in_results = _sorted_keys(list(species_transfer_df['model'].unique()), MODEL_ORDER)
    else:
        n_models = len(MODEL_LABELS)
        n_encodings = len(ENCODING_LABELS)
        n_datasets = len(DATASET_LABELS)
        models_in_results = MODEL_ORDER
    
    models_list_html = "\n".join(
        f'                <li><strong>{MODEL_LABELS.get(m, m)}</strong></li>'
        for m in models_in_results
    )
    
    # ---- Dynamic conclusions variables ----
    if has_standard_data and len(summary_df) > 0:
        # Compute per-encoding averages
        enc_avgs = summary_df.groupby('encoding')['mean_f1'].mean()
        # Best model overall
        model_avgs = summary_df.groupby('model')['mean_f1'].mean().sort_values(ascending=False)
        best_model_name = model_avgs.index[0]
        best_model_avg_f1 = model_avgs.iloc[0]
        top_models_html = "\n".join(
            f"<li><strong>{MODEL_LABELS.get(m, m)}:</strong> Mean F1 = {v:.3f}</li>"
            for m, v in model_avgs.head(3).items()
        )
        # Per-dataset per-approach means for the domain-vs-data summary
        approach_stats_html_items = []
        for dataset in sorted(summary_df['dataset'].unique()):
            ds_df = summary_df[summary_df['dataset'] == dataset]
            for enc in ['engineered_original', 'engineered', 'combined']:
                if enc in ds_df['encoding'].values:
                    mean_val = ds_df[ds_df['encoding'] == enc]['mean_f1'].mean()
                    approach_stats_html_items.append(
                        f"<li><strong>{ENCODING_LABELS.get(enc, enc)} ({DATASET_LABELS.get(dataset, dataset)}):</strong> "
                        f"Mean F1 = {mean_val:.3f}</li>"
                    )
        approach_stats_html = "\n".join(approach_stats_html_items)
        # Dataset improvement
        if 'dataset_effects' in stats_results and len(stats_results['dataset_effects']) > 0:
            avg_improvement = stats_results['dataset_effects']['improvement'].mean()
            pct_improvement = abs(avg_improvement / (summary_df[summary_df['dataset'] == 'noah']['mean_f1'].mean() or 1)) * 100
        else:
            avg_improvement = 0.0
            pct_improvement = 0.0
        # Statistical test summaries
        stats_summary_items = []
        for key in sorted(stats_results.keys()):
            if key.startswith('domain_vs_data_') or key.startswith('original_vs_data_') or key.startswith('eng_vs_original_'):
                res = stats_results[key]
                if 'p_value' in res:
                    sig_text = "significant" if res['p_value'] < 0.05 else "not significant"
                    stats_summary_items.append(
                        f"<li>{key}: p = {res['p_value']:.4f} ({sig_text}), "
                        f"Cohen's d = {res.get('effect_size', 0):.2f}</li>"
                    )
        stats_evidence_html = "\n".join(stats_summary_items) if stats_summary_items else "<li>No pairwise statistical tests computed</li>"
    else:
        enc_avgs = pd.Series(dtype=float)
        model_avgs = pd.Series(dtype=float)
        best_model_name = "N/A"
        best_model_avg_f1 = 0.0
        top_models_html = "<li>No comparison data available</li>"
        approach_stats_html = "<li>No comparison data available</li>"
        avg_improvement = 0.0
        pct_improvement = 0.0
        stats_evidence_html = "<li>No comparison data available</li>"
    
    # ---- Dynamic dataset stats from load_all_datasets ----
    try:
        all_ds_stats = load_all_datasets()
        noah_stats = all_ds_stats.get('noah', {})
        cleaned_stats = all_ds_stats.get('cleaned_nodup', {})
        noah_n = noah_stats.get('total_samples', '?')
        cleaned_n = cleaned_stats.get('total_samples', '?')
        data_diff = cleaned_n - noah_n if isinstance(cleaned_n, int) and isinstance(noah_n, int) else '?'
    except Exception:
        noah_n = '?'
        cleaned_n = '?'
        data_diff = '?'
    
    # Pre-compute species transfer values for template
    if has_species_transfer and species_transfer_stats and "summary" in species_transfer_stats:
        st_avg_mixed_vs_human = f"{species_transfer_stats['summary']['avg_mixed_vs_human']:+.4f}"
        st_avg_cross_species_gap = f"{species_transfer_stats['summary']['avg_cross_species_gap']:+.4f}"
        st_n_human = species_transfer_df["n_human"].iloc[0] if len(species_transfer_df) > 0 else "N/A"
        st_n_mouse = species_transfer_df["n_mouse"].iloc[0] if len(species_transfer_df) > 0 else "N/A"
        st_n_seeds = species_transfer_df["n_seeds"].iloc[0] if len(species_transfer_df) > 0 else "N/A"
        st_improvement_positive = species_transfer_stats.get("summary", {}).get("avg_mixed_vs_human", 0) > 0
    else:
        st_avg_mixed_vs_human = "N/A"
        st_avg_cross_species_gap = "N/A"
        st_n_human = "N/A"
        st_n_mouse = "N/A"
        st_n_seeds = "N/A"
        st_improvement_positive = False
    
    # HTML template
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ENaC VEP Comparison Study Report</title>
    <style>
        :root {{
            --primary: #1f77b4;
            --secondary: #ff7f0e;
            --success: #2ca02c;
            --danger: #d62728;
            --bg-light: #f8f9fa;
            --bg-white: #ffffff;
            --text-dark: #212529;
            --text-muted: #6c757d;
            --border: #dee2e6;
        }}
        
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            line-height: 1.6;
            color: var(--text-dark);
            background: var(--bg-light);
            padding: 20px;
        }}
        
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: var(--bg-white);
            border-radius: 12px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            overflow: hidden;
        }}
        
        header {{
            background: linear-gradient(135deg, var(--primary), #2c5aa0);
            color: white;
            padding: 40px;
            text-align: center;
        }}
        
        header h1 {{
            font-size: 2.5rem;
            margin-bottom: 10px;
        }}
        
        header p {{
            font-size: 1.1rem;
            opacity: 0.9;
        }}
        
        .section {{
            padding: 40px;
            border-bottom: 1px solid var(--border);
        }}
        
        .section:last-child {{
            border-bottom: none;
        }}
        
        .section h2 {{
            color: var(--primary);
            font-size: 1.8rem;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 2px solid var(--primary);
        }}
        
        .section h3 {{
            color: var(--text-dark);
            font-size: 1.3rem;
            margin: 25px 0 15px 0;
        }}
        
        .section p {{
            margin: 15px 0;
            line-height: 1.7;
        }}
        
        .intro-box {{
            background: #e3f2fd;
            border-left: 4px solid var(--primary);
            padding: 20px;
            margin: 20px 0;
            border-radius: 0 8px 8px 0;
        }}
        
        .intro-box h4 {{
            color: var(--primary);
            margin-bottom: 10px;
        }}
        
        .summary-cards {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        
        .card {{
            background: var(--bg-light);
            border-radius: 8px;
            padding: 25px;
            text-align: center;
            border: 1px solid var(--border);
            transition: transform 0.2s, box-shadow 0.2s;
        }}
        
        .card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
        }}
        
        .card h3 {{
            font-size: 1rem;
            color: var(--text-muted);
            margin-bottom: 15px;
        }}
        
        .card .metric {{
            font-size: 2.5rem;
            font-weight: bold;
            color: var(--primary);
            margin-bottom: 10px;
        }}
        
        .card .detail {{
            font-size: 0.9rem;
            color: var(--text-muted);
        }}
        
        .encoding-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }}
        
        .encoding-item {{
            background: var(--bg-light);
            padding: 15px;
            border-radius: 8px;
            border-left: 4px solid var(--primary);
        }}
        
        .encoding-item h4 {{
            color: var(--primary);
            margin-bottom: 5px;
        }}
        
        .encoding-item p {{
            font-size: 0.9rem;
            color: var(--text-muted);
            margin: 5px 0;
        }}
        
        .methodology {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }}
        
        .method-item {{
            background: var(--bg-light);
            padding: 15px;
            border-radius: 8px;
            text-align: center;
        }}
        
        .method-item strong {{
            display: block;
            color: var(--primary);
            font-size: 1.5rem;
            margin-bottom: 5px;
        }}
        
        img {{
            max-width: 100%;
            height: auto;
            display: block;
            margin: 20px auto;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            font-size: 0.95rem;
        }}
        
        th, td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid var(--border);
        }}
        
        th {{
            background: var(--bg-light);
            font-weight: 600;
            color: var(--text-dark);
            cursor: pointer;
            user-select: none;
        }}
        
        th:hover {{
            background: #e9ecef;
        }}
        
        tr:hover {{
            background: var(--bg-light);
        }}
        
        .sig-yes {{
            color: var(--success);
            font-weight: bold;
        }}
        
        .sig-no {{
            color: var(--danger);
        }}
        
        .key-finding {{
            background: linear-gradient(135deg, #e3f2fd, #bbdefb);
            border-left: 4px solid var(--primary);
            padding: 20px;
            margin: 20px 0;
            border-radius: 0 8px 8px 0;
        }}
        
        .key-finding h4 {{
            color: var(--primary);
            margin-bottom: 10px;
        }}
        
        footer {{
            background: var(--bg-light);
            padding: 20px 40px;
            text-align: center;
            color: var(--text-muted);
            font-size: 0.9rem;
        }}
        
        .dataset-comparison {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin: 20px 0;
        }}
        
        .dataset-box {{
            background: var(--bg-light);
            padding: 20px;
            border-radius: 8px;
            border: 1px solid var(--border);
        }}
        
        .dataset-box h4 {{
            color: var(--primary);
            margin-bottom: 10px;
        }}
        
        .dataset-box ul {{
            list-style-position: inside;
            margin: 5px 0;
        }}
        
        .plot-container {{
            text-align: center;
            margin: 30px 0;
        }}
        
        .plot-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        }}
        
        @media (max-width: 768px) {{
            .dataset-comparison {{
                grid-template-columns: 1fr;
            }}
            
            header h1 {{
                font-size: 1.8rem;
            }}
            
            .section {{
                padding: 20px;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🧬 ENaC Variant Effect Prediction Study</h1>
            <p>Comparing Domain-Driven and Data-Driven Feature Engineering Approaches</p>
            <p style="margin-top: 10px; opacity: 0.8;">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
        </header>
        
        <!-- Introduction -->
        <section class="section">
            <h2>📚 Introduction</h2>
            
            <h3>Background: ENaC and Clinical Relevance</h3>
            <p>The <strong>Epithelial Sodium Channel (ENaC)</strong> is a heterotrimeric ion channel composed of three subunits 
            (α, β, γ) that plays a critical role in sodium reabsorption in the kidney, lung, and colon. ENaC regulates 
            blood volume and blood pressure, making it clinically significant for understanding hypertension and related 
            cardiovascular diseases.</p>
            
            <p>Mutations in ENaC subunits can lead to severe pathologies:</p>
            <ul style="margin-left: 40px; margin-top: 10px;">
                <li><strong>Gain-of-function mutations</strong> → Increased Na<sup>+</sup> reabsorption → <strong>Liddle Syndrome</strong> 
                (early-onset hypertension)</li>
                <li><strong>Loss-of-function mutations</strong> → Decreased Na<sup>+</sup> reabsorption → <strong>Pseudohypoaldosteronism Type 1</strong> 
                (salt wasting, hypotension)</li>
            </ul>
            
            <div class="intro-box">
                <h4>Clinical Question</h4>
                <p>Can machine learning predict the functional effect of ENaC mutations from sequence data alone, 
                without requiring expensive and time-consuming wet-lab experiments?</p>
            </div>
            
            <h3>Study Objective</h3>
            <p>This study systematically compares <strong>different approaches</strong> to variant effect 
            prediction (VEP):</p>
            
            <div class="encoding-grid">
                <div class="encoding-item" style="border-left-color: #d62728;">
                    <h4>1. Domain-Driven (Engineered Features)</h4>
                    <p><strong>37 features</strong> based on biochemical and biophysical knowledge:</p>
                    <ul style="margin-left: 20px; font-size: 0.85rem;">
                        <li>24 amino acid properties (size, charge, hydrophobicity)</li>
                        <li>2 BLOSUM scores (evolutionary conservation)</li>
                        <li>5 structural features (secondary structure propensity)</li>
                        <li>1 position feature (mutation location)</li>
                        <li>3 subunit indicators (α, β, γ)</li>
                        <li>2 species indicators (human, mouse)</li>
                    </ul>
                    <p style="margin-top: 10px; font-style: italic;">Approach: Expert knowledge → hand-crafted features</p>
                </div>
                
                <div class="encoding-item" style="border-left-color: #9467bd;">
                    <h4>1b. Domain-Driven (Noah's Original Features)</h4>
                    <p><strong>31 features</strong> from Noah Plingen's thesis with PDB structural data:</p>
                    <ul style="margin-left: 20px; font-size: 0.85rem;">
                        <li>16 amino acid properties (8 wildtype + 8 variant)</li>
                        <li>8 amino acid property changes (variant - wildtype)</li>
                        <li>1 BLOSUM62 evolutionary score</li>
                        <li>1 aligned position feature</li>
                        <li>5 PDB structural features (RSA, C-beta density, B-factor, DSSP, unmappable flag)</li>
                    </ul>
                    <p style="margin-top: 10px; font-style: italic;">Approach: Expert knowledge + 3D structure → includes top-3 most important features</p>
                </div>
                
                <div class="encoding-item" style="border-left-color: #17becf;">
                    <h4>1c. Features</h4>
                    <p><strong>50 deduplicated features</strong> (33 physicochemical, 8 structural, 9 sequential/evolutionary):</p>
                    <ul style="margin-left: 20px; font-size: 0.85rem;">
                        <li>19 engineered features (domain-driven, unique to this pipeline)</li>
                        <li>31 Noah's Original features (thesis approach with PDB data)</li>
                        <li>18 duplicate engineered features removed</li>
                    </ul>
                    <p style="margin-top: 10px; font-style: italic;">Approach: Ensemble of both domain-driven representations</p>
                </div>
                
                <div class="encoding-item" style="border-left-color: #1f77b4;">
                    <h4>2. Data-Driven (Sequence Encodings)</h4>
                    <p>Three approaches with minimal domain knowledge:</p>
                    <ul style="margin-left: 20px; font-size: 0.85rem;">
                        <li><strong>Ordinal (4 features):</strong> Integer-encoded position + amino acids</li>
                        <li><strong>One-Hot (45 features):</strong> Binary encoding of wildtype and variant residues</li>
                        <li><strong>Full Sequence (699 features):</strong> Integer-encoded complete mutant protein sequence</li>
                    </ul>
                    <p style="margin-top: 10px; font-style: italic;">Approach: Raw data → let the model learn patterns</p>
                </div>
            </div>
            
            <h3>Datasets</h3>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px;">
                <div class="dataset-box">
                    <h4>Noah's Dataset ({noah_n} samples)</h4>
                    <ul>
                        <li>Noah Plingen's thesis</li>
                        <li>Unknown duplicate handling</li>
                        <li>Class imbalance (under-represented loss-of-function)</li>
                    </ul>
                </div>
                
                <div class="dataset-box">
                    <h4>Cleaned Dataset ({cleaned_n} samples)</h4>
                    <ul>
                        <li>Re-processed from same raw literature data</li>
                        <li>Removes ALL duplicate mutations</li>
                        <li>No label conflicts (cleaner)</li>
                    </ul>
                </div>
            </div>
            
            <p><strong>Key Questions:</strong> (1) Does more data improve performance?
            (2) Which dataset provides the best training signal for each model type,
            and does it differentially benefit domain-driven vs data-driven approaches?</p>
            
            <h3>Prediction Task</h3>
            <p>Classify each mutation into one of three functional categories:</p>
            <ol style="margin-left: 40px; margin-top: 10px;">
                <li><strong>Loss-of-function:</strong> Reduced channel activity</li>
                <li><strong>No-net-effect:</strong> Wildtype-like activity</li>
                <li><strong>Gain-of-function:</strong> Increased channel activity</li>
            </ol>
            <p style="margin-top: 10px;"><strong>Evaluation Metric:</strong> Macro-averaged F1 score (balances precision 
            and recall across all three classes, treating them equally regardless of class imbalance).</p>
        </section>
        
        <!-- Dataset Analysis -->
        <section class="section">
            <h2>🔬 Dataset Analysis</h2>
            
            <h3>Overview</h3>
            <p>This study compares two datasets derived from the same raw data (502 ENaC mutations from literature) 
            but with different preprocessing and duplicate-handling strategies:</p>
            
            <div class="plot-container" style="margin: 30px 0;">
                <img src="{two_dataset_comparison}" alt="Two Dataset Comparison" style="width: 100%; max-width: 1400px;">
            </div>
            
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin: 30px 0;">
                <div class="dataset-box">
                    <h4>Noah's Dataset ({noah_n} samples)</h4>
                    <ul>
                        <li><strong>Source:</strong> Noah Plingen's thesis</li>
                        <li><strong>Filtering:</strong> Documented 5-step pipeline</li>
                        <li><strong>Duplicates:</strong> Unknown handling strategy</li>
                    </ul>
                </div>
                
                <div class="dataset-box">
                    <h4>Cleaned Dataset ({cleaned_n} samples)</h4>
                    <ul>
                        <li><strong>Source:</strong> Re-processed from same raw literature data</li>
                        <li><strong>Filtering:</strong> Same 5-step pipeline</li>
                        <li><strong>Duplicates:</strong> <strong>Removes ALL duplicate mutations</strong></li>
                        <li><strong>Conflicts:</strong> <strong>Removed conflicting annotations</strong></li>
                    </ul>
                </div>
            </div>
            
            
            <div class="key-finding" style="background: #fff3cd; border-left-color: #ffc107;">
                <h4>⚠️ Dataset Difference</h4>
                <p><strong>The Cleaned dataset contains {data_diff} additional unique mutations</strong> compared to
                Noah's dataset after both apply duplicate removal. The difference is primarily explained by:</p>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li><strong>Compound mutation filtering:</strong> Noah removed compound mutations 
                    using <code>variant_id</code> metadata not available in the Cleaned dataset's raw data</li>
                    <li><strong>Measurement technique filter:</strong> Noah excluded non-electrophysiology methods</li>
                    <li><strong>Position range handling:</strong> Different strategies for expanding/filtering position ranges</li>
                </ul>
            </div>
            
            <h3>Distribution Comparison</h3>
            <p>The plots below compare class balance, species, and subunit distributions between datasets:</p>
            
            <div class="plot-container" style="margin: 30px 0;">
                <img src="{dataset_comparison}" alt="Dataset Distribution Comparison" style="width: 100%; max-width: 1400px;">
            </div>
            
            <h4>Key Observations:</h4>
            <ul style="margin-left: 40px; margin-top: 10px; line-height: 1.8;">
                <li><strong>Class Balance:</strong> The Cleaned dataset has a more balanced class distribution,
                particularly for loss-of-function mutations which are under-represented in Noah's dataset.</li>
                
                <li><strong>Subunit Representation:</strong> The Cleaned dataset provides improved coverage across
                all three ENaC subunits (α, β, γ).</li>
                
                <li><strong>Species Distribution:</strong> Both datasets are mouse-dominant (~75-80%), reflecting the 
                literature's focus on mouse models.</li>
            </ul>
            
            <h3>Impact on Model Performance</h3>
            <p>The additional mutations in the Cleaned dataset provide several benefits:</p>
            
            <div class="intro-box" style="background: #e8f5e9; border-left-color: #4caf50;">
                <h4>✅ Data Quality Advantages</h4>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li><strong>Better class coverage:</strong> Additional loss-of-function samples enable the model 
                    to learn this rare but clinically critical class</li>
                    <li><strong>Improved generalization:</strong> More diverse mutations across positions and subunits 
                    reduce overfitting to the training set</li>
                    <li><strong>Statistical power:</strong> Larger sample size improves cross-validation 
                    reliability and reduces performance variance</li>
                </ul>
            </div>
            
            
            <h3>Detailed Dataset Entry Comparison</h3>
            <p>To understand the differences between Noah's and Cleaned datasets, we performed an entry-level comparison 
            to identify which specific mutations are unique to each dataset.</p>
            
            <div class="intro-box" style="background: #fff3cd; border-left-color: #ffc107;">
                <h4>📁 Dataset Sources</h4>
                <p><strong>Noah's Dataset:</strong> <code>{dataset_comp_data['noah_file']}</code></p>
                <p><strong>Cleaned Dataset:</strong> <code>{dataset_comp_data['cleaned_file']}</code> (from mutant_data-250408.xlsx, after cleaning and duplicate removal)</p>
                <p style="margin-top: 10px;"><em>Note: The Cleaned dataset is derived from the raw data file 
                after applying documented quality filters (substitutions only, valid positions, valid amino acids) and removing all duplicate mutations.</em></p>
            </div>
            
            <div class="key-finding">
                <h4>🔍 Dataset Statistics</h4>
                <p><strong>Noah's Dataset:</strong> {dataset_comp_data['noah_unique']} unique mutations 
                ({dataset_comp_data['noah_duplicates_count']} duplicates removed for comparison)</p>
                
                <p><strong>Cleaned Dataset:</strong> {dataset_comp_data['cleaned_unique']} unique mutations 
                ({dataset_comp_data['cleaned_duplicates_count']} duplicates removed for comparison)</p>
                
                <p style="margin-top: 10px;"><em>Note: For both datasets, duplicates counted here are rows with identical 
                species, subunit, position, wildtype AA, and variant AA (regardless of effect).</em></p>
            </div>
            
            <div class="plot-container" style="margin: 30px 0;">
                <img src="{dataset_venn}" alt="Dataset Overlap Venn Diagram" style="width: 100%; max-width: 800px;">
            </div>
            
            <div class="key-finding">
                <h4>📊 Similarity Metrics (Noah vs Cleaned)</h4>
                <p><strong>Common mutations:</strong> {dataset_comp_data['common_count']} mutations appear in both Noah's and Cleaned datasets 
                ({100 * dataset_comp_data['common_count'] / dataset_comp_data['cleaned_unique']:.1f}% of Cleaned unique mutations, 
                {100 * dataset_comp_data['common_count'] / dataset_comp_data['noah_unique']:.1f}% of Noah's unique mutations)</p>
                
                <p><strong>Jaccard Similarity:</strong> {dataset_comp_data['jaccard_similarity']:.2%} — measures overlap 
                relative to total unique mutations in both datasets</p>
                
                <p><strong>Overlap Coefficient:</strong> {dataset_comp_data['overlap_coefficient']:.2%} — measures how much 
                of the smaller dataset (Noah's) is contained in the larger (Cleaned)</p>
            </div>
            
            <h4>Unique Mutations by Category</h4>
            <p>The {dataset_comp_data['only_cleaned_count']} mutations present only in the Cleaned dataset are distributed differently from those unique to Noah's dataset:</p>
            
            <div class="plot-container" style="margin: 30px 0;">
                <img src="{unique_mutations_plot}" alt="Unique Mutations Comparison" style="width: 100%; max-width: 1200px;">
            </div>
            
            <h4>Mutations Only in Cleaned Dataset ({dataset_comp_data['only_cleaned_count']} unique mutations)</h4>
            <p>These {dataset_comp_data['only_cleaned_count']} mutations were excluded from Noah's dataset but retained in the Cleaned dataset. 
            They provide important additional training examples, particularly for under-represented classes:</p>
            
            <div style="max-height: 400px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; margin: 20px 0;">
                <table style="font-size: 0.85rem; margin: 0;">
                    <thead style="position: sticky; top: 0; background: var(--bg-light); z-index: 1;">
                        <tr>
                            <th>Species</th>
                            <th>Subunit</th>
                            <th>Position</th>
                            <th>WT</th>
                            <th>Variant</th>
                            <th>Effect</th>
                        </tr>
                    </thead>
                    <tbody>
                        {only_cleaned_table}
                    </tbody>
                </table>
            </div>
            
            <h4>Mutations Only in Noah's Dataset ({dataset_comp_data['only_noah_count']} entries)</h4>
            {noah_unique_section}
            
            <div class="intro-box" style="background: #e3f2fd; border-left-color: #2196f3;">
                <h4>💡 For Meeting Discussion</h4>
                <p><strong>Questions to consider:</strong></p>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li>Why were these {dataset_comp_data['only_cleaned_count']} specific mutations (listed above) excluded from Noah's dataset?</li>
                    <li>Do the excluded mutations have lower experimental confidence or conflicting reports in literature?</li>
                    <li>Should we prioritize quantity (Cleaned: {dataset_comp_data['cleaned_unique']} unique) or quality (Noah's curated: {dataset_comp_data['noah_unique']} unique)?</li>
                    <li>How do specific mutation characteristics (e.g., C-terminal PY motif mutations in Liddle Syndrome) 
                    differ between the unique subsets?</li>
                    <li>Would a hybrid approach combining both datasets' strengths yield better results?</li>
                </ul>
            </div>
        </section>
        
        <!-- Executive Summary -->
        <section class="section">
            <h2>📊 Executive Summary</h2>
            {summary_cards}
            
            {"" if best_model_text == "N/A" else f'''
            <div class="key-finding">
                <h4>🔬 Key Finding</h4>
                <p>The best overall performance was achieved by <strong>{best_model_text}</strong> 
                with <strong>{best_encoding_text}</strong> encoding on the 
                <strong>{DATASET_LABELS.get(best_dataset_text, best_dataset_text)}</strong> dataset, achieving an F1 score of 
                <strong>{best_f1_text}</strong>{"" if has_standard_data else " (mixed species transfer)"}.</p>
            </div>
            '''}
        </section>
        
        <!-- Methodology -->
        <section class="section">
            <h2>🔧 Methodology</h2>
            <p>This study employs <strong>rigorous nested cross-validation</strong> with hyperparameter optimization 
            to ensure unbiased performance estimates and prevent overfitting.</p>
            
            <div class="methodology">
                <div class="method-item">
                    <strong>5</strong>
                    Random Seeds
                </div>
                <div class="method-item">
                    <strong>5 × 5</strong>
                    Nested CV Folds
                </div>
                <div class="method-item">
                    <strong>50</strong>
                    Optuna Trials
                </div>
                <div class="method-item">
                    <strong>{n_models}</strong>
                    Models
                </div>
                <div class="method-item">
                    <strong>{n_encodings}</strong>
                    Encodings
                </div>
                <div class="method-item">
                    <strong>{n_datasets}</strong>
                    Datasets
                </div>
            </div>
            
            <h3>Models Evaluated</h3>
            <ul style="margin-left: 40px;">
                {models_list_html}
            </ul>
            
            <h3>Cross-Validation Strategy</h3>
            <p><strong>Outer loop (5 folds):</strong> Evaluates model performance on held-out test sets across 5 random seeds</p>
            <p><strong>Inner loop (5 folds):</strong> Optimizes hyperparameters using Optuna (50 trials per fold)</p>
            <p>This ensures that hyperparameter tuning does not leak information into the test set, providing 
            honest performance estimates.</p>
        </section>
        
        <!-- Results by Dataset -->
        {standard_results_section}
        
        <!-- Model Comparison -->
        {standard_model_section}
        
        <!-- Encoding Comparison -->
        {standard_encoding_section}
        
        <!-- Statistical Analysis -->
        {standard_stats_section}
        
        <!-- Feature Importance Analysis -->
        {feature_importance_section}
        
        {"" if not has_species_transfer else f'''
        <!-- Species Transfer Analysis -->
        <section class="section">
            <h2>🧬 Species Transfer Analysis</h2>
            
            <div class="key-finding" style="background: linear-gradient(135deg, #e8f4f8 0%, #f0f9ff 100%);">
                <h4>Research Question</h4>
                <p><strong>Does adding mouse data improve predictive power for human mutations?</strong></p>
                <p style="margin-top: 10px;">The dataset contains ~77% mouse and ~23% human samples. We test whether 
                mouse data can augment human training data to improve predictions on human test samples.</p>
            </div>
            
            <h3>Experimental Design</h3>
            <p>Three training conditions compared on <strong>identical human test folds</strong>:</p>
            <ul style="margin-left: 20px; font-size: 0.95rem; margin-bottom: 20px;">
                <li><span style="color: #2ecc71; font-weight: bold;">● Human-only:</span> Baseline - train on human data only (~{st_n_human} samples)</li>
                <li><span style="color: #e74c3c; font-weight: bold;">● Mouse-only:</span> Cross-species transfer - train on mouse data only (~{st_n_mouse} samples)</li>
                <li><span style="color: #3498db; font-weight: bold;">● Mixed:</span> Augmentation - train on human + all mouse data</li>
            </ul>
            
            <h3>Overall Comparison by Dataset</h3>
            <img src="{species_transfer_comparison_overall}" alt="Species Transfer Overall Comparison">
            
            <h3>Per-Experiment Comparison by Dataset</h3>
            <img src="{species_transfer_comparison_per_exp}" alt="Species Transfer Per-Experiment Comparison">
            
            <h3>Impact of Adding Mouse Data</h3>
            <img src="{species_transfer_improvement_plot}" alt="Species Transfer Improvement">
            
            <div class="key-finding">
                <h4>🔬 Species Transfer Findings</h4>
                <p><strong>Average improvement from adding mouse data:</strong> 
                {st_avg_mixed_vs_human} F1 points</p>
                <p><strong>Cross-species transfer gap:</strong> 
                {st_avg_cross_species_gap} F1 points (Human-only vs Mouse-only)</p>
                <p style="margin-top: 10px;"><strong>Interpretation:</strong> 
                {"Positive improvement suggests mouse data provides complementary signal that helps predict human mutations." 
                 if st_improvement_positive 
                 else "The results suggest mouse data may not directly improve human prediction, possibly due to species-specific effects."}</p>
            </div>
            
            <h3>Statistical Tests</h3>
            <table id="speciesTransferTable">
                <thead>
                    <tr>
                        <th onclick="sortTable('speciesTransferTable', 0)">Model ↕</th>
                        <th onclick="sortTable('speciesTransferTable', 1)">Encoding ↕</th>
                        <th onclick="sortTable('speciesTransferTable', 2)">Dataset ↕</th>
                        <th onclick="sortTable('speciesTransferTable', 3)">Human-only F1 ↕</th>
                        <th onclick="sortTable('speciesTransferTable', 4)">Mouse-only F1 ↕</th>
                        <th onclick="sortTable('speciesTransferTable', 5)">Mixed F1 ↕</th>
                        <th onclick="sortTable('speciesTransferTable', 6)">Δ (Mixed - Human) ↕</th>
                        <th onclick="sortTable('speciesTransferTable', 7)">p-value ↕</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join([f"""
                    <tr>
                        <td>{t["model"]}</td>
                        <td>{t["encoding"]}</td>
                        <td>{t["dataset"]}</td>
                        <td>{t["human_only_mean"]:.4f}</td>
                        <td>{t["mouse_only_mean"]:.4f}</td>
                        <td>{t["mixed_mean"]:.4f}</td>
                        <td style="color: {"#2ecc71" if t["mixed_vs_human_diff"] > 0 else "#e74c3c"}; font-weight: bold;">
                            {t["mixed_vs_human_diff"]:+.4f}
                        </td>
                        <td>{"<strong>" if t["mixed_vs_human_p"] < 0.05 else ""}{t["mixed_vs_human_p"]:.4f}{"*</strong>" if t["mixed_vs_human_p"] < 0.05 else ""}</td>
                    </tr>
                    """ for t in (species_transfer_stats.get("tests", []) if species_transfer_stats else [])])}
                </tbody>
            </table>
            <p style="font-size: 0.85rem; color: #666; margin-top: 10px;">
            * indicates statistical significance at p < 0.05 (Wilcoxon signed-rank test, paired across {st_n_seeds} seeds)
            </p>
        </section>
        '''}
        
        {"" if not has_standard_data else f'''
        <!-- Full Results -->
        <section class="section">
            <h2>📋 Complete Results</h2>
            <p>Click column headers to sort. All results from nested cross-validation with 5 seeds.</p>
            {results_table}
        </section>
        '''}
        
        <!-- Conclusions -->
        <section class="section">
            <h2>🎯 Conclusions</h2>
            
            {"" if not has_standard_data else f"""
            <div class="key-finding">
                <h4>1. Best Configuration</h4>
                <p><strong>{best_model_text}</strong> with <strong>{best_encoding_text}</strong> 
                achieved the highest F1 score of <strong>{best_f1_text}</strong> on the
                <strong>{DATASET_LABELS.get(best_dataset_text, best_dataset_text)}</strong> dataset.</p>
                
                <p style="margin-top: 10px;">This demonstrates the critical value of <strong>3D structural information</strong> 
                (RSA, C-beta density, B-factor from PDB structures) for variant effect prediction. These structural features 
                were the top-3 most important features in Noah's thesis and remain essential for capturing the relationship 
                between mutation location/context and functional impact.</p>
            </div>
            
            <div class="key-finding">
                <h4>2. Feature Engineering Comparison</h4>
                <p>Per-approach average F1 scores across all models:</p>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    {approach_stats_html}
                </ul>
                
                <p style="margin-top: 10px;"><strong>Statistical Evidence:</strong></p>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    {stats_evidence_html}
                </ul>
                
                <p style="margin-top: 10px;"><strong>Interpretation:</strong> Domain expertise and structural biology knowledge 
                provide substantial performance gains that cannot be replicated by letting models learn patterns from raw sequence 
                alone.</p>
            </div>
            
            <div class="key-finding">
                <h4>3. Dataset Size Effect</h4>
                <p>Average improvement from Cleaned vs Noah's dataset: 
                <strong>{avg_improvement:+.3f}</strong> F1 points (~{pct_improvement:.1f}% relative).</p>
                
                <p style="margin-top: 10px;"><strong>Implications:</strong></p>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li><strong>Quality over quantity:</strong> Simply adding more mutations from literature may not improve predictions</li>
                    <li><strong>Feature engineering matters more:</strong> Better features provide larger gains than more data</li>
                    <li><strong>Need different data:</strong> Future improvements require higher quality annotations, 
                    more diverse mutation contexts, or complementary data modalities</li>
                </ul>
            </div>
            
            <div class="key-finding">
                <h4>4. Model Ranking</h4>
                <p>Top performing models (mean F1 across all encodings and datasets):</p>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    {top_models_html}
                </ul>
                <p style="margin-top: 10px;">The genotype-phenotype relationship is <strong>highly non-linear</strong>, 
                favouring tree-based and non-linear models over linear classifiers.</p>
            </div>
            """}
            
            {"" if not has_species_transfer else f"""
            <div class="key-finding">
                <h4>{"5" if has_standard_data else "1"}. Species Transfer</h4>
                <p>Average improvement from adding mouse data to human training: 
                <strong>{st_avg_mixed_vs_human}</strong> F1 points.</p>
                <p>Cross-species transfer gap (Human-only vs Mouse-only): 
                <strong>{st_avg_cross_species_gap}</strong> F1 points.</p>
                <p style="margin-top: 10px;">
                {"Positive improvement suggests mouse data provides complementary signal." 
                 if st_improvement_positive 
                 else "Results suggest mouse data may not directly improve human prediction, possibly due to species-specific effects."}</p>
            </div>
            """}
            
            <h3>Practical Recommendations</h3>
            <div class="intro-box" style="background: #e8f5e9; border-left-color: #4caf50;">
                <h4>✅ For ENaC Mutation Prediction</h4>
                <ol style="margin-left: 20px; margin-top: 10px; line-height: 1.8;">
                    {"" if best_model_text == "N/A" else f'<li><strong>Best combination:</strong> {best_model_text} with {best_encoding_text} (F1 = {best_f1_text})</li>'}
                    <li><strong>Prioritize structural features over more training data</strong> — Adding PDB-derived features 
                    (RSA, density, B-factor) provides larger performance gains than collecting additional mutations</li>
                    <li><strong>For new predictions:</strong> Map mutations to AlphaFold structures to extract equivalent 
                    structural features if experimental PDB structures are unavailable</li>
                    <li><strong>Report uncertainty:</strong> Always validate predictions experimentally before 
                    clinical application</li>
                </ol>
            </div>
            
            <h3>Limitations & Caveats</h3>
            <div class="intro-box" style="background: #fff3cd; border-left-color: #ffc107;">
                <h4>⚠️ Important Considerations</h4>
                <ul style="margin-left: 20px; margin-top: 10px; line-height: 1.8;">
                    <li><strong>Modest absolute performance:</strong> Models are useful for prioritization but not diagnostic</li>
                    <li><strong>Class imbalance:</strong> Loss-of-function mutations are underrepresented, 
                    likely reducing model performance on this clinically critical class</li>
                    <li><strong>Label noise:</strong> Some mutations have conflicting experimental reports, 
                    representing fundamental uncertainty in the training labels</li>
                    <li><strong>Limited structural coverage:</strong> Only mutations with available PDB structures benefit from 
                    Noah's features — AlphaFold predictions may extend coverage but with reduced accuracy</li>
                    <li><strong>Small dataset:</strong> ENaC has 3 subunits × 2 species × 600+ residues each 
                    = 3,600+ possible mutation sites, so coverage remains sparse</li>
                </ul>
            </div>
            
            <h3>Future Directions</h3>
            <p><strong>To improve prediction performance, future work should focus on:</strong></p>
            
            <div class="key-finding">
                <h4>1. Better Features, Not More Data</h4>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li><strong>AlphaFold-derived structural features:</strong> Extend PDB features to all mutations using 
                    predicted structures (RSA, pLDDT confidence, predicted contacts)</li>
                    <li><strong>Evolutionary conservation:</strong> Multiple sequence alignments across ENaC orthologs to identify 
                    functionally constrained positions</li>
                    <li><strong>Protein language models:</strong> Transfer learning from ESM-2 or ProtBERT</li>
                </ul>
            </div>
            
            <div class="key-finding">
                <h4>2. Address Label Quality & Diversity</h4>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li><strong>Quantitative labels:</strong> Replace 3-class categories with continuous functional measurements</li>
                    <li><strong>Deep mutational scanning (DMS):</strong> High-throughput assays for comprehensive coverage</li>
                    <li><strong>Meta-learning across ion channels:</strong> Train on related channels (ASIC, P2X) to learn 
                    transferable principles</li>
                </ul>
            </div>
            
            <div class="key-finding">
                <h4>3. Clinical Translation</h4>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li><strong>Validation cohort:</strong> Test predictions on newly published mutations not in training data</li>
                    <li><strong>Uncertainty quantification:</strong> Bayesian models or conformal prediction for 
                    calibrated confidence intervals</li>
                    <li><strong>Explainability:</strong> SHAP values to show clinicians <em>why</em> 
                    a mutation is predicted to be pathogenic</li>
                </ul>
            </div>
            
            <h3>Take-Home Message</h3>
            <div class="key-finding">
                <p style="font-size: 1.1rem;"><strong>Machine learning can predict ENaC mutation effects with moderate accuracy 
                {"" if best_f1_text == "N/A" else f"(best F1 = {best_f1_text})"}, but success critically depends on incorporating 3D structural features, not just 
                raw sequence.</strong> Domain expertise and structural biology remain essential for variant effect 
                prediction. Future improvements require better features (e.g., AlphaFold, protein language models) and 
                higher-quality functional annotations.</p>
            </div>
        </section>
        
        <footer>
            <p>ENaC Variant Effect Prediction Study | Generated with Python + Matplotlib | {datetime.now().year}</p>
            <p>Lab Meeting Report | Noah Plingen Thesis Follow-Up</p>
        </footer>
    </div>
    
    <script>
        // Table sorting - generic function that accepts table ID
        function sortTable(tableId, n) {{
            var table = document.getElementById(tableId);
            if (!table) return;
            
            var tbody = table.getElementsByTagName("tbody")[0];
            if (!tbody) return;
            
            var rows, switching, i, x, y, shouldSwitch, dir, switchcount = 0;
            switching = true;
            dir = "asc";
            
            while (switching) {{
                switching = false;
                rows = tbody.rows;
                
                for (i = 0; i < (rows.length - 1); i++) {{
                    shouldSwitch = false;
                    x = rows[i].getElementsByTagName("TD")[n];
                    y = rows[i + 1].getElementsByTagName("TD")[n];
                    
                    if (!x || !y) continue;
                    
                    var xVal = x.innerText.replace('± ', '').trim();
                    var yVal = y.innerText.replace('± ', '').trim();
                    
                    // Remove parenthetical content for Cohen's d
                    xVal = xVal.replace(/\s*\([^)]*\)/, '');
                    yVal = yVal.replace(/\s*\([^)]*\)/, '');
                    
                    // Check if numeric
                    if (!isNaN(parseFloat(xVal)) && !isNaN(parseFloat(yVal))) {{
                        xVal = parseFloat(xVal);
                        yVal = parseFloat(yVal);
                    }}
                    
                    if (dir == "asc") {{
                        if (xVal > yVal) {{
                            shouldSwitch = true;
                            break;
                        }}
                    }} else if (dir == "desc") {{
                        if (xVal < yVal) {{
                            shouldSwitch = true;
                            break;
                        }}
                    }}
                }}
                
                if (shouldSwitch) {{
                    rows[i].parentNode.insertBefore(rows[i + 1], rows[i]);
                    switching = true;
                    switchcount++;
                }} else {{
                    if (switchcount == 0 && dir == "asc") {{
                        dir = "desc";
                        switching = true;
                    }}
                }}
            }}
        }}
    </script>
</body>
</html>
    """
    
    # Write to file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✅ Report generated: {output_path}")


# =============================================================================
# MAIN
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Generate ENaC VEP comparison HTML report')
    parser.add_argument(
        '--summary-csv',
        type=str,
        default='results/species_transfer/species_transfer_summary.csv',
        help='Path to summary CSV',
    )
    parser.add_argument(
        '--results-dir',
        type=str,
        default='results/species_transfer',
        help='Directory containing JSON results',
    )
    parser.add_argument(
        '--output',
        type=str,
        default='results/species_transfer/species_transfer_report.html',
        help='Output HTML path',
    )
    parser.add_argument(
        '--report-type',
        type=str,
        choices=['standard', 'species-transfer', 'auto'],
        default='auto',
        help='Type of report to generate (auto-detects from results-dir if not specified)',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    summary_csv = Path(args.summary_csv)
    results_dir = Path(args.results_dir)
    output_path = Path(args.output)
    report_type = args.report_type
    
    # Auto-detect report type if not specified
    if report_type == 'auto':
        # Check if results_dir contains species_transfer subdirectory or is itself species_transfer
        is_species_transfer_dir = (
            results_dir.name == 'species_transfer' or
            (results_dir / 'species_transfer').exists()
        )
        # Check if summary CSV exists and has standard format
        has_standard_csv = summary_csv.exists()
        if has_standard_csv:
            try:
                test_df = pd.read_csv(summary_csv, nrows=1)
                has_dataset_col = 'dataset' in test_df.columns
            except:
                has_dataset_col = False
        else:
            has_dataset_col = False
        
        if is_species_transfer_dir and not has_dataset_col:
            report_type = 'species-transfer'
            print("🔬 Auto-detected: Species transfer report")
        else:
            report_type = 'standard'
            print("📊 Auto-detected: Standard comparison report")
    
    if report_type == 'species-transfer':
        # Species transfer-only report
        print("📊 Loading species transfer data...")
        species_transfer_df, _ = load_species_transfer_data(results_dir)
        
        if len(species_transfer_df) == 0:
            raise ValueError("No species transfer data found in results directory")
        
        print(f"   Found {len(species_transfer_df)} species transfer experiments")
        
        print("📈 Running statistical analysis...")
        species_transfer_stats = run_species_transfer_statistical_tests(species_transfer_df)
        
        print("🎨 Generating species transfer report...")
        # Create empty dataframes for standard comparison (not used but needed by template)
        from io import StringIO
        empty_csv = "model,encoding,dataset,mean_f1,std_f1,mean_accuracy,std_accuracy,mean_precision,std_precision,mean_recall,std_recall\n"
        summary_df = pd.read_csv(StringIO(empty_csv))
        seed_df = pd.DataFrame()
        stats_results = {}
        
        # Load feature importance data if available
        print("🔍 Loading feature importance data...")
        importance_records = load_feature_importance_data(results_dir)
        if importance_records:
            print(f"   Found {len(importance_records)} importance results")
        else:
            print("   No feature importance data found")
        
        generate_html_report(
            summary_df, 
            seed_df, 
            stats_results, 
            output_path,
            species_transfer_df=species_transfer_df,
            species_transfer_stats=species_transfer_stats,
            importance_records=importance_records or None,
        )
    else:
        # Standard comparison report (with optional species transfer section)
        print("📊 Loading data...")
        summary_df = load_summary_data(summary_csv)
        seed_df = load_per_seed_data(results_dir)
        
        print("📈 Running statistical analysis...")
        stats_results = run_statistical_tests(seed_df, summary_df)
        
        # Load species transfer data if available
        print("🧬 Loading species transfer data...")
        species_transfer_df, _ = load_species_transfer_data(results_dir)
        species_transfer_stats = None
        
        if len(species_transfer_df) > 0:
            print(f"   Found {len(species_transfer_df)} species transfer experiments")
            species_transfer_stats = run_species_transfer_statistical_tests(species_transfer_df)
        else:
            print("   No species transfer experiments found (run with --species-transfer to generate)")
        
        # Load feature importance data if available
        print("🔍 Loading feature importance data...")
        importance_records = load_feature_importance_data(results_dir)
        if importance_records:
            print(f"   Found {len(importance_records)} importance results")
        else:
            print("   No feature importance data found")
        
        print("🎨 Generating report...")
        generate_html_report(
            summary_df, 
            seed_df, 
            stats_results, 
            output_path,
            species_transfer_df=species_transfer_df if len(species_transfer_df) > 0 else None,
            species_transfer_stats=species_transfer_stats,
            importance_records=importance_records or None,
        )
    
    print(f"\n🎉 Done! Open the report in your browser:")
    print(f"   {output_path.absolute()}")


if __name__ == '__main__':
    main()
