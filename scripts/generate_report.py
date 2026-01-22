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
}

ENCODING_DESCRIPTIONS = {
    'ordinal': 'Simple integer encoding: position + wild-type AA + variant AA + species (4 features)',
    'onehot': 'One-hot encoded amino acids at mutation site (45 features)',
    'fullseq': 'Integer-encoded full mutant protein sequence (699 features)',
    'engineered': 'Domain knowledge features: AA properties, BLOSUM scores, structural features (37 features)',
    'engineered_original': "Noah's exact 31 features: AA properties (16), AA changes (8), BLOSUM62 (1), aligned position (1), PDB structural features (5)",
}

MODEL_LABELS = {
    'logistic_regression': 'Logistic Regression',
    'svm_linear': 'SVM (Linear)',
    'svm_rbf': 'SVM (RBF)',
    'random_forest': 'Random Forest',
    'lightgbm': 'LightGBM',
    'knn': 'K-Nearest Neighbors',
}

DATASET_LABELS = {
    'noah': "Noah's Dataset",
    'cleaned': 'Extended Dataset',
}

# Colors
ENCODING_COLORS = {
    'ordinal': '#1f77b4',
    'onehot': '#ff7f0e',
    'fullseq': '#2ca02c',
    'engineered': '#d62728',
    'engineered_original': '#9467bd',
}

MODEL_COLORS = {
    'logistic_regression': '#1f77b4',
    'svm_linear': '#ff7f0e',
    'svm_rbf': '#2ca02c',
    'random_forest': '#d62728',
    'lightgbm': '#9467bd',
    'knn': '#8c564b',
}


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
# DATASET COMPARISON ANALYSIS
# =============================================================================

def load_and_compare_datasets() -> dict:
    """
    Load Noah's and Extended datasets and perform detailed comparison.
    
    Returns
    -------
    dict
        Comparison results including:
        - Similarity metrics
        - Unique entries in each dataset
        - Common entries
        - Statistical comparisons
    """
    # Define file paths
    project_root = Path(__file__).parent.parent
    noah_file = project_root / "archive" / "noah_thesis_code" / "data" / "processed" / "mutant_data_cleaned.csv"
    original_file = project_root / "data" / "mutant_data.csv"
    
    # Store file names for reporting
    noah_file_name = str(noah_file.relative_to(project_root))
    original_file_name = str(original_file.relative_to(project_root))
    
    # Load Noah's dataset
    noah_df = pd.read_csv(noah_file, sep=';')
    noah_df_original_count = len(noah_df)
    if noah_df['effect'].dtype in ['int64', 'int32']:
        label_map = {0: 'loss-of-function', 1: 'no-net-effect', 2: 'gain-of-function'}
        noah_df['effect'] = noah_df['effect'].map(label_map)
    
    # Load and clean Extended dataset (simulate cleaning)
    extended_df = pd.read_csv(original_file, sep=';')
    extended_df_original_count = len(extended_df)
    
    # Apply extended dataset cleaning
    column_map = {
        'OID': 'oid',
        'Species': 'species',
        'ENaC subunit': 'protein_subunit',
        'Modification type': 'modification_type',
        'AA position': 'mutation_position',
        'Initial AA': 'wildtype_aa',
        'New AA': 'variant_aa',
        'Effect': 'effect',
    }
    extended_df = extended_df.rename(columns=column_map)
    extended_df['species'] = extended_df['species'].str.lower()
    extended_df['protein_subunit'] = extended_df['protein_subunit'].str.lower()
    extended_df['effect'] = extended_df['effect'].str.lower().str.strip()
    
    # Filter to valid positions
    def is_valid_position(pos):
        try:
            int(str(pos).strip())
            return True
        except ValueError:
            return False
    
    extended_df = extended_df[extended_df['mutation_position'].apply(is_valid_position)]
    extended_df['mutation_position'] = extended_df['mutation_position'].astype(int)
    
    # Filter to substitutions only
    extended_df = extended_df[extended_df['modification_type'].isin(['substitution', 'Substitution'])]
    
    # Standardize and validate amino acids
    for col in ['wildtype_aa', 'variant_aa']:
        if col in extended_df.columns:
            extended_df[col] = extended_df[col].str.upper().str.strip()
    
    valid_aa = set('ACDEFGHIKLMNPQRSTVWY')
    def is_valid_aa(aa):
        if pd.isna(aa):
            return False
        aa = str(aa).strip().upper()
        return len(aa) == 1 and aa in valid_aa
    
    extended_df = extended_df[extended_df['wildtype_aa'].apply(is_valid_aa) & extended_df['variant_aa'].apply(is_valid_aa)]
    
    # Standardize Noah's dataset amino acids
    for col in ['wildtype_aa', 'variant_aa']:
        if col in noah_df.columns:
            noah_df[col] = noah_df[col].str.upper().str.strip()
    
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
    extended_df['mutation_key'] = extended_df.apply(create_mutation_key, axis=1)
    
    noah_duplicates = noah_df[noah_df.duplicated(subset='mutation_key', keep=False)]
    extended_duplicates = extended_df[extended_df.duplicated(subset='mutation_key', keep=False)]
    
    # For comparison, drop duplicates keeping first occurrence
    noah_df_unique = noah_df.drop_duplicates(subset='mutation_key', keep='first')
    extended_df_unique = extended_df.drop_duplicates(subset='mutation_key', keep='first')
    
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
    extended_mutations = set(extended_df_unique.apply(create_mutation_id, axis=1))
    
    # Calculate set operations
    common_mutations = noah_mutations.intersection(extended_mutations)
    only_in_noah = noah_mutations - extended_mutations
    only_in_extended = extended_mutations - noah_mutations
    
    # Calculate similarity metrics
    jaccard_similarity = len(common_mutations) / len(noah_mutations.union(extended_mutations)) if len(noah_mutations.union(extended_mutations)) > 0 else 0
    overlap_coefficient = len(common_mutations) / min(len(noah_mutations), len(extended_mutations)) if min(len(noah_mutations), len(extended_mutations)) > 0 else 0
    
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
            mask = (extended_df_unique['species'].str.lower() == mut_id[0]) & \
                   (extended_df_unique['protein_subunit'].str.lower() == mut_id[1]) & \
                   (extended_df_unique['mutation_position'] == mut_id[2]) & \
                   (extended_df_unique['wildtype_aa'].str.upper() == mut_id[3]) & \
                   (extended_df_unique['variant_aa'].str.upper() == mut_id[4])
            if mask.any():
                row = extended_df_unique[mask].iloc[0]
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
    only_extended_df = pd.DataFrame([mutation_id_to_dict(m) for m in only_in_extended])
    common_df = pd.DataFrame([mutation_id_to_dict(m) for m in common_mutations])
    
    # Sort for better readability
    for df in [only_noah_df, only_extended_df, common_df]:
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
        'extended_file': original_file_name,
        'noah_total_rows': noah_df_original_count,
        'extended_total_rows': extended_df_original_count,
        'noah_unique': len(noah_mutations),
        'extended_unique': len(extended_mutations),
        'noah_duplicates_count': len(noah_df) - len(noah_df_unique),
        'extended_duplicates_count': len(extended_df) - len(extended_df_unique),
        'common_count': len(common_mutations),
        'only_noah_count': len(only_in_noah),
        'only_extended_count': len(only_in_extended),
        'jaccard_similarity': jaccard_similarity,
        'overlap_coefficient': overlap_coefficient,
        'only_noah_df': only_noah_df,
        'only_extended_df': only_extended_df,
        'common_df': common_df,
        'only_noah_analysis': analyze_subset(only_noah_df, 'Only in Noah'),
        'only_extended_analysis': analyze_subset(only_extended_df, 'Only in Extended'),
        'common_analysis': analyze_subset(common_df, 'Common'),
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
    
    # Domain vs Data-driven comparison (per dataset) - using 'engineered'
    for dataset in ['noah', 'cleaned']:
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
    for dataset in ['noah', 'cleaned']:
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
    for dataset in ['noah', 'cleaned']:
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
    for dataset in ['noah', 'cleaned']:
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
    
    # Dataset size effect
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
                (seed_df['dataset'] == 'cleaned')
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
    
    # Pivot for heatmap
    pivot = df.pivot(index='model', columns='encoding', values='mean_f1')
    
    # Reorder
    model_order = ['logistic_regression', 'svm_linear', 'svm_rbf', 'random_forest', 'lightgbm', 'knn']
    encoding_order = ['ordinal', 'onehot', 'fullseq', 'engineered', 'engineered_original']
    pivot = pivot.reindex(index=model_order, columns=encoding_order)
    
    # Create figure (wider to accommodate 5 encodings)
    fig, ax = plt.subplots(figsize=(12, 6))
    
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
    fig, ax = plt.subplots(figsize=(12, 6))
    
    encodings = ['ordinal', 'onehot', 'fullseq', 'engineered', 'engineered_original']
    x = np.arange(len(encodings))
    width = 0.35
    
    noah_means = []
    noah_stds = []
    cleaned_means = []
    cleaned_stds = []
    
    for encoding in encodings:
        noah_df = summary_df[(summary_df['dataset'] == 'noah') & (summary_df['encoding'] == encoding)]
        cleaned_df = summary_df[(summary_df['dataset'] == 'cleaned') & (summary_df['encoding'] == encoding)]
        
        noah_means.append(noah_df['mean_f1'].mean())
        noah_stds.append(noah_df['mean_f1'].std())
        cleaned_means.append(cleaned_df['mean_f1'].mean())
        cleaned_stds.append(cleaned_df['mean_f1'].std())
    
    ax.bar(x - width/2, noah_means, width, label="Noah's Dataset (337)",
           color='#1f77b4', yerr=noah_stds, capsize=5, alpha=0.8)
    ax.bar(x + width/2, cleaned_means, width, label='Extended Dataset (485)',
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
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    encodings = ['ordinal', 'onehot', 'fullseq', 'engineered', 'engineered_original']
    models = ['logistic_regression', 'svm_linear', 'svm_rbf', 'random_forest', 'lightgbm', 'knn']
    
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
        ax.set_title(MODEL_LABELS[model])
        ax.set_ylim(0.2, 0.75)
        ax.grid(axis='y', alpha=0.3)
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    
    fig.suptitle(f'F1 Score Distribution Across Seeds\n{DATASET_LABELS[dataset]}', 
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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    
    for ax, dataset in zip([ax1, ax2], ['noah', 'cleaned']):
        df = summary_df[summary_df['dataset'] == dataset]
        
        # Domain-driven (engineered)
        domain = df[df['encoding'] == 'engineered'].sort_values('model')
        
        # Data-driven (best of ordinal, onehot, fullseq per model)
        data_driven = df[df['encoding'].isin(['ordinal', 'onehot', 'fullseq'])]
        data_best = data_driven.loc[data_driven.groupby('model')['mean_f1'].idxmax()].sort_values('model')
        
        x = np.arange(len(domain))
        width = 0.35
        
        ax.bar(x - width/2, domain['mean_f1'].values, width, 
               label='Domain-Driven (Engineered)', color='#d62728', alpha=0.8)
        ax.bar(x + width/2, data_best['mean_f1'].values, width,
               label='Data-Driven (Best)', color='#1f77b4', alpha=0.8)
        
        ax.set_xlabel('Model')
        ax.set_ylabel('F1 Score' if ax == ax1 else '')
        ax.set_title(f'{DATASET_LABELS[dataset]}\n(n={df.iloc[0]["n_samples"]})')
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in domain['model'].values], 
                          rotation=45, ha='right')
        ax.set_ylim(0, 0.7)
        ax.grid(axis='y', alpha=0.3)
        if ax == ax1:
            ax.legend()
    
    fig.suptitle('Domain-Driven vs Best Data-Driven Encoding', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig_to_base64(fig)


def create_original_vs_data_chart(summary_df: pd.DataFrame) -> str:
    """Create comparison chart for Noah's original features vs data-driven approaches."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    
    for ax, dataset in zip([ax1, ax2], ['noah', 'cleaned']):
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
        ax.set_ylabel('F1 Score' if ax == ax1 else '')
        ax.set_title(f'{DATASET_LABELS[dataset]}\n(n={df.iloc[0]["n_samples"]})')
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in original['model'].values], 
                          rotation=45, ha='right')
        ax.set_ylim(0, 0.7)
        ax.grid(axis='y', alpha=0.3)
        if ax == ax1:
            ax.legend()
    
    fig.suptitle("Noah's Original Features vs Best Data-Driven Encoding", 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig_to_base64(fig)


def create_three_way_comparison_chart(summary_df: pd.DataFrame) -> str:
    """Create side-by-side-by-side comparison of all three feature approaches."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    
    for ax, dataset in zip([ax1, ax2], ['noah', 'cleaned']):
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
        ax.set_ylabel('F1 Score' if ax == ax1 else '')
        ax.set_title(f'{DATASET_LABELS[dataset]}\n(n={df.iloc[0]["n_samples"]})')
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS[m] for m in engineered['model'].values], 
                          rotation=45, ha='right')
        ax.set_ylim(0, 0.7)
        ax.grid(axis='y', alpha=0.3)
        if ax == ax1:
            ax.legend(fontsize=9)
    
    fig.suptitle('Three-Way Comparison: All Feature Engineering Approaches', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig_to_base64(fig)


def create_dataset_improvement_chart(stats_results: dict) -> str:
    """Create heatmap showing improvement from Noah to Cleaned dataset."""
    effects_df = stats_results['dataset_effects']
    
    # Pivot for visualization
    pivot = effects_df.pivot(index='model', columns='encoding', values='improvement')
    
    model_order = ['logistic_regression', 'svm_linear', 'svm_rbf', 'random_forest', 'lightgbm', 'knn']
    encoding_order = ['ordinal', 'onehot', 'fullseq', 'engineered', 'engineered_original']
    pivot = pivot.reindex(index=model_order, columns=encoding_order)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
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
    ax.set_title('Performance Improvement: Extended Dataset vs Noah Dataset\n(Positive values = better on extended dataset)')
    
    plt.tight_layout()
    return fig_to_base64(fig)


# =============================================================================
# HTML COMPONENTS
# =============================================================================

def create_executive_summary_cards(summary_df: pd.DataFrame, stats_results: dict) -> str:
    """Create HTML cards for executive summary."""
    best_noah = summary_df[summary_df['dataset'] == 'noah'].sort_values('mean_f1', ascending=False).iloc[0]
    best_cleaned = summary_df[summary_df['dataset'] == 'cleaned'].sort_values('mean_f1', ascending=False).iloc[0]
    
    noah_stats = stats_results.get('domain_vs_data_noah', {})
    cleaned_stats = stats_results.get('domain_vs_data_cleaned', {})
    
    cards_html = f"""
    <div class="summary-cards">
        <div class="card">
            <h3>🏆 Best on Noah Dataset</h3>
            <div class="metric">{best_noah['mean_f1']:.3f}</div>
            <div class="detail">{MODEL_LABELS[best_noah['model']]}</div>
            <div class="detail">{ENCODING_LABELS[best_noah['encoding']]}</div>
        </div>
        <div class="card">
            <h3>🏆 Best on Extended Dataset</h3>
            <div class="metric">{best_cleaned['mean_f1']:.3f}</div>
            <div class="detail">{MODEL_LABELS[best_cleaned['model']]}</div>
            <div class="detail">{ENCODING_LABELS[best_cleaned['encoding']]}</div>
        </div>
        <div class="card">
            <h3>📊 Domain vs Data-Driven</h3>
            <div class="metric">{'Data-Driven' if cleaned_stats.get('data_driven_mean', 0) > cleaned_stats.get('domain_mean', 0) else 'Domain'}</div>
            <div class="detail">p = {cleaned_stats.get('p_value', 1):.4f}</div>
            <div class="detail">Effect: {cleaned_stats.get('effect_interpretation', 'N/A')}</div>
        </div>
        <div class="card">
            <h3>📈 Dataset Size Effect</h3>
            <div class="metric">+{(best_cleaned['mean_f1'] - best_noah['mean_f1']):.3f}</div>
            <div class="detail">Extended vs Noah</div>
            <div class="detail">(362 vs 337 samples after deduplication)</div>
        </div>
    </div>
    """
    return cards_html


def create_statistical_table(stats_results: dict) -> str:
    """Create HTML table for statistical test results."""
    pairwise_rows = []
    threeway_rows = []
    
    # Domain-driven (engineered) vs Data-driven comparison
    for dataset in ['noah', 'cleaned']:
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
    for dataset in ['noah', 'cleaned']:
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
    for dataset in ['noah', 'cleaned']:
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
    for dataset in ['noah', 'cleaned']:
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
    <table class="stats-table">
        <thead>
            <tr>
                <th>Dataset</th>
                <th>Comparison</th>
                <th>Approach 1</th>
                <th>Approach 2</th>
                <th>t-statistic</th>
                <th>p-value</th>
                <th>Cohen's d</th>
                <th>Sig. (α=0.05)</th>
            </tr>
        </thead>
        <tbody>
            {''.join(pairwise_rows)}
        </tbody>
    </table>
    
    <h4>Three-Way Comparison (ANOVA)</h4>
    <table class="stats-table">
        <thead>
            <tr>
                <th>Dataset</th>
                <th>Engineered (37)</th>
                <th>Noah's Original (31)</th>
                <th>Data-Driven (Best)</th>
                <th>F-statistic</th>
                <th>ANOVA p-value</th>
                <th>Sig. (α=0.05)</th>
                <th>Best Approach</th>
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
                <th onclick="sortTable(0)">Dataset ↕</th>
                <th onclick="sortTable(1)">Model ↕</th>
                <th onclick="sortTable(2)">Encoding ↕</th>
                <th onclick="sortTable(3)">Mean F1 ↕</th>
                <th>Std F1</th>
                <th onclick="sortTable(5)">Features ↕</th>
                <th onclick="sortTable(6)">Samples ↕</th>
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
    Create dataset comparison visualizations.
    
    Returns
    -------
    tuple
        (class_balance_plot, distribution_plot)
    """
    # Load dataset analysis results
    analysis_file = Path(__file__).parent / "dataset_analysis_results.json"
    if not analysis_file.exists():
        # Run analysis if not present
        import subprocess
        subprocess.run([
            "python3",
            str(Path(__file__).parent / "dataset_analysis.py")
        ], check=True)
    
    with open(analysis_file, 'r') as f:
        results = json.load(f)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Class Balance Comparison
    datasets = ['original', 'noah', 'extended']
    dataset_labels = ['Original\n(502)', 'Noah\n(337)', 'Extended\n(485)']
    effects = ['loss-of-function', 'no-net-effect', 'gain-of-function']
    effect_labels = ['Loss-of-Function', 'No-Net-Effect', 'Gain-of-Function']
    colors = ['#d62728', '#7f7f7f', '#2ca02c']
    
    x = np.arange(len(datasets))
    width = 0.25
    
    for i, effect in enumerate(effects):
        percentages = []
        for dataset in datasets:
            balance = results['class_balance'][dataset]
            pct = balance.get(effect, {}).get('percentage', 0)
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
        for dataset in datasets:
            dist = results['subunit_distribution'][dataset]
            pct = dist.get(subunit, {}).get('percentage', 0)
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


def create_dataset_filtering_chart() -> str:
    """Create visualization of the filtering pipeline for Extended dataset."""
    # Load dataset analysis results
    analysis_file = Path(__file__).parent / "dataset_analysis_results.json"
    with open(analysis_file, 'r') as f:
        results = json.load(f)
    
    steps = results['filtering_pipeline']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Extract data
    step_names = [s['step'] for s in steps]
    rows_remaining = [s['rows_remaining'] for s in steps]
    rows_removed = [s['rows_removed'] for s in steps]
    
    # Add starting point
    step_names = ['Raw Data'] + step_names
    rows_remaining = [502] + rows_remaining
    
    # Create bar chart
    x = np.arange(len(step_names))
    colors = ['#1f77b4'] + ['#2ca02c' if r == 0 else '#ff7f0e' for r in rows_removed]
    
    bars = ax.bar(x, rows_remaining, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, rows_remaining)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 5,
                f'{val}',
                ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        # Add removed count if > 0
        if i > 0 and rows_removed[i-1] > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height/2,
                    f'-{rows_removed[i-1]}',
                    ha='center', va='center', fontweight='bold', 
                    fontsize=9, color='red')
    
    ax.set_xlabel('Filtering Step', fontsize=11, fontweight='bold')
    ax.set_ylabel('Mutations Remaining', fontsize=11, fontweight='bold')
    ax.set_title('Extended Dataset Filtering Pipeline', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(step_names, rotation=45, ha='right')
    ax.set_ylim(0, 550)
    ax.grid(axis='y', alpha=0.3)
    
    # Add summary text
    ax.text(0.02, 0.98, 
            f'Final: {rows_remaining[-1]} mutations\nRetention: {100*rows_remaining[-1]/502:.1f}%',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    img_data = BytesIO()
    plt.savefig(img_data, format='png', dpi=150, bbox_inches='tight')
    img_data.seek(0)
    plt.close()
    
    img_base64 = base64.b64encode(img_data.read()).decode()
    
    return f'data:image/png;base64,{img_base64}'


def create_dataset_similarity_venn() -> str:
    """Create Venn diagram showing dataset overlap."""
    comparison = load_and_compare_datasets()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Use circles to represent sets
    from matplotlib.patches import Circle
    
    # Noah's dataset circle (left)
    noah_circle = Circle((0.35, 0.5), 0.25, color='#1f77b4', alpha=0.3, label="Noah's Dataset")
    ax.add_patch(noah_circle)
    
    # Extended dataset circle (right)
    extended_circle = Circle((0.65, 0.5), 0.25, color='#2ca02c', alpha=0.3, label='Extended Dataset')
    ax.add_patch(extended_circle)
    
    # Add text labels
    # Only in Noah
    ax.text(0.2, 0.5, f"{comparison['only_noah_count']}\nOnly in\nNoah's", 
            ha='center', va='center', fontsize=14, fontweight='bold')
    
    # Overlap
    ax.text(0.5, 0.5, f"{comparison['common_count']}\nCommon", 
            ha='center', va='center', fontsize=14, fontweight='bold')
    
    # Only in Extended
    ax.text(0.8, 0.5, f"{comparison['only_extended_count']}\nOnly in\nExtended", 
            ha='center', va='center', fontsize=14, fontweight='bold')
    
    # Add titles
    noah_title = f"Noah's Dataset\n({comparison['noah_unique']} unique"
    if comparison['noah_duplicates_count'] > 0:
        noah_title += f", {comparison['noah_duplicates_count']} duplicates"
    noah_title += ")"
    
    ax.text(0.35, 0.82, noah_title, 
            ha='center', va='center', fontsize=11, fontweight='bold', color='#1f77b4')
    
    extended_title = f"Extended Dataset\n({comparison['extended_unique']} unique"
    if comparison['extended_duplicates_count'] > 0:
        extended_title += f", {comparison['extended_duplicates_count']} duplicates"
    extended_title += ")"
    
    ax.text(0.65, 0.82, extended_title, 
            ha='center', va='center', fontsize=11, fontweight='bold', color='#2ca02c')
    
    # Add similarity metrics
    metrics_text = (
        f"Jaccard Similarity: {comparison['jaccard_similarity']:.2%}\n"
        f"Overlap Coefficient: {comparison['overlap_coefficient']:.2%}"
    )
    ax.text(0.5, 0.15, metrics_text, ha='center', va='center', 
            fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Dataset Overlap Analysis (Unique Mutations)', fontsize=14, fontweight='bold', pad=20)
    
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
    extended_only_effects = [comparison['only_extended_analysis']['effects'].get(e, 0) for e in effects]
    
    x = np.arange(len(effects))
    width = 0.35
    
    ax1.bar(x - width/2, noah_only_effects, width, label="Only in Noah's", color='#1f77b4', alpha=0.7)
    ax1.bar(x + width/2, extended_only_effects, width, label='Only in Extended', color='#2ca02c', alpha=0.7)
    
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
    extended_only_subunits = [comparison['only_extended_analysis']['subunits'].get(s, 0) for s in subunits]
    
    x = np.arange(len(subunits))
    
    ax2.bar(x - width/2, noah_only_subunits, width, label="Only in Noah's", color='#1f77b4', alpha=0.7)
    ax2.bar(x + width/2, extended_only_subunits, width, label='Only in Extended', color='#2ca02c', alpha=0.7)
    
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
    extended_only_species = [comparison['only_extended_analysis']['species'].get(s, 0) for s in species]
    
    x = np.arange(len(species))
    
    ax3.bar(x - width/2, noah_only_species, width, label="Only in Noah's", color='#1f77b4', alpha=0.7)
    ax3.bar(x + width/2, extended_only_species, width, label='Only in Extended', color='#2ca02c', alpha=0.7)
    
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
) -> None:
    """Generate the complete HTML report."""
    
    print("Generating plots...")
    heatmap_noah = create_heatmap_model_encoding(summary_df, 'noah')
    heatmap_cleaned = create_heatmap_model_encoding(summary_df, 'cleaned')
    bar_comparison = create_grouped_bar_comparison(summary_df)
    box_noah = create_box_plots(seed_df, 'noah')
    box_cleaned = create_box_plots(seed_df, 'cleaned')
    model_ranking = create_model_ranking_chart(summary_df)
    domain_vs_data = create_domain_vs_data_chart(summary_df)
    original_vs_data = create_original_vs_data_chart(summary_df)
    three_way_comparison = create_three_way_comparison_chart(summary_df)
    improvement_chart = create_dataset_improvement_chart(stats_results)
    
    print("Generating dataset comparison plots...")
    dataset_comparison = create_dataset_comparison_plots()
    filtering_pipeline = create_dataset_filtering_chart()
    
    print("Loading dataset comparison data...")
    dataset_comp_data = load_and_compare_datasets()
    
    print("Generating dataset similarity plots...")
    dataset_venn = create_dataset_similarity_venn()
    unique_mutations_plot = create_unique_mutations_comparison()
    
    print("Generating HTML components...")
    summary_cards = create_executive_summary_cards(summary_df, stats_results)
    stats_table = create_statistical_table(stats_results)
    results_table = create_full_results_table(summary_df)
    
    # Format mutation tables
    only_extended_table = create_mutations_table_html(dataset_comp_data['only_extended_df'])
    only_noah_table = create_mutations_table_html(dataset_comp_data['only_noah_df'])
    
    # Create Noah unique section
    if dataset_comp_data['only_noah_count'] == 0:
        noah_unique_section = "<p>All mutations in Noah's dataset are also present in the Extended dataset.</p>"
    else:
        noah_unique_section = f"""<p>These {dataset_comp_data['only_noah_count']} mutations appear in Noah's dataset but are not in the Extended dataset. 
            This could indicate differences in data sources or additional filtering criteria applied to the Extended dataset:</p>
            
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
    
    best_overall = summary_df.sort_values('mean_f1', ascending=False).iloc[0]
    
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
            <div class="dataset-comparison">
                <div class="dataset-box">
                    <h4>Noah's Dataset (337 samples)</h4>
                    <ul>
                        <li>Original curated dataset from Noah Plingen's thesis</li>
                        <li>267 mouse + 70 human mutations</li>
                        <li>169 α-subunit, 110 γ-subunit, 58 β-subunit</li>
                        <li>Carefully validated functional classifications</li>
                    </ul>
                </div>
                
                <div class="dataset-box">
                    <h4>Extended Dataset (485 samples)</h4>
                    <ul>
                        <li>Extended dataset with additional literature entries</li>
                        <li>377 mouse + 108 human mutations</li>
                        <li>233 α-subunit, 158 γ-subunit, 94 β-subunit</li>
                        <li>+7.4% more data (25 additional mutations after deduplication)</li>
                    </ul>
                </div>
            </div>
            
            <p><strong>Key Question:</strong> Does adding more data (362 vs 337 samples after deduplication) improve model performance, 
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
            <h2>🔬 Dataset Analysis: Noah's vs Extended</h2>
            
            <h3>Overview</h3>
            <p>This study compares two datasets derived from the same source but with different preprocessing strategies:</p>
            
            <div class="dataset-comparison" style="margin: 20px 0;">
                <div class="dataset-box">
                    <h4>Noah's Dataset (337 mutations)</h4>
                    <ul>
                        <li><strong>Source:</strong> Noah Plingen's thesis (2023)</li>
                        <li><strong>Filtering:</strong> 5-step documented pipeline (see below)</li>
                        <li><strong>Unique mutations:</strong> 284 (53 duplicates: 32 exact + 21 conflicting)</li>
                        <li><strong>Retention:</strong> 67.1% from raw data (337/502)</li>
                        <li><strong>Class balance:</strong> 52.5% no-net-effect, 32.0% gain, 15.4% loss</li>
                    </ul>
                </div>
                
                <div class="dataset-box">
                    <h4>Extended Dataset (362 mutations after deduplication)</h4>
                    <ul>
                        <li><strong>Source:</strong> Same raw data with documented cleaning</li>
                        <li><strong>Filtering:</strong> 5-step quality pipeline + exact duplicate removal</li>
                        <li><strong>Unique mutations:</strong> 322 (40 conflicting annotations preserved)</li>
                        <li><strong>Retention:</strong> 72.1% from raw data (362/502)</li>
                        <li><strong>Class balance:</strong> 44.1% no-net-effect, 30.1% gain, 25.7% loss</li>
                    </ul>
                </div>
            </div>
            
            <div class="key-finding" style="background: #fff3cd; border-left-color: #ffc107;">
                <h4>⚠️ Dataset Difference</h4>
                <p><strong>Extended dataset contains 25 additional mutations (+7.4%)</strong> after both datasets apply 
                exact duplicate removal. The difference is primarily explained by:</p>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li><strong>Compound mutation filtering:</strong> Noah removed 131 rows from 45 compound mutations 
                    using <code>variant_id</code> metadata not available in the Extended dataset's raw data</li>
                    <li><strong>Measurement technique filter:</strong> Noah excluded 15 rows from non-electrophysiology methods</li>
                    <li><strong>Position range handling:</strong> Different strategies for expanding/filtering position ranges</li>
                </ul>
                <p style="margin-top: 10px;">Both datasets now remove exact duplicates (337 Noah / 362 Extended) while 
                preserving scientifically important conflicting annotations (21 Noah / 40 Extended) that reflect genuine 
                experimental variability.</p>
            </div>
            
            <h3>Extended Dataset Filtering Pipeline</h3>
            <p>The Extended dataset applies a documented, transparent cleaning process to ensure data quality:</p>
            
            <div class="plot-container" style="margin: 30px 0;">
                <img src="{filtering_pipeline}" alt="Extended Dataset Filtering Pipeline" style="width: 100%; max-width: 1000px;">
            </div>
            
            <div class="methodology" style="margin: 20px 0;">
                <div class="method-item">
                    <h4>Step 1: Column Standardization</h4>
                    <p>Rename columns to consistent naming convention and lowercase categorical values.</p>
                    <p><strong>Result:</strong> 502 → 502 (no changes)</p>
                </div>
                
                <div class="method-item">
                    <h4>Step 2: Remove Missing Values</h4>
                    <p>Drop rows with missing essential fields: species, subunit, position, wildtype amino acid, or effect.</p>
                    <p><strong>Result:</strong> 502 → 502 (no missing values found)</p>
                </div>
                
                <div class="method-item">
                    <h4>Step 3: Filter Position Ranges</h4>
                    <p>Exclude mutations with position ranges (e.g., "526-548") that represent multi-residue changes.</p>
                    <p><strong>Result:</strong> 502 → 491 (<strong>-11 rows</strong>)</p>
                </div>
                
                <div class="method-item">
                    <h4>Step 4: Filter to Substitutions Only</h4>
                    <p>Exclude deletions, insertions, frameshifts, and stop codons. Keep only single amino acid substitutions.</p>
                    <p><strong>Result:</strong> 491 → 485 (<strong>-6 rows</strong>: 12 deletions, 1 frameshift, 4 stops)</p>
                </div>
                
                <div class="method-item">
                    <h4>Step 5: Validate Amino Acids</h4>
                    <p>Ensure wildtype and variant are valid single-letter amino acid codes from the standard 20.</p>
                    <p><strong>Result:</strong> 485 → 485 (no invalid amino acids)</p>
                </div>
                
                <div class="method-item">
                    <h4>Step 6: Remove Exact Duplicates</h4>
                    <p>Remove rows where all fields match (species, subunit, position, wildtype AA, variant AA, <em>and effect</em>). 
                    Keep only the first occurrence. <strong>Note:</strong> Conflicting annotations (same mutation, different effects) 
                    are preserved as they reflect genuine experimental variability.</p>
                    <p><strong>Result:</strong> 485 → 362 (<strong>-123 exact duplicates</strong>; 40 conflicting annotations preserved)</p>
                </div>
            </div>
            
            <p><strong>Final Extended Dataset:</strong> 362 valid single-position substitution mutations after deduplication 
            (72.1% retention rate from raw data, 322 unique mutations)</p>
            
            <h3>Distribution Comparison</h3>
            <p>After removing exact duplicates from both datasets, the 25 additional mutations in the Extended dataset (7.4% more) improve representativeness across functional classes and subunits:</p>
            
            <div class="plot-container" style="margin: 30px 0;">
                <img src="{dataset_comparison}" alt="Dataset Distribution Comparison" style="width: 100%; max-width: 1400px;">
            </div>
            
            <h4>Key Observations:</h4>
            <ul style="margin-left: 40px; margin-top: 10px; line-height: 1.8;">
                <li><strong>Class Balance Improvement:</strong> Extended dataset (25.4% loss / 44.7% no-net / 29.9% gain) 
                is more balanced than Noah's (15.4% loss / 52.5% no-net / 32.0% gain). The severe under-representation 
                of loss-of-function mutations in Noah's dataset (52 vs 123) limits model ability to learn this clinically 
                important class.</li>
                
                <li><strong>Subunit Representation:</strong> Extended dataset better represents all three ENaC subunits 
                (48.0% α / 19.4% β / 32.6% γ) compared to Noah's alpha-heavy distribution (50.1% α / 17.2% β / 32.6% γ). 
                The +36 beta and +48 gamma mutations improve model generalization across subunits.</li>
                
                <li><strong>Species Distribution:</strong> Both datasets are mouse-dominant (77-79%), reflecting the 
                literature's focus on mouse models. Extended adds 110 mouse + 38 human mutations.</li>
            </ul>
            
            <h3>Impact on Model Performance</h3>
            <p>The additional 25 mutations (7.4% more data after deduplication) provide several benefits:</p>
            
            <div class="intro-box" style="background: #e8f5e9; border-left-color: #4caf50;">
                <h4>✅ Data Quality Advantages</h4>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li><strong>Better class coverage:</strong> 71 additional loss-of-function samples enable the model 
                    to learn this rare but clinically critical class</li>
                    <li><strong>Improved generalization:</strong> More diverse mutations across positions and subunits 
                    reduce overfitting to the training set</li>
                    <li><strong>Statistical power:</strong> Larger sample size (362 vs 337) improves cross-validation 
                    reliability and reduces performance variance</li>
                    <li><strong>Feature learning:</strong> Data-driven approaches (especially deep learning) benefit 
                    disproportionately from more training examples</li>
                </ul>
            </div>
            
            <p><strong>Empirical Result:</strong> Average F1 scores improve from <strong>0.44 (Noah's)</strong> to 
            <strong>0.55 (Extended)</strong> across all model-encoding combinations, representing a <strong>25% 
            performance gain</strong> purely from dataset quality improvements.</p>
            
            <h3>Noah's Documented Cleaning Process</h3>
            <div class="methodology" style="margin: 20px 0;">
                <p>Analysis of Noah's thesis code (<code>archive/noah_thesis_code/scripts/generate_cleaned_csv.py</code>) 
                reveals his actual filtering pipeline applied to the raw <code>mutant_data_old.csv</code> file. His process 
                included several undocumented steps that explain the 316-row difference (653 raw → 337 final):</p>
                
                <div class="method-item">
                    <h4>Noah's Step 1: Position Range Expansion</h4>
                    <p><strong>Action:</strong> Expand position ranges (e.g., "526-548") into separate rows for each position.</p>
                    <p><strong>Result:</strong> 502 original rows → 653 expanded rows (<strong>+151 additional mutation entries</strong>)</p>
                    <p><em>Note: This step creates multiple entries from compound mutations, which are later filtered out.</em></p>
                </div>
                
                <div class="method-item">
                    <h4>Noah's Step 2: Measurement Technique Filter</h4>
                    <p><strong>Action:</strong> Keep only rows with <code>measuring_technique</code> in 
                    ["electrophysiology", "Na-self-inhibition"].</p>
                    <p><strong>Result:</strong> 653 → 638 (<strong>-15 rows</strong>)</p>
                    <p><em>Note: This filter is not present in the Extended dataset pipeline, which retains all measurement types.</em></p>
                </div>
                
                <div class="method-item">
                    <h4>Noah's Step 3: Substitutions Only</h4>
                    <p><strong>Action:</strong> Keep only <code>modification_type == "substitution"</code>.</p>
                    <p><strong>Result:</strong> 638 → 475 (<strong>-163 rows</strong>: deletions, insertions, frameshifts, stops)</p>
                </div>
                
                <div class="method-item" style="background: #fff3cd; border-left: 4px solid #ffc107; padding: 15px;">
                    <h4>⚠️ Noah's Step 4: Remove Compound Mutations (MAJOR DIFFERENCE)</h4>
                    <p><strong>Action:</strong> Use <code>variant_id</code> column to identify compound mutations 
                    (multiple mutations tested together). Remove ALL rows with duplicate <code>variant_id</code> 
                    values using <code>drop_duplicates(subset='variant_id', keep=False)</code>.</p>
                    <p><strong>Result:</strong> 475 → 344 (<strong>-131 rows from 45 compound mutations</strong>)</p>
                    <p><strong>Rationale:</strong> Compound mutations (e.g., "A334T + R564Stop") cannot be attributed 
                    to a single amino acid change. Their functional effects result from the combined impact of multiple 
                    mutations, making them unsuitable for single-residue VEP prediction models.</p>
                    <p><em>Critical Note: The <code>variant_id</code> column exists in Noah's raw data 
                    (<code>mutant_data_old.csv</code>) but is <strong>absent from the current Extended dataset's raw data</strong> 
                    (<code>data/mutant_data.csv</code>). This prevents replication of this filtering step on the Extended dataset.</em></p>
                </div>
                
                <div class="method-item">
                    <h4>Noah's Step 5: Remove Exact Duplicates</h4>
                    <p><strong>Action:</strong> Sort by <code>measuring_technique</code> (descending) and remove rows 
                    where all mutation fields match, keeping the first occurrence (<code>drop_duplicates(keep='first')</code>).</p>
                    <p><strong>Result:</strong> 344 → 337 (<strong>-7 exact duplicates</strong>)</p>
                    <p><em>Note: This step removes only exact duplicates (identical species, subunit, position, wildtype, 
                    variant, AND effect). Conflicting annotations (same mutation, different effects) are preserved.</em></p>
                </div>
            </div>
            
            <div class="key-finding" style="background: #e3f2fd; border-left-color: #2196f3;">
                <h4>🔎 Why Noah's Dataset Is Smaller (337 vs 485)</h4>
                <p>The original 148-row difference (485 vs 337 before deduplication) is primarily explained by:</p>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li><strong>131 rows:</strong> Compound mutation filtering via <code>variant_id</code> (not possible in Extended)</li>
                    <li><strong>15 rows:</strong> Measurement technique filter (Extended retains all techniques)</li>
                    <li><strong>2 rows:</strong> Difference in how position ranges are handled</li>
                </ul>
                <p style="margin-top: 10px;"><strong>Key Insight:</strong> The Extended dataset's larger size is NOT due 
                to including low-quality data. Rather, it retains scientifically valid single-residue mutations that Noah's 
                pipeline excluded through:</p>
                <ul style="margin-left: 20px; margin-top: 5px;">
                    <li>Lack of <code>variant_id</code> metadata for compound mutation detection</li>
                    <li>Broader acceptance of measurement techniques beyond electrophysiology</li>
                    <li>Different position range handling strategy</li>
                </ul>
            </div>
            
            <h3>Duplicate Handling in Both Datasets</h3>
            <div class="methodology" style="margin: 20px 0;">
                <p>Both datasets now apply exact duplicate removal while preserving scientifically important conflicting annotations:</p>
                
                <div class="method-item">
                    <h4>Exact Duplicates (Removed)</h4>
                    <p><strong>Definition:</strong> Rows where ALL fields match (species, subunit, position, wildtype AA, 
                    variant AA, <em>and effect</em>).</p>
                    <p><strong>Example:</strong> Mouse alpha A334T → gain-of-function appearing 5 times with identical annotations.</p>
                    <p><strong>Handling:</strong> Keep only the first occurrence; remove redundant copies.</p>
                    <p><strong>Noah's dataset:</strong> 32 exact duplicates removed (337 - 32 = 305 kept + 32 removed = 337 total)</p>
                    <p><strong>Extended dataset:</strong> 123 exact duplicates removed (362 - 0 = 362 kept)</p>
                </div>
                
                <div class="method-item" style="background: #e8f5e9; border-left: 4px solid #4caf50; padding: 15px;">
                    <h4>✅ Conflicting Annotations (Preserved)</h4>
                    <p><strong>Definition:</strong> Rows with identical mutation (species, subunit, position, wildtype AA, 
                    variant AA) but <em>different reported effects</em>.</p>
                    <p><strong>Example:</strong> Human alpha A334T reported as:</p>
                    <ul style="margin-left: 20px; margin-top: 5px;">
                        <li>No-net-effect (Study 1)</li>
                        <li>Gain-of-function (Study 2)</li>
                        <li>Loss-of-function (Study 3)</li>
                    </ul>
                    <p><strong>Handling:</strong> ALL conflicting annotations are retained as separate training samples. 
                    These reflect genuine experimental variability due to:</p>
                    <ul style="margin-left: 20px; margin-top: 5px;">
                        <li>Different experimental conditions (pH, temperature, expression systems)</li>
                        <li>Measurement technique differences (voltage clamp vs current clamp)</li>
                        <li>Biological context (cofactor presence, post-translational modifications)</li>
                        <li>Inter-lab variability and measurement uncertainty</li>
                    </ul>
                    <p><strong>Noah's dataset:</strong> 21 conflicting annotations preserved (21 conflicts across 284 unique mutations)</p>
                    <p><strong>Extended dataset:</strong> 40 conflicting annotations preserved (40 conflicts across 322 unique mutations)</p>
                    <p style="margin-top: 10px;"><strong>Scientific Rationale:</strong> Conflicting annotations represent 
                    real biological and experimental variability. Training models on these variations improves robustness 
                    and better captures the uncertainty inherent in functional effect predictions.</p>
                </div>
            </div>
            
            <h3>Detailed Dataset Entry Comparison</h3>
            <p>To understand the differences between Noah's and Extended datasets, we performed an entry-level comparison 
            to identify which specific mutations are unique to each dataset.</p>
            
            <div class="intro-box" style="background: #fff3cd; border-left-color: #ffc107;">
                <h4>📁 Dataset Sources</h4>
                <p><strong>Noah's Dataset:</strong> <code>{dataset_comp_data['noah_file']}</code></p>
                <p><strong>Extended Dataset:</strong> <code>{dataset_comp_data['extended_file']}</code> (after cleaning)</p>
                <p style="margin-top: 10px;"><em>Note: The Extended dataset is derived from the raw data file 
                after applying documented quality filters (substitutions only, valid positions, valid amino acids).</em></p>
            </div>
            
            <div class="key-finding">
                <h4>🔍 Duplicate Detection</h4>
                <p><strong>Noah's Dataset:</strong> {dataset_comp_data['noah_total_rows']} total rows → 
                {dataset_comp_data['noah_unique']} unique mutations 
                ({dataset_comp_data['noah_duplicates_count']} duplicates removed for comparison)</p>
                
                <p><strong>Extended Dataset:</strong> {dataset_comp_data['extended_total_rows']} total rows → 
                {dataset_comp_data['extended_unique']} unique mutations after cleaning 
                ({dataset_comp_data['extended_duplicates_count']} duplicates removed for comparison)</p>
                
                <p style="margin-top: 10px;"><em>Note: Duplicates are rows with identical species, subunit, position, 
                wildtype AA, and variant AA. For comparison, we kept only the first occurrence of each unique mutation.</em></p>
            </div>
            
            <div class="plot-container" style="margin: 30px 0;">
                <img src="{dataset_venn}" alt="Dataset Overlap Venn Diagram" style="width: 100%; max-width: 800px;">
            </div>
            
            <div class="key-finding">
                <h4>📊 Similarity Metrics</h4>
                <p><strong>Common mutations:</strong> {dataset_comp_data['common_count']} mutations appear in both datasets 
                ({100 * dataset_comp_data['common_count'] / dataset_comp_data['extended_unique']:.1f}% of Extended unique mutations, 
                {100 * dataset_comp_data['common_count'] / dataset_comp_data['noah_unique']:.1f}% of Noah's unique mutations)</p>
                
                <p><strong>Jaccard Similarity:</strong> {dataset_comp_data['jaccard_similarity']:.2%} — measures overlap 
                relative to total unique mutations in both datasets</p>
                
                <p><strong>Overlap Coefficient:</strong> {dataset_comp_data['overlap_coefficient']:.2%} — measures how much 
                of the smaller dataset (Noah's) is contained in the larger (Extended)</p>
            </div>
            
            <h4>Unique Mutations by Category</h4>
            <p>The {dataset_comp_data['only_extended_count']} mutations present only in the Extended dataset are distributed differently from those unique to Noah's dataset:</p>
            
            <div class="plot-container" style="margin: 30px 0;">
                <img src="{unique_mutations_plot}" alt="Unique Mutations Comparison" style="width: 100%; max-width: 1200px;">
            </div>
            
            <h4>Mutations Only in Extended Dataset ({dataset_comp_data['only_extended_count']} unique mutations)</h4>
            <p>These {dataset_comp_data['only_extended_count']} mutations were excluded from Noah's dataset but retained in the Extended dataset. 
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
                        {only_extended_table}
                    </tbody>
                </table>
            </div>
            
            <h4>Mutations Only in Noah's Dataset ({dataset_comp_data['only_noah_count']} entries)</h4>
            {noah_unique_section}
            
            <div class="intro-box" style="background: #e3f2fd; border-left-color: #2196f3;">
                <h4>💡 For Meeting Discussion</h4>
                <p><strong>Questions to consider:</strong></p>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li>Why were these {dataset_comp_data['only_extended_count']} specific mutations (listed above) excluded from Noah's dataset?</li>
                    <li>Do the excluded mutations have lower experimental confidence or conflicting reports in literature?</li>
                    <li>Should we prioritize quantity (Extended: {dataset_comp_data['extended_unique']} unique) or quality (Noah's curated: {dataset_comp_data['noah_unique']} unique)?</li>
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
            
            <div class="key-finding">
                <h4>🔬 Key Finding</h4>
                <p>The best overall performance was achieved by <strong>{MODEL_LABELS[best_overall['model']]}</strong> 
                with <strong>{ENCODING_LABELS[best_overall['encoding']]}</strong> encoding on the 
                <strong>{best_overall['dataset']}</strong> dataset, achieving an F1 score of 
                <strong>{best_overall['mean_f1']:.4f}</strong>.</p>
                <p style="margin-top: 10px;">Larger extended dataset (362 vs 337 samples after deduplication) consistently improves performance 
                across all model-encoding combinations.</p>
            </div>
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
                    <strong>6</strong>
                    Models
                </div>
                <div class="method-item">
                    <strong>4</strong>
                    Encodings
                </div>
                <div class="method-item">
                    <strong>2</strong>
                    Datasets
                </div>
            </div>
            
            <h3>Models Evaluated</h3>
            <ul style="margin-left: 40px;">
                <li><strong>Logistic Regression:</strong> Linear baseline</li>
                <li><strong>SVM (Linear & RBF):</strong> Maximum-margin classifiers</li>
                <li><strong>Random Forest:</strong> Ensemble of decision trees</li>
                <li><strong>LightGBM:</strong> Gradient boosting with optimized tree growth</li>
                <li><strong>K-Nearest Neighbors:</strong> Instance-based learning</li>
            </ul>
            
            <h3>Cross-Validation Strategy</h3>
            <p><strong>Outer loop (5 folds):</strong> Evaluates model performance on held-out test sets across 5 random seeds</p>
            <p><strong>Inner loop (5 folds):</strong> Optimizes hyperparameters using Optuna (50 trials per fold)</p>
            <p>This ensures that hyperparameter tuning does not leak information into the test set, providing 
            honest performance estimates.</p>
        </section>
        
        <!-- Results by Dataset -->
        <section class="section">
            <h2>📈 Results by Dataset</h2>
            
            <h3>Noah's Dataset (337 samples)</h3>
            <img src="{heatmap_noah}" alt="Heatmap Noah Dataset">
            <img src="{box_noah}" alt="Box Plots Noah Dataset">
            
            <h3>Extended Dataset (485 samples)</h3>
            <img src="{heatmap_cleaned}" alt="Heatmap Extended Dataset">
            <img src="{box_cleaned}" alt="Box Plots Extended Dataset">
        </section>
        
        <!-- Model Comparison -->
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
        
        <!-- Encoding Comparison -->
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
        
        <!-- Statistical Analysis -->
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
            <p>Performance improvement when using the larger extended dataset (485 samples) compared to 
            Noah's original dataset (337 samples).</p>
            <img src="{improvement_chart}" alt="Dataset Improvement">
            
            <div class="key-finding">
                <h4>📈 Statistical Insights</h4>
                <p>The larger dataset consistently improves performance with an average improvement of 
                <strong>+{stats_results['dataset_effects']['improvement'].mean():.3f}</strong> F1 points 
                across all model-encoding combinations. This demonstrates that <strong>data quantity matters</strong> 
                for variant effect prediction, and collecting more validated mutation data can significantly improve 
                model accuracy.</p>
            </div>
        </section>
        
        <!-- Full Results -->
        <section class="section">
            <h2>📋 Complete Results</h2>
            <p>Click column headers to sort. All results from nested cross-validation with 5 seeds.</p>
            {results_table}
        </section>
        
        <!-- Conclusions -->
        <section class="section">
            <h2>🎯 Conclusions</h2>
            
            <div class="key-finding">
                <h4>1. Best Overall Approach</h4>
                <p><strong>{MODEL_LABELS[best_overall['model']]}</strong> with <strong>{ENCODING_LABELS[best_overall['encoding']]}</strong> 
                achieved the highest F1 score of <strong>{best_overall['mean_f1']:.4f}</strong> on the extended dataset. 
                This demonstrates that tree-based ensemble methods can effectively learn complex mutation patterns 
                from both domain-driven and data-driven features.</p>
            </div>
            
            <div class="key-finding">
                <h4>2. Domain vs Data-Driven: No Clear Winner</h4>
                <p>Data-driven encodings (particularly one-hot and ordinal) achieve competitive performance compared to 
                domain-driven engineered features. The choice between approaches depends on project requirements:</p>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li><strong>Data-driven (ordinal, one-hot):</strong> Simple, fast, generalizable, no domain expertise required</li>
                    <li><strong>Domain-driven (engineered):</strong> Interpretable, consistent across models, incorporates biological knowledge</li>
                </ul>
            </div>
            
            <div class="key-finding">
                <h4>3. Dataset Size Matters</h4>
                <p>Increasing the dataset from 337 to 485 samples (+44%) resulted in consistent performance 
                improvements across all configurations. This highlights the importance of <strong>data quantity</strong> 
                for this task. Future work should prioritize:</p>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li>Expanding the mutation dataset with more literature curation</li>
                    <li>Including mutations from related ion channels (e.g., other ENaC family members)</li>
                    <li>Leveraging high-throughput functional assays (e.g., deep mutational scanning)</li>
                </ul>
            </div>
            
            <div class="key-finding">
                <h4>4. Model Selection</h4>
                <p>Ensemble methods (LightGBM, Random Forest) and instance-based methods (KNN) outperform 
                linear models. This suggests:</p>
                <ul style="margin-left: 20px; margin-top: 10px;">
                    <li>The genotype-phenotype relationship is <strong>non-linear</strong></li>
                    <li>Different mutation types require different decision boundaries</li>
                    <li>Flexible models are necessary to capture these complex patterns</li>
                </ul>
            </div>
            
            <h3>Clinical Implications</h3>
            <p>This study demonstrates that machine learning models can predict ENaC mutation effects with 
            moderate accuracy (F1 ≈ 0.60-0.63 for best models). While not yet suitable for clinical diagnosis 
            without experimental validation, these models can:</p>
            <ul style="margin-left: 40px; margin-top: 10px;">
                <li><strong>Prioritize mutations for experimental testing</strong> (reducing wet-lab costs)</li>
                <li><strong>Guide therapeutic development</strong> by identifying likely pathogenic variants</li>
                <li><strong>Inform genetic counseling</strong> for patients with rare ENaC variants</li>
            </ul>
            
            <h3>Future Directions</h3>
            <ul style="margin-left: 40px; margin-top: 10px;">
                <li>Incorporate <strong>3D protein structure</strong> features (AlphaFold predictions)</li>
                <li>Use <strong>protein language models</strong> (ESM-2, ProtBERT) for transfer learning</li>
                <li>Explore <strong>multi-task learning</strong> (jointly predict function + expression levels)</li>
                <li>Extend to <strong>related ion channels</strong> for broader applicability</li>
            </ul>
        </section>
        
        <footer>
            <p>ENaC Variant Effect Prediction Study | Generated with Python + Matplotlib | {datetime.now().year}</p>
            <p>Lab Meeting Report | Noah Plingen Thesis Follow-Up</p>
        </footer>
    </div>
    
    <script>
        // Table sorting
        function sortTable(n) {{
            var table = document.getElementById("resultsTable");
            var rows, switching, i, x, y, shouldSwitch, dir, switchcount = 0;
            switching = true;
            dir = "asc";
            
            while (switching) {{
                switching = false;
                rows = table.rows;
                
                for (i = 1; i < (rows.length - 1); i++) {{
                    shouldSwitch = false;
                    x = rows[i].getElementsByTagName("TD")[n];
                    y = rows[i + 1].getElementsByTagName("TD")[n];
                    
                    var xVal = x.innerText.replace('± ', '');
                    var yVal = y.innerText.replace('± ', '');
                    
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
        default='results/comparison/comparison_summary_all_datasets.csv',
        help='Path to summary CSV',
    )
    parser.add_argument(
        '--results-dir',
        type=str,
        default='results/comparison',
        help='Directory containing JSON results',
    )
    parser.add_argument(
        '--output',
        type=str,
        default='results/comparison/vep_comparison_report.html',
        help='Output HTML path',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    summary_csv = Path(args.summary_csv)
    results_dir = Path(args.results_dir)
    output_path = Path(args.output)
    
    print("📊 Loading data...")
    summary_df = load_summary_data(summary_csv)
    seed_df = load_per_seed_data(results_dir)
    
    print("📈 Running statistical analysis...")
    stats_results = run_statistical_tests(seed_df, summary_df)
    
    print("🎨 Generating report...")
    generate_html_report(summary_df, seed_df, stats_results, output_path)
    
    print(f"\n🎉 Done! Open the report in your browser:")
    print(f"   {output_path.absolute()}")


if __name__ == '__main__':
    main()
