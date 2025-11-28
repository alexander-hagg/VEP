# %%
"""
Linear Separability Analysis for VEP Encodings

This script analyzes the linear separability of different encoding methods
without training classification models. It computes various metrics to
quantify how well the encoded data separates classes.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist
from typing import Tuple, Dict

# Add the src directory to the system path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
if src_dir not in sys.path:
    sys.path.append(src_dir)

from data_preprocessing import load_data, data_to_encoded_sequences, one_hot_encode_columns, encode_columns

# %%
def fisher_ratio(X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """
    Calculate Fisher's discriminant ratio for each feature.
    
    Higher values indicate better linear separability.
    
    Parameters:
    - X: Feature matrix (n_samples, n_features)
    - y: Class labels (n_samples,)
    
    Returns:
    - mean_ratio: Mean Fisher ratio across all features
    - max_ratio: Maximum Fisher ratio across all features
    """
    if not isinstance(X, np.ndarray):
        X = np.array(X)
    if not isinstance(y, np.ndarray):
        y = np.array(y)
    
    classes = np.unique(y)
    overall_mean = X.mean(axis=0)
    
    between_class_var = np.zeros(X.shape[1])
    within_class_var = np.zeros(X.shape[1])
    
    for c in classes:
        X_c = X[y == c]
        n_c = len(X_c)
        class_mean = X_c.mean(axis=0)
        
        between_class_var += n_c * (class_mean - overall_mean) ** 2
        within_class_var += ((X_c - class_mean) ** 2).sum(axis=0)
    
    # Avoid division by zero
    within_class_var[within_class_var == 0] = 1e-10
    
    ratios = between_class_var / within_class_var
    return float(np.mean(ratios)), float(np.max(ratios))


# %%
def class_separability_index(X: np.ndarray, y: np.ndarray) -> float:
    """
    Calculate the ratio of between-class to within-class distances.
    
    Values > 1 indicate good separability (centroids further apart than within-class spread).
    
    Parameters:
    - X: Feature matrix (n_samples, n_features)
    - y: Class labels (n_samples,)
    
    Returns:
    - separability_index: Ratio of between-class to within-class distances
    """
    if not isinstance(X, np.ndarray):
        X = np.array(X)
    if not isinstance(y, np.ndarray):
        y = np.array(y)
    
    classes = np.unique(y)
    centroids = np.array([X[y == c].mean(axis=0) for c in classes])
    
    # Between-class: mean pairwise distance between centroids
    if len(centroids) > 1:
        between_class_dist = pdist(centroids).mean()
    else:
        between_class_dist = 0
    
    # Within-class: average distance from points to their centroid
    within_class_dists = []
    for i, c in enumerate(classes):
        dists = np.linalg.norm(X[y == c] - centroids[i], axis=1)
        within_class_dists.extend(dists)
    within_class_dist = np.mean(within_class_dists)
    
    if within_class_dist == 0:
        return float('inf')
    
    return between_class_dist / within_class_dist


# %%
def hopkins_statistic(X: np.ndarray, n_samples: int = 100) -> float:
    """
    Calculate Hopkins statistic for cluster tendency.
    
    Values:
    - ~0.5: Random (no clustering tendency)
    - >0.7: Clustered data
    - <0.3: Uniformly distributed
    
    Parameters:
    - X: Feature matrix (n_samples, n_features)
    - n_samples: Number of samples to use for estimation
    
    Returns:
    - hopkins: Hopkins statistic value
    """
    if not isinstance(X, np.ndarray):
        X = np.array(X)
    
    n, d = X.shape
    sample_size = min(n_samples, n // 2)
    
    if sample_size < 2:
        return 0.5  # Not enough data
    
    # Random sample from data
    random_indices = np.random.choice(n, sample_size, replace=False)
    X_sample = X[random_indices]
    
    # Random points in feature space (within data bounds)
    X_min, X_max = X.min(axis=0), X.max(axis=0)
    # Handle constant features
    X_range = X_max - X_min
    X_range[X_range == 0] = 1
    X_random = np.random.uniform(0, 1, (sample_size, d)) * X_range + X_min
    
    # Nearest neighbor distances
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    u_distances = nn.kneighbors(X_random, return_distance=True)[0][:, 0]
    w_distances = nn.kneighbors(X_sample, return_distance=True)[0][:, 1]  # Skip self
    
    u_sum = u_distances.sum()
    w_sum = w_distances.sum()
    
    if u_sum + w_sum == 0:
        return 0.5
    
    return u_sum / (u_sum + w_sum)


# %%
def lda_explained_variance(X: np.ndarray, y: np.ndarray) -> float:
    """
    Calculate the explained variance ratio from LDA projection.
    
    Higher values indicate better class separation in the LDA-transformed space.
    
    Parameters:
    - X: Feature matrix (n_samples, n_features)
    - y: Class labels (n_samples,)
    
    Returns:
    - explained_variance: Sum of explained variance ratios for first 2 components
    """
    if not isinstance(X, np.ndarray):
        X = np.array(X)
    if not isinstance(y, np.ndarray):
        y = np.array(y)
    
    n_classes = len(np.unique(y))
    n_components = min(2, n_classes - 1, X.shape[1])
    
    if n_components < 1:
        return 0.0
    
    lda = LinearDiscriminantAnalysis(n_components=n_components)
    try:
        lda.fit(X, y)
        return float(sum(lda.explained_variance_ratio_))
    except Exception:
        return 0.0


# %%
def analyze_encoding(X: np.ndarray, y: np.ndarray, encoding_name: str) -> Dict:
    """
    Run all separability analyses on an encoded dataset.
    
    Parameters:
    - X: Feature matrix
    - y: Class labels
    - encoding_name: Name of the encoding method
    
    Returns:
    - results: Dictionary with all metrics
    """
    if not isinstance(X, np.ndarray):
        X = np.array(X)
    if not isinstance(y, np.ndarray):
        y = np.array(y)
    
    # Standardize features for fair comparison
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    fisher_mean, fisher_max = fisher_ratio(X_scaled, y)
    sep_index = class_separability_index(X_scaled, y)
    hopkins = hopkins_statistic(X_scaled)
    lda_var = lda_explained_variance(X_scaled, y)
    
    return {
        'Encoding': encoding_name,
        'Features': X.shape[1],
        'Samples': X.shape[0],
        'Fisher Ratio (Mean)': fisher_mean,
        'Fisher Ratio (Max)': fisher_max,
        'Separability Index': sep_index,
        'Hopkins Statistic': hopkins,
        'LDA Explained Var': lda_var
    }


# %%
def visualize_projections(encodings_data: Dict[str, Tuple[np.ndarray, np.ndarray]], 
                          save_path: str = None):
    """
    Create PCA and LDA projections for each encoding.
    
    Parameters:
    - encodings_data: Dict mapping encoding names to (X, y) tuples
    - save_path: Optional path to save the figure
    """
    n_encodings = len(encodings_data)
    fig, axes = plt.subplots(n_encodings, 2, figsize=(12, 4 * n_encodings))
    
    if n_encodings == 1:
        axes = axes.reshape(1, -1)
    
    class_names = ['loss-of-function', 'no-net-effect', 'gain-of-function']
    colors = ['#d62728', '#2ca02c', '#1f77b4']
    
    for idx, (name, (X, y)) in enumerate(encodings_data.items()):
        if not isinstance(X, np.ndarray):
            X = np.array(X)
        if not isinstance(y, np.ndarray):
            y = np.array(y)
        
        # Standardize
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # PCA
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        ax_pca = axes[idx, 0]
        for c in range(3):
            mask = y == c
            ax_pca.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                          c=colors[c], label=class_names[c], alpha=0.6, s=50)
        ax_pca.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
        ax_pca.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
        ax_pca.set_title(f'{name} - PCA')
        ax_pca.legend(loc='best', fontsize=8)
        ax_pca.grid(True, alpha=0.3)
        
        # LDA
        n_classes = len(np.unique(y))
        n_components = min(2, n_classes - 1)
        lda = LinearDiscriminantAnalysis(n_components=n_components)
        
        try:
            X_lda = lda.fit_transform(X_scaled, y)
            
            ax_lda = axes[idx, 1]
            if n_components == 1:
                # 1D LDA - use histogram or strip plot
                for c in range(3):
                    mask = y == c
                    ax_lda.scatter(X_lda[mask, 0], np.random.normal(c, 0.1, mask.sum()),
                                  c=colors[c], label=class_names[c], alpha=0.6, s=50)
                ax_lda.set_xlabel('LD1')
                ax_lda.set_ylabel('Class (jittered)')
            else:
                for c in range(3):
                    mask = y == c
                    ax_lda.scatter(X_lda[mask, 0], X_lda[mask, 1],
                                  c=colors[c], label=class_names[c], alpha=0.6, s=50)
                ax_lda.set_xlabel('LD1')
                ax_lda.set_ylabel('LD2')
            
            ax_lda.set_title(f'{name} - LDA')
            ax_lda.legend(loc='best', fontsize=8)
            ax_lda.grid(True, alpha=0.3)
        except Exception as e:
            axes[idx, 1].text(0.5, 0.5, f'LDA failed:\n{str(e)}', 
                             ha='center', va='center', transform=axes[idx, 1].transAxes)
            axes[idx, 1].set_title(f'{name} - LDA (Error)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to {save_path}")
    
    plt.show()


# %%
def main():
    """Main function to run the separability analysis."""
    
    # Set random seed
    np.random.seed(42)
    
    # Get the project root directory (parent of experiments/)
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    
    # Load data
    print("Loading data...")
    mutant_csv_file_path = os.path.join(project_root, 'data', 'mutant_data.csv')
    imported_data = load_data(mutant_csv_file_path)
    
    wildtype_file_path = os.path.join(project_root, 'data', 'wildtype_sequences.json')
    wildtype_sequences = pd.read_json(wildtype_file_path)
    
    # Prepare datasets
    data_alpha = imported_data[(imported_data['ENaC subunit'] == 'alpha')].copy()
    single_point_mutants_data = imported_data.drop_duplicates(subset='OID', keep=False)
    sp_data_alpha = single_point_mutants_data[single_point_mutants_data['ENaC subunit'] == 'alpha'].copy()
    
    label_encoder = LabelEncoder()
    columns_to_encode = ['Species', 'Initial AA', 'New AA']
    
    # Prepare encodings
    print("Preparing encodings...")
    encodings_data = {}
    
    # 1. Ordinal Encoding
    y_ordinal = label_encoder.fit_transform(sp_data_alpha['Effect'])
    encoded_df = encode_columns(sp_data_alpha, columns_to_encode)
    X_ordinal = encoded_df[['AA position'] + columns_to_encode].values
    encodings_data['Ordinal'] = (X_ordinal, y_ordinal)
    
    # 2. One-Hot Encoding
    y_onehot = label_encoder.fit_transform(sp_data_alpha['Effect'])
    encoded_df, new_columns_headers = one_hot_encode_columns(sp_data_alpha, columns_to_encode)
    features_to_use = ['AA position'] + new_columns_headers
    X_onehot = encoded_df[features_to_use].values
    encodings_data['One-Hot'] = (X_onehot, y_onehot)
    
    # 3. Full Sequence Encoding
    X_seq, y_seq = data_to_encoded_sequences(data_alpha, wildtype_sequences)
    X_seq = X_seq.values
    y_seq = y_seq.values
    encodings_data['Full Sequence'] = (X_seq, y_seq)
    
    # Analyze each encoding
    print("\nAnalyzing linear separability...\n")
    results = []
    for name, (X, y) in encodings_data.items():
        print(f"  Processing {name} encoding...")
        result = analyze_encoding(X, y, name)
        results.append(result)
    
    # Create results table
    results_df = pd.DataFrame(results)
    results_df = results_df.set_index('Encoding')
    
    print("\n" + "="*80)
    print("LINEAR SEPARABILITY ANALYSIS RESULTS")
    print("="*80)
    print(results_df.to_string())
    print("="*80)
    
    # Interpretation
    print("\nINTERPRETATION:")
    print("-" * 40)
    print("• Fisher Ratio: Higher = better class separation (>1 is good)")
    print("• Separability Index: >1 means centroids further apart than within-class spread")
    print("• Hopkins Statistic: >0.7 indicates clustered data, ~0.5 is random")
    print("• LDA Explained Var: Higher = more variance explained by class differences")
    print("-" * 40)
    
    # Save results
    experiments_dir = os.path.dirname(__file__)
    results_path = os.path.join(experiments_dir, 'separability_results.csv')
    results_df.to_csv(results_path)
    print(f"\nResults saved to {results_path}")
    
    # Visualize
    print("\nGenerating visualizations...")
    fig_path = os.path.join(experiments_dir, 'separability_projections.png')
    visualize_projections(encodings_data, save_path=fig_path)
    
    return results_df


# %%
if __name__ == "__main__":
    results = main()
