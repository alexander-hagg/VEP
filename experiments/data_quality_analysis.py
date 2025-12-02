# %%
"""
Data Quality Analysis for VEP Hyperparameter Optimization

This script analyzes the data quality across all three encodings:
1. Near-duplicate detection and visualization
2. 2D UMAP visualization of labeled data

This helps understand potential issues with GP and other models.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import pairwise_distances
from scipy.spatial.distance import pdist, squareform
import umap

# Add the src directory to the system path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
if src_dir not in sys.path:
    sys.path.append(src_dir)

from data_preprocessing import load_data, data_to_encoded_sequences, one_hot_encode_columns, encode_columns


# %%
# =============================================================================
# LOAD AND PREPARE DATA
# =============================================================================

def load_all_encodings():
    """Load data and create all three encodings."""
    
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    
    # Load data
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
    
    encodings = {}
    
    # Ordinal Encoding
    y_ordinal = label_encoder.fit_transform(sp_data_alpha['Effect'])
    # Store canonical label names from first fit (strings, not encoded integers)
    canonical_label_names = label_encoder.classes_.copy()
    
    encoded_df = encode_columns(sp_data_alpha, columns_to_encode)
    X_ordinal = encoded_df[['AA position'] + columns_to_encode].values
    encodings['Ordinal'] = {
        'X': X_ordinal,
        'y': y_ordinal,
        'n_features': X_ordinal.shape[1],
        'n_samples': X_ordinal.shape[0],
        'label_names': canonical_label_names
    }
    
    # One-Hot Encoding
    y_onehot = label_encoder.fit_transform(sp_data_alpha['Effect'])
    encoded_df, new_columns_headers = one_hot_encode_columns(sp_data_alpha, columns_to_encode)
    features_to_use = ['AA position'] + new_columns_headers
    X_onehot = encoded_df[features_to_use].values
    encodings['One-Hot'] = {
        'X': X_onehot,
        'y': y_onehot,
        'n_features': X_onehot.shape[1],
        'n_samples': X_onehot.shape[0],
        'label_names': canonical_label_names
    }
    
    # Full Sequence Encoding
    # Note: data_to_encoded_sequences returns y_seq already encoded as integers,
    # so we use label_encoder.transform() not fit_transform() to maintain consistent label mapping
    X_seq, y_seq = data_to_encoded_sequences(data_alpha, wildtype_sequences)
    # y_seq is already int-encoded, use values directly
    y_seq_encoded = y_seq.values if hasattr(y_seq, 'values') else y_seq
    encodings['Full Sequence'] = {
        'X': X_seq,
        'y': y_seq_encoded,
        'n_features': X_seq.shape[1],
        'n_samples': X_seq.shape[0],
        'label_names': canonical_label_names  # Use same label names as other encodings
    }
    
    return encodings


# %%
# =============================================================================
# NEAR-DUPLICATE ANALYSIS
# =============================================================================

def find_near_duplicates(X, threshold_percentile=1):
    """
    Find near-duplicate pairs in the data.
    
    Parameters:
    - X: Feature matrix
    - threshold_percentile: Consider pairs with distance below this percentile as near-duplicates
    
    Returns:
    - distances: All pairwise distances (condensed form)
    - near_dup_pairs: List of (i, j, distance) tuples for near-duplicates
    - threshold: The distance threshold used
    """
    # Scale data first
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Compute pairwise distances
    distances = pdist(X_scaled, metric='euclidean')
    
    # Find threshold
    threshold = np.percentile(distances, threshold_percentile)
    
    # Find near-duplicate pairs
    n = X.shape[0]
    near_dup_pairs = []
    
    dist_matrix = squareform(distances)
    for i in range(n):
        for j in range(i+1, n):
            if dist_matrix[i, j] <= threshold:
                near_dup_pairs.append((i, j, dist_matrix[i, j]))
    
    return distances, near_dup_pairs, threshold, dist_matrix


def analyze_label_conflicts(near_dup_pairs, y):
    """Check if near-duplicate pairs have conflicting labels."""
    conflicts = []
    for i, j, dist in near_dup_pairs:
        if y[i] != y[j]:
            conflicts.append((i, j, dist, y[i], y[j]))
    return conflicts


# %%
# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_distance_distribution(encodings, output_dir):
    """Plot distance distributions for all encodings."""
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, (name, data) in enumerate(encodings.items()):
        ax = axes[idx]
        
        # Scale and compute distances
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(data['X'])
        distances = pdist(X_scaled, metric='euclidean')
        
        # Plot histogram
        ax.hist(distances, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        
        # Mark percentiles
        p1 = np.percentile(distances, 1)
        p5 = np.percentile(distances, 5)
        median = np.median(distances)
        
        ax.axvline(p1, color='red', linestyle='--', linewidth=2, label=f'1st percentile: {p1:.2f}')
        ax.axvline(p5, color='orange', linestyle='--', linewidth=2, label=f'5th percentile: {p5:.2f}')
        ax.axvline(median, color='green', linestyle='-', linewidth=2, label=f'Median: {median:.2f}')
        
        ax.set_xlabel('Euclidean Distance (scaled)', fontsize=12)
        ax.set_ylabel('Frequency' if idx == 0 else '', fontsize=12)
        ax.set_title(f'{name} Encoding\n({data["n_features"]} features, {data["n_samples"]} samples)', 
                     fontsize=12, fontweight='bold')
        ax.legend(loc='upper right', fontsize=9)
        
        # Add statistics text
        stats_text = f'Min: {distances.min():.2f}\nMax: {distances.max():.2f}\nStd: {distances.std():.2f}'
        ax.text(0.95, 0.65, stats_text, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'distance_distributions.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"Distance distribution plot saved to: {fig_path}")
    plt.show()


def plot_near_duplicate_heatmap(encodings, output_dir, threshold_percentile=5):
    """Plot heatmaps showing near-duplicate regions."""
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    for idx, (name, data) in enumerate(encodings.items()):
        ax = axes[idx]
        
        distances, near_dup_pairs, threshold, dist_matrix = find_near_duplicates(
            data['X'], threshold_percentile=threshold_percentile
        )
        
        # Create binary matrix for near-duplicates
        n = data['X'].shape[0]
        near_dup_matrix = (dist_matrix <= threshold).astype(float)
        np.fill_diagonal(near_dup_matrix, np.nan)  # Exclude self-comparisons
        
        # Sort by label for better visualization
        sort_idx = np.argsort(data['y'])
        near_dup_matrix_sorted = near_dup_matrix[sort_idx][:, sort_idx]
        y_sorted = data['y'][sort_idx]
        
        # Plot
        im = ax.imshow(near_dup_matrix_sorted, cmap='Reds', aspect='auto')
        
        # Add class boundaries
        class_counts = np.bincount(data['y'])
        boundaries = np.cumsum(class_counts)[:-1]
        for b in boundaries:
            ax.axhline(b - 0.5, color='blue', linewidth=1, linestyle='--')
            ax.axvline(b - 0.5, color='blue', linewidth=1, linestyle='--')
        
        # Analyze label conflicts
        conflicts = analyze_label_conflicts(near_dup_pairs, data['y'])
        
        ax.set_title(f'{name} Encoding\n{len(near_dup_pairs)} near-dup pairs, {len(conflicts)} with label conflicts', 
                     fontsize=11, fontweight='bold')
        ax.set_xlabel('Sample Index (sorted by class)', fontsize=10)
        ax.set_ylabel('Sample Index (sorted by class)' if idx == 0 else '', fontsize=10)
        
        # Add class labels on the side
        label_names = [str(ln) for ln in data['label_names']]  # Ensure strings
        cumsum = 0
        for i in range(len(class_counts)):
            mid = cumsum + class_counts[i] / 2
            label_text = label_names[i][:4] if i < len(label_names) else f'C{i}'
            ax.text(-n*0.08, mid, label_text, fontsize=8, ha='right', va='center', fontweight='bold')
            cumsum += class_counts[i]
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'near_duplicate_heatmaps.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"Near-duplicate heatmap saved to: {fig_path}")
    plt.show()
    
    return


def plot_umap_visualizations(encodings, output_dir):
    """Create 2D UMAP visualizations for all encodings."""
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Color map for classes
    colors = ['#e41a1c', '#377eb8', '#4daf4a']  # Red, Blue, Green
    
    for idx, (name, data) in enumerate(encodings.items()):
        ax = axes[idx]
        
        # Scale data
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(data['X'])
        
        # Fit UMAP
        print(f"Computing UMAP for {name}...")
        reducer = umap.UMAP(
            n_neighbors=15,
            min_dist=0.1,
            n_components=2,
            metric='euclidean',
            random_state=42
        )
        X_umap = reducer.fit_transform(X_scaled)
        
        # Plot each class
        label_names = data['label_names']
        for class_idx, class_name in enumerate(label_names):
            mask = data['y'] == class_idx
            ax.scatter(
                X_umap[mask, 0], X_umap[mask, 1],
                c=colors[class_idx],
                label=class_name,
                alpha=0.7,
                s=50,
                edgecolors='white',
                linewidth=0.5
            )
        
        ax.set_xlabel('UMAP 1', fontsize=12)
        ax.set_ylabel('UMAP 2' if idx == 0 else '', fontsize=12)
        ax.set_title(f'{name} Encoding\n({data["n_features"]} features, {data["n_samples"]} samples)', 
                     fontsize=12, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        
        # Add grid
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'umap_visualizations.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"UMAP visualization saved to: {fig_path}")
    plt.show()


def plot_combined_analysis(encodings, output_dir):
    """Create a combined visualization with distance histogram, near-dup matrix, and UMAP."""
    
    fig = plt.figure(figsize=(20, 18))
    
    colors = ['#e41a1c', '#377eb8', '#4daf4a']  # Red, Blue, Green
    
    for enc_idx, (name, data) in enumerate(encodings.items()):
        # Scale data
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(data['X'])
        
        # === Row 1: Distance Distribution ===
        ax1 = fig.add_subplot(3, 3, enc_idx + 1)
        
        distances = pdist(X_scaled, metric='euclidean')
        ax1.hist(distances, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
        
        p1 = np.percentile(distances, 1)
        p5 = np.percentile(distances, 5)
        ax1.axvline(p1, color='red', linestyle='--', linewidth=2, label=f'1%: {p1:.2f}')
        ax1.axvline(p5, color='orange', linestyle='--', linewidth=2, label=f'5%: {p5:.2f}')
        
        ax1.set_xlabel('Euclidean Distance (scaled)')
        ax1.set_ylabel('Frequency' if enc_idx == 0 else '')
        ax1.set_title(f'{name}\n({data["n_features"]} feat, {data["n_samples"]} samples)', fontweight='bold')
        ax1.legend(fontsize=8)
        
        # === Row 2: Near-Duplicate Heatmap ===
        ax2 = fig.add_subplot(3, 3, enc_idx + 4)
        
        distances_full, near_dup_pairs, threshold, dist_matrix = find_near_duplicates(
            data['X'], threshold_percentile=5
        )
        
        n = data['X'].shape[0]
        near_dup_matrix = (dist_matrix <= threshold).astype(float)
        np.fill_diagonal(near_dup_matrix, np.nan)
        
        sort_idx = np.argsort(data['y'])
        near_dup_matrix_sorted = near_dup_matrix[sort_idx][:, sort_idx]
        
        ax2.imshow(near_dup_matrix_sorted, cmap='Reds', aspect='auto')
        
        class_counts = np.bincount(data['y'])
        boundaries = np.cumsum(class_counts)[:-1]
        for b in boundaries:
            ax2.axhline(b - 0.5, color='blue', linewidth=1, linestyle='--')
            ax2.axvline(b - 0.5, color='blue', linewidth=1, linestyle='--')
        
        conflicts = analyze_label_conflicts(near_dup_pairs, data['y'])
        ax2.set_title(f'{len(near_dup_pairs)} near-dup pairs\n{len(conflicts)} label conflicts', fontsize=10)
        ax2.set_xlabel('Sample (sorted by class)')
        ax2.set_ylabel('Sample' if enc_idx == 0 else '')
        
        # === Row 3: UMAP ===
        ax3 = fig.add_subplot(3, 3, enc_idx + 7)
        
        print(f"Computing UMAP for {name}...")
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2, random_state=42)
        X_umap = reducer.fit_transform(X_scaled)
        
        for class_idx, class_name in enumerate(data['label_names']):
            mask = data['y'] == class_idx
            ax3.scatter(X_umap[mask, 0], X_umap[mask, 1], c=colors[class_idx],
                       label=class_name, alpha=0.7, s=50, edgecolors='white', linewidth=0.5)
        
        ax3.set_xlabel('UMAP 1')
        ax3.set_ylabel('UMAP 2' if enc_idx == 0 else '')
        ax3.legend(fontsize=9)
        ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'data_quality_combined.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"Combined analysis saved to: {fig_path}")
    plt.show()


def print_near_duplicate_report(encodings):
    """Print a detailed report of near-duplicates."""
    
    print("\n" + "="*80)
    print("NEAR-DUPLICATE ANALYSIS REPORT")
    print("="*80)
    
    for name, data in encodings.items():
        print(f"\n{'='*40}")
        print(f"{name} Encoding")
        print(f"{'='*40}")
        print(f"Features: {data['n_features']}, Samples: {data['n_samples']}")
        
        distances, near_dup_pairs, threshold, dist_matrix = find_near_duplicates(
            data['X'], threshold_percentile=5
        )
        
        print(f"\nDistance Statistics (scaled):")
        print(f"  Min: {distances.min():.4f}")
        print(f"  Max: {distances.max():.4f}")
        print(f"  Mean: {distances.mean():.4f}")
        print(f"  Median: {np.median(distances):.4f}")
        print(f"  1st percentile: {np.percentile(distances, 1):.4f}")
        print(f"  5th percentile: {threshold:.4f}")
        
        # Check for exact duplicates
        exact_dups = [(i, j, d) for i, j, d in near_dup_pairs if d < 1e-6]
        print(f"\nExact duplicates (distance < 1e-6): {len(exact_dups)}")
        
        print(f"Near-duplicates (within 5th percentile): {len(near_dup_pairs)}")
        
        # Check label conflicts
        conflicts = analyze_label_conflicts(near_dup_pairs, data['y'])
        print(f"Near-duplicates with different labels: {len(conflicts)}")
        
        if conflicts:
            print(f"\n  Sample conflicts (showing first 5):")
            for i, j, dist, y_i, y_j in conflicts[:5]:
                label_i = data['label_names'][y_i]
                label_j = data['label_names'][y_j]
                print(f"    Samples {i} ({label_i}) and {j} ({label_j}): distance = {dist:.4f}")


# %%
# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Load data
    print("Loading data and creating encodings...")
    encodings = load_all_encodings()
    
    # Output directory
    output_dir = os.path.dirname(__file__)
    
    # Print report
    print_near_duplicate_report(encodings)
    
    # Create visualizations
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    
    # Individual plots
    plot_distance_distribution(encodings, output_dir)
    plot_near_duplicate_heatmap(encodings, output_dir)
    plot_umap_visualizations(encodings, output_dir)
    
    # Combined plot
    plot_combined_analysis(encodings, output_dir)
    
    print("\nAnalysis complete!")
