# %%
"""
Model Comparison Experiment

This script compares multiple classification models for predicting ENaC mutation effects.
Scaling is applied selectively based on empirical results:
- Neural Network: SCALED (benefits significantly from normalization)
- All other models: UNSCALED (no benefit or negative impact from scaling)

Models compared:
1. Logistic Regression
2. Linear Regression (RidgeClassifier)
3. SVM with RBF kernel
4. SVM with Linear kernel
5. Neural Network (VEPNet)

All models are evaluated using 10-fold stratified cross-validation
across three encoding methods: Ordinal, One-Hot, and Full Sequence.
"""

import os
import sys
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import RidgeClassifier
from typing import List, Dict, Any, Callable

# Add the src directory to the system path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
if src_dir not in sys.path:
    sys.path.append(src_dir)

from regression_model import train_regression_model
from svm_model import train_svm_model
from nn_model import train_vepnet_model
from data_preprocessing import load_data, data_to_encoded_sequences, one_hot_encode_columns, encode_columns


# %%
def train_linear_svm_model(X_train, y_train, 
                           C: float = 1.0, 
                           max_iter: int = 10000,
                           random_state: int = None) -> SVC:
    """
    Train an SVM model with a linear kernel.

    Parameters:
    - X_train: Training features.
    - y_train: Training labels.
    - C: Regularization parameter. Defaults to 1.0.
    - max_iter: Maximum number of iterations. Defaults to 10000.
    - random_state: Random seed for reproducibility.

    Returns:
    - SVC: The trained linear SVM model.
    """
    if isinstance(X_train, pd.DataFrame):
        X_train = X_train.values
    if isinstance(X_train, torch.Tensor):
        X_train = X_train.numpy()
    if isinstance(y_train, pd.Series):
        y_train = y_train.values
    if isinstance(y_train, torch.Tensor):
        y_train = y_train.numpy()

    model = SVC(kernel='linear', C=C, max_iter=max_iter, random_state=random_state)
    model.fit(X_train, y_train)
    
    return model


# %%
def train_linear_regression_model(X_train, y_train,
                                   alpha: float = 1.0,
                                   random_state: int = None) -> RidgeClassifier:
    """
    Train a linear regression classifier using RidgeClassifier.

    Parameters:
    - X_train: Training features.
    - y_train: Training labels.
    - alpha: Regularization strength. Defaults to 1.0.
    - random_state: Random seed for reproducibility.

    Returns:
    - RidgeClassifier: The trained classifier.
    """
    if isinstance(X_train, pd.DataFrame):
        X_train = X_train.values
    if isinstance(X_train, torch.Tensor):
        X_train = X_train.numpy()
    if isinstance(y_train, pd.Series):
        y_train = y_train.values
    if isinstance(y_train, torch.Tensor):
        y_train = y_train.numpy()

    model = RidgeClassifier(alpha=alpha, random_state=random_state)
    model.fit(X_train, y_train)
    
    return model


# %%
def train_and_evaluate(model_name: str, 
                       train_func: Callable, 
                       X_train, y_train, 
                       X_test, y_test, 
                       **hyperparameters) -> tuple:
    """
    Train and evaluate a model.

    Parameters:
    - model_name: The name of the model.
    - train_func: The function to train the model.
    - X_train: Training features.
    - y_train: Training labels.
    - X_test: Test features.
    - y_test: Test labels.
    - hyperparameters: Additional arguments for the training function.

    Returns:
    - tuple: (model_name, precision, recall, f1)
    """
    model = train_func(X_train, y_train, **hyperparameters)

    if isinstance(y_test, torch.Tensor):
        y_test = y_test.numpy()
    elif isinstance(y_test, pd.Series):
        y_test = y_test.values
    elif not isinstance(y_test, np.ndarray):
        y_test = np.array(y_test)
    
    if isinstance(model, torch.nn.Module):
        model.eval()
        with torch.no_grad():
            if isinstance(X_test, np.ndarray):
                X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
            elif isinstance(X_test, pd.DataFrame):
                X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
            else:
                X_test_tensor = X_test
            outputs = model(X_test_tensor)
            _, y_pred = torch.max(outputs, 1)
            y_pred = y_pred.numpy()
    else:
        y_pred = model.predict(X_test)
    
    precision = precision_score(y_test, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    
    return (model_name, precision, recall, f1)


# %%
def encode_train_evaluate(encoding_type: str, 
                          X: pd.DataFrame, 
                          y: np.ndarray, 
                          kf: StratifiedKFold,
                          model_configs: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """
    Run cross-validation for all models on a given encoding.
    
    Scaling is applied ONLY for Neural Network (as determined empirically).

    Parameters:
    - encoding_type: The type of encoding used.
    - X: The feature set.
    - y: The labels.
    - kf: StratifiedKFold cross-validator.
    - model_configs: Dictionary of model configurations.

    Returns:
    - tuple: (results_long_df, results_df)
    """
    results: List[tuple] = []
    
    for fold_idx, (train_index, test_index) in enumerate(kf.split(X, y)):
        # Split data
        if isinstance(X, pd.DataFrame):
            X_train, X_test = X.iloc[train_index].values, X.iloc[test_index].values
        else:
            X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        # Prepare scaled versions for Neural Network
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        for model_name, config in model_configs.items():
            train_func = config['train_func']
            hyperparams = config['hyperparams']
            use_scaling = config.get('use_scaling', False)
            
            # Select scaled or unscaled data
            if use_scaling:
                X_tr, X_te = X_train_scaled, X_test_scaled
            else:
                X_tr, X_te = X_train, X_test
            
            result = train_and_evaluate(model_name, train_func, 
                                        X_tr, y_train, X_te, y_test, 
                                        **hyperparams)
            results.append(result)
    
    results_df = pd.DataFrame(results, columns=['Model', 'Precision', 'Recall', 'F1'])
    
    # Reshape DataFrame to long format for plotting
    results_long_df = pd.melt(results_df, id_vars=['Model'], 
                              value_vars=['Precision', 'Recall', 'F1'],
                              var_name='Metric', value_name='Score')
    
    results_long_df['Encoding'] = encoding_type
    
    return results_long_df, results_df


# %%
def run_experiment():
    """Main function to run the model comparison experiment."""
    
    # Set random seeds for reproducibility
    random_state = 42
    torch.manual_seed(random_state)
    random.seed(random_state)
    np.random.seed(random_state)
    
    # Get project root
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    
    # Load data
    print("="*80)
    print("MODEL COMPARISON EXPERIMENT")
    print("="*80)
    print("\nScaling strategy: Neural Network SCALED, all others UNSCALED")
    print("\nLoading data...")
    
    mutant_csv_file_path = os.path.join(project_root, 'data', 'mutant_data.csv')
    imported_data = load_data(mutant_csv_file_path)
    
    wildtype_file_path = os.path.join(project_root, 'data', 'wildtype_sequences.json')
    wildtype_sequences = pd.read_json(wildtype_file_path)
    
    # Prepare datasets
    data_alpha = imported_data[(imported_data['ENaC subunit'] == 'alpha')].copy()
    single_point_mutants_data = imported_data.drop_duplicates(subset='OID', keep=False)
    sp_data_alpha = single_point_mutants_data[single_point_mutants_data['ENaC subunit'] == 'alpha'].copy()
    
    # Cross-validation setup
    k = 10
    kf = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    
    label_encoder = LabelEncoder()
    columns_to_encode = ['Species', 'Initial AA', 'New AA']
    
    print(f"Single point mutations (alpha): {len(sp_data_alpha)}")
    print(f"Grouped mutations (alpha): {len(data_alpha.groupby('OID'))}")
    print(f"Cross-validation folds: {k}")
    
    # Define model configurations
    # use_scaling=True ONLY for Neural Network
    model_configs_ordinal = {
        'Logistic Regression': {
            'train_func': train_regression_model,
            'hyperparams': {'C': 100, 'penalty': 'l2', 'solver': 'newton-cg', 'max_iter': 10000},
            'use_scaling': False
        },
        'Linear Regression': {
            'train_func': train_linear_regression_model,
            'hyperparams': {'alpha': 1.0},
            'use_scaling': False
        },
        'SVM (RBF)': {
            'train_func': train_svm_model,
            'hyperparams': {'C': 10, 'gamma': 'auto', 'kernel': 'rbf', 'max_iter': 10000},
            'use_scaling': False
        },
        'SVM (Linear)': {
            'train_func': train_linear_svm_model,
            'hyperparams': {'C': 1.0, 'max_iter': 10000},
            'use_scaling': False
        },
        'Neural Network': {
            'train_func': train_vepnet_model,
            'hyperparams': {'learning_rate': 0.0001, 'epochs': 100, 'batch_size': 64},
            'use_scaling': True  # Only NN uses scaling
        }
    }
    
    model_configs_onehot = {
        'Logistic Regression': {
            'train_func': train_regression_model,
            'hyperparams': {'C': 1, 'penalty': 'l2', 'solver': 'newton-cg', 'max_iter': 10000},
            'use_scaling': False
        },
        'Linear Regression': {
            'train_func': train_linear_regression_model,
            'hyperparams': {'alpha': 1.0},
            'use_scaling': False
        },
        'SVM (RBF)': {
            'train_func': train_svm_model,
            'hyperparams': {'C': 100, 'gamma': 'auto', 'kernel': 'rbf', 'max_iter': 10000},
            'use_scaling': False
        },
        'SVM (Linear)': {
            'train_func': train_linear_svm_model,
            'hyperparams': {'C': 1.0, 'max_iter': 10000},
            'use_scaling': False
        },
        'Neural Network': {
            'train_func': train_vepnet_model,
            'hyperparams': {'learning_rate': 0.001, 'epochs': 200, 'batch_size': 64},
            'use_scaling': True
        }
    }
    
    model_configs_sequence = {
        'Logistic Regression': {
            'train_func': train_regression_model,
            'hyperparams': {'C': 0.01, 'penalty': 'l2', 'solver': 'newton-cg', 'max_iter': 10000},
            'use_scaling': False
        },
        'Linear Regression': {
            'train_func': train_linear_regression_model,
            'hyperparams': {'alpha': 1.0},
            'use_scaling': False
        },
        'SVM (RBF)': {
            'train_func': train_svm_model,
            'hyperparams': {'C': 100, 'gamma': 'auto', 'kernel': 'rbf', 'max_iter': 10000},
            'use_scaling': False
        },
        'SVM (Linear)': {
            'train_func': train_linear_svm_model,
            'hyperparams': {'C': 0.1, 'max_iter': 10000},
            'use_scaling': False
        },
        'Neural Network': {
            'train_func': train_vepnet_model,
            'hyperparams': {'learning_rate': 0.0001, 'epochs': 200, 'batch_size': 32},
            'use_scaling': True
        }
    }
    
    all_results_long = []
    all_results_summary = {}
    
    # ==================== ORDINAL ENCODING ====================
    print("\n" + "-"*40)
    print("Processing: ORDINAL ENCODING")
    print("-"*40)
    
    y_ordinal = label_encoder.fit_transform(sp_data_alpha['Effect'])
    encoded_df = encode_columns(sp_data_alpha, columns_to_encode)
    X_ordinal = encoded_df[['AA position'] + columns_to_encode]
    
    results_long, results_df = encode_train_evaluate(
        'Ordinal', X_ordinal, y_ordinal, kf, model_configs_ordinal
    )
    all_results_long.append(results_long)
    all_results_summary['Ordinal'] = results_df.groupby('Model').agg(['mean', 'std'])
    
    print("\nOrdinal Encoding Results (Mean ± Std):")
    print(all_results_summary['Ordinal'].round(3))
    
    # ==================== ONE-HOT ENCODING ====================
    print("\n" + "-"*40)
    print("Processing: ONE-HOT ENCODING")
    print("-"*40)
    
    y_onehot = label_encoder.fit_transform(sp_data_alpha['Effect'])
    encoded_df, new_columns_headers = one_hot_encode_columns(sp_data_alpha, columns_to_encode)
    features_to_use = ['AA position'] + new_columns_headers
    X_onehot = encoded_df[features_to_use]
    
    results_long, results_df = encode_train_evaluate(
        'One-Hot', X_onehot, y_onehot, kf, model_configs_onehot
    )
    all_results_long.append(results_long)
    all_results_summary['One-Hot'] = results_df.groupby('Model').agg(['mean', 'std'])
    
    print("\nOne-Hot Encoding Results (Mean ± Std):")
    print(all_results_summary['One-Hot'].round(3))
    
    # ==================== FULL SEQUENCE ENCODING ====================
    print("\n" + "-"*40)
    print("Processing: FULL SEQUENCE ENCODING")
    print("-"*40)
    
    X_seq, y_seq = data_to_encoded_sequences(data_alpha, wildtype_sequences)
    y_seq = y_seq.values
    
    results_long, results_df = encode_train_evaluate(
        'Full Sequence', X_seq, y_seq, kf, model_configs_sequence
    )
    all_results_long.append(results_long)
    all_results_summary['Full Sequence'] = results_df.groupby('Model').agg(['mean', 'std'])
    
    print("\nFull Sequence Encoding Results (Mean ± Std):")
    print(all_results_summary['Full Sequence'].round(3))
    
    # Combine all results
    combined_results_long = pd.concat(all_results_long, ignore_index=True)
    
    # ==================== VISUALIZATION ====================
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    
    sns.set_style("whitegrid")
    encodings = ['Ordinal', 'One-Hot', 'Full Sequence']
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, encoding in enumerate(encodings):
        ax = axes[idx]
        data = combined_results_long[combined_results_long['Encoding'] == encoding]
        
        sns.boxplot(x='Model', y='Score', hue='Metric', data=data, 
                   palette='Set2', ax=ax)
        
        ax.set_title(f'{encoding} Encoding', fontsize=12, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('Score' if idx == 0 else '')
        ax.tick_params(axis='x', rotation=45)
        ax.set_ylim(0, 1)
        
        if idx < 2:
            ax.get_legend().remove()
        else:
            ax.legend(title='Metric', bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    
    # Save figure
    experiments_dir = os.path.dirname(__file__)
    fig_path = os.path.join(experiments_dir, 'model_comparison.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"\nFigure saved to: {fig_path}")
    plt.show()
    
    # ==================== SUMMARY TABLE ====================
    print("\n" + "="*80)
    print("SUMMARY: F1 SCORES BY MODEL AND ENCODING")
    print("="*80)
    
    summary_data = []
    for encoding in encodings:
        encoding_data = combined_results_long[
            (combined_results_long['Encoding'] == encoding) & 
            (combined_results_long['Metric'] == 'F1')
        ]
        for model in encoding_data['Model'].unique():
            model_scores = encoding_data[encoding_data['Model'] == model]['Score']
            summary_data.append({
                'Model': model,
                'Encoding': encoding,
                'F1 Mean': model_scores.mean(),
                'F1 Std': model_scores.std()
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_pivot = summary_df.pivot(index='Model', columns='Encoding', values='F1 Mean')
    summary_pivot = summary_pivot[encodings]
    
    print("\nF1 Scores (Mean):")
    print(summary_pivot.round(3).to_string())
    
    # Save results
    results_path = os.path.join(experiments_dir, 'model_comparison_results.csv')
    combined_results_long.to_csv(results_path, index=False)
    print(f"\nDetailed results saved to: {results_path}")
    
    summary_path = os.path.join(experiments_dir, 'model_comparison_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"Summary saved to: {summary_path}")
    
    # ==================== KEY FINDINGS ====================
    print("\n" + "="*80)
    print("KEY FINDINGS")
    print("="*80)
    
    # Find best model for each encoding
    for encoding in encodings:
        encoding_summary = summary_df[summary_df['Encoding'] == encoding]
        best_idx = encoding_summary['F1 Mean'].idxmax()
        best_model = encoding_summary.loc[best_idx]
        print(f"\n{encoding}: Best = {best_model['Model']} (F1 = {best_model['F1 Mean']:.3f} ± {best_model['F1 Std']:.3f})")
    
    # Compare Linear vs RBF SVM
    print("\n" + "-"*40)
    print("Linear SVM vs RBF SVM Comparison:")
    print("-"*40)
    
    for encoding in encodings:
        linear_f1 = summary_df[(summary_df['Encoding'] == encoding) & 
                               (summary_df['Model'] == 'SVM (Linear)')]['F1 Mean'].values[0]
        rbf_f1 = summary_df[(summary_df['Encoding'] == encoding) & 
                            (summary_df['Model'] == 'SVM (RBF)')]['F1 Mean'].values[0]
        diff = rbf_f1 - linear_f1
        print(f"{encoding}: RBF={rbf_f1:.3f}, Linear={linear_f1:.3f}, Δ={diff:+.3f}")
    
    # Overall best
    print("\n" + "-"*40)
    print("Overall Best Model:")
    print("-"*40)
    best_overall_idx = summary_df['F1 Mean'].idxmax()
    best_overall = summary_df.loc[best_overall_idx]
    print(f"{best_overall['Model']} with {best_overall['Encoding']} encoding")
    print(f"F1 = {best_overall['F1 Mean']:.3f} ± {best_overall['F1 Std']:.3f}")
    
    return combined_results_long, summary_df


# %%
if __name__ == "__main__":
    results, summary = run_experiment()
