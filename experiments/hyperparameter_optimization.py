# %%
"""
Hyperparameter Optimization Experiment

This script performs Bayesian optimization for hyperparameter tuning across all models
and encodings using Optuna.

Models optimized:
1. Logistic Regression
2. Linear Regression (RidgeClassifier)
3. SVM with RBF kernel
4. SVM with Linear kernel
5. Neural Network (VEPNet) - including architecture tuning

Optimization:
- Method: Bayesian Optimization (TPE sampler via Optuna)
- Validation: 10-fold Stratified Cross-Validation
- Metric: F1 macro score

Outputs:
- Best hyperparameters per model per encoding (JSON)
- Comparison plots (current vs optimized)
- Summary report
"""

import os
import sys
import json
import random
import warnings
from datetime import datetime
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, make_scorer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, RidgeClassifier

# Suppress warnings during optimization
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Add the src directory to the system path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src'))
if src_dir not in sys.path:
    sys.path.append(src_dir)

from data_preprocessing import load_data, data_to_encoded_sequences, one_hot_encode_columns, encode_columns


# %%
# =============================================================================
# NEURAL NETWORK WITH CONFIGURABLE ARCHITECTURE
# =============================================================================

class ConfigurableVEPNet(nn.Module):
    """Neural network with configurable architecture for hyperparameter optimization."""
    
    def __init__(self, input_size: int, hidden_layers: list, dropout_rate: float = 0.0, 
                 num_classes: int = 3, activation: str = 'relu'):
        """
        Parameters:
        - input_size: Number of input features.
        - hidden_layers: List of hidden layer sizes, e.g., [128, 64, 32].
        - dropout_rate: Dropout probability (0 = no dropout).
        - num_classes: Number of output classes.
        - activation: Activation function ('relu', 'leaky_relu', 'elu', 'tanh').
        """
        super(ConfigurableVEPNet, self).__init__()
        
        # Select activation function
        activation_funcs = {
            'relu': nn.ReLU(),
            'leaky_relu': nn.LeakyReLU(0.1),
            'elu': nn.ELU(),
            'tanh': nn.Tanh()
        }
        act_fn = activation_funcs.get(activation, nn.ReLU())
        
        # Build layers dynamically
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(act_fn)
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size
        
        # Output layer
        layers.append(nn.Linear(prev_size, num_classes))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        device = next(self.parameters()).device
        if isinstance(x, np.ndarray):
            x = torch.tensor(x, dtype=torch.float32, device=device)
        elif isinstance(x, pd.DataFrame):
            x = torch.tensor(x.values, dtype=torch.float32, device=device)
        elif isinstance(x, torch.Tensor) and x.device != device:
            x = x.to(device)
        return self.network(x)


# Detect GPU device
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")


def train_configurable_nn(X_train, y_train, input_size: int, hidden_layers: list,
                          learning_rate: float, epochs: int, batch_size: int,
                          dropout_rate: float = 0.0, activation: str = 'relu',
                          weight_decay: float = 0.0, device: torch.device = None) -> ConfigurableVEPNet:
    """Train the configurable neural network on GPU if available."""
    
    if device is None:
        device = DEVICE
    
    # Convert to tensors
    if isinstance(X_train, pd.DataFrame):
        X_train = X_train.values
    if isinstance(X_train, np.ndarray):
        X_train = torch.tensor(X_train, dtype=torch.float32)
    if isinstance(y_train, (pd.Series, np.ndarray)):
        y_train = torch.tensor(np.array(y_train), dtype=torch.long)
    
    # Move tensors to device
    X_train = X_train.to(device)
    y_train = y_train.to(device)
    
    # Create model and move to device
    model = ConfigurableVEPNet(input_size, hidden_layers, dropout_rate, 
                                num_classes=3, activation=activation)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    
    # Create data loader
    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Training loop
    model.train()
    for epoch in range(epochs):
        for batch_X, batch_y in loader:
            # Data already on device from TensorDataset
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
    
    return model


# %%
# =============================================================================
# OBJECTIVE FUNCTIONS FOR OPTUNA
# =============================================================================

def create_logistic_regression_objective(X, y, cv):
    """Create objective function for Logistic Regression optimization."""
    
    def objective(trial):
        C = trial.suggest_float('C', 1e-4, 100, log=True)
        penalty = trial.suggest_categorical('penalty', ['l1', 'l2'])
        
        # Solver depends on penalty
        if penalty == 'l1':
            solver = 'saga'
        else:
            solver = trial.suggest_categorical('solver', ['lbfgs', 'newton-cg', 'saga'])
        
        model = LogisticRegression(
            C=C, penalty=penalty, solver=solver, 
            max_iter=10000, random_state=42, n_jobs=-1
        )
        
        scorer = make_scorer(f1_score, average='macro')
        scores = cross_val_score(model, X, y, cv=cv, scoring=scorer, n_jobs=-1)
        
        return scores.mean()
    
    return objective


def create_linear_regression_objective(X, y, cv):
    """Create objective function for Linear Regression (RidgeClassifier) optimization."""
    
    def objective(trial):
        alpha = trial.suggest_float('alpha', 1e-4, 100, log=True)
        
        model = RidgeClassifier(alpha=alpha, random_state=42)
        
        scorer = make_scorer(f1_score, average='macro')
        scores = cross_val_score(model, X, y, cv=cv, scoring=scorer, n_jobs=-1)
        
        return scores.mean()
    
    return objective


def create_svm_rbf_objective(X, y, cv):
    """Create objective function for SVM (RBF) optimization."""
    
    def objective(trial):
        C = trial.suggest_float('C', 1e-2, 1000, log=True)
        gamma = trial.suggest_categorical('gamma_type', ['scale', 'auto', 'float'])
        
        if gamma == 'float':
            gamma_value = trial.suggest_float('gamma', 1e-5, 10, log=True)
        else:
            gamma_value = gamma
        
        model = SVC(kernel='rbf', C=C, gamma=gamma_value, max_iter=10000, random_state=42)
        
        scorer = make_scorer(f1_score, average='macro')
        scores = cross_val_score(model, X, y, cv=cv, scoring=scorer, n_jobs=-1)
        
        return scores.mean()
    
    return objective


def create_svm_linear_objective(X, y, cv):
    """Create objective function for SVM (Linear) optimization."""
    
    def objective(trial):
        C = trial.suggest_float('C', 1e-4, 100, log=True)
        
        model = SVC(kernel='linear', C=C, max_iter=10000, random_state=42)
        
        scorer = make_scorer(f1_score, average='macro')
        scores = cross_val_score(model, X, y, cv=cv, scoring=scorer, n_jobs=-1)
        
        return scores.mean()
    
    return objective


def create_neural_network_objective(X, y, cv, use_scaling=True):
    """Create objective function for Neural Network optimization with architecture tuning."""
    
    def objective(trial):
        # Architecture hyperparameters
        n_layers = trial.suggest_int('n_layers', 1, 4)
        hidden_layers = []
        for i in range(n_layers):
            hidden_size = trial.suggest_int(f'hidden_size_{i}', 16, 256, step=16)
            hidden_layers.append(hidden_size)
        
        # Training hyperparameters
        learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
        batch_size = trial.suggest_categorical('batch_size', [16, 32, 64, 128])
        epochs = trial.suggest_int('epochs', 50, 300, step=50)
        
        # Regularization
        dropout_rate = trial.suggest_float('dropout_rate', 0.0, 0.5, step=0.1)
        weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True)
        
        # Activation function
        activation = trial.suggest_categorical('activation', ['relu', 'leaky_relu', 'elu', 'tanh'])
        
        # Cross-validation
        scores = []
        
        X_arr = X.values if isinstance(X, pd.DataFrame) else X
        
        for train_idx, val_idx in cv.split(X_arr, y):
            X_train, X_val = X_arr[train_idx], X_arr[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Apply scaling
            if use_scaling:
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_val = scaler.transform(X_val)
            
            input_size = X_train.shape[1]
            
            # Train model
            model = train_configurable_nn(
                X_train, y_train, input_size, hidden_layers,
                learning_rate, epochs, batch_size, dropout_rate, activation, weight_decay
            )
            
            # Evaluate
            model.eval()
            with torch.no_grad():
                X_val_tensor = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
                outputs = model(X_val_tensor)
                _, y_pred = torch.max(outputs, 1)
                y_pred = y_pred.cpu().numpy()  # Move back to CPU for sklearn
            
            score = f1_score(y_val, y_pred, average='macro')
            scores.append(score)
        
        return np.mean(scores)
    
    return objective


# %%
# =============================================================================
# OPTIMIZATION RUNNER
# =============================================================================

# Multiple seeds for robust evaluation
SEEDS = [42, 123, 456, 789, 1011]


def optimize_model(model_name: str, objective_fn, n_trials: int = 50, seed: int = 42) -> Tuple[Dict, float]:
    """Run Bayesian optimization for a model with a specific seed."""
    
    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=seed)
    )
    
    study.optimize(objective_fn, n_trials=n_trials, show_progress_bar=True)
    
    best_params = study.best_params
    best_score = study.best_value
    
    return best_params, best_score, study


def optimize_model_multi_seed(model_name: str, create_objective_fn, X, y, 
                               n_trials: int = 50, use_scaling: bool = False) -> Dict:
    """
    Run Bayesian optimization across multiple seeds and aggregate results.
    
    Returns:
        Dict with 'best_params', 'mean_f1', 'std_f1', 'all_scores', 'all_studies'
    """
    all_scores = []
    all_studies = []
    all_params = []
    
    for seed in SEEDS:
        # Create CV with this seed
        cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
        X_arr = X.values if isinstance(X, pd.DataFrame) else X
        
        # Set all random states for this seed
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        random.seed(seed)
        np.random.seed(seed)
        
        # Create objective function with this seed's CV
        if use_scaling:  # For neural network
            obj = create_objective_fn(X, y, cv, use_scaling=True)
        else:
            obj = create_objective_fn(X_arr, y, cv)
        
        # Run optimization
        best_params, best_score, study = optimize_model(model_name, obj, n_trials, seed=seed)
        
        all_scores.append(best_score)
        all_studies.append(study)
        all_params.append(best_params)
    
    # Find best params (from seed with highest score)
    best_idx = np.argmax(all_scores)
    best_params = all_params[best_idx]
    
    return {
        'best_params': best_params,
        'mean_f1': np.mean(all_scores),
        'std_f1': np.std(all_scores),
        'all_scores': all_scores,
        'all_studies': all_studies,
        'best_seed': SEEDS[best_idx]
    }


def run_optimization_for_encoding(encoding_name: str, X, y, n_trials: int = 50) -> Dict:
    """Run optimization for all models on a given encoding with multiple seeds."""
    
    print(f"\n{'='*60}")
    print(f"Optimizing for: {encoding_name} Encoding")
    print(f"Seeds: {SEEDS} ({len(SEEDS)} runs per model)")
    print(f"{'='*60}")
    
    results = {}
    n_seeds = len(SEEDS)
    
    # 1. Logistic Regression
    print(f"\n[1/5] Logistic Regression ({n_trials} trials × {n_seeds} seeds)...")
    result = optimize_model_multi_seed(
        "Logistic Regression", create_logistic_regression_objective, X, y, n_trials
    )
    results['Logistic Regression'] = result
    print(f"      F1: {result['mean_f1']:.4f} ± {result['std_f1']:.4f}")
    
    # 2. Linear Regression
    print(f"\n[2/5] Linear Regression ({n_trials} trials × {n_seeds} seeds)...")
    result = optimize_model_multi_seed(
        "Linear Regression", create_linear_regression_objective, X, y, n_trials
    )
    results['Linear Regression'] = result
    print(f"      F1: {result['mean_f1']:.4f} ± {result['std_f1']:.4f}")
    
    # 3. SVM (RBF)
    print(f"\n[3/5] SVM (RBF) ({n_trials} trials × {n_seeds} seeds)...")
    result = optimize_model_multi_seed(
        "SVM (RBF)", create_svm_rbf_objective, X, y, n_trials
    )
    results['SVM (RBF)'] = result
    print(f"      F1: {result['mean_f1']:.4f} ± {result['std_f1']:.4f}")
    
    # 4. SVM (Linear)
    print(f"\n[4/5] SVM (Linear) ({n_trials} trials × {n_seeds} seeds)...")
    result = optimize_model_multi_seed(
        "SVM (Linear)", create_svm_linear_objective, X, y, n_trials
    )
    results['SVM (Linear)'] = result
    print(f"      F1: {result['mean_f1']:.4f} ± {result['std_f1']:.4f}")
    
    # 5. Neural Network (with scaling)
    print(f"\n[5/5] Neural Network ({n_trials} trials × {n_seeds} seeds)...")
    result = optimize_model_multi_seed(
        "Neural Network", create_neural_network_objective, X, y, n_trials, use_scaling=True
    )
    
    # Reconstruct hidden layers from best params
    n_layers = result['best_params']['n_layers']
    hidden_layers = [result['best_params'][f'hidden_size_{i}'] for i in range(n_layers)]
    result['best_params']['hidden_layers'] = hidden_layers
    
    results['Neural Network'] = result
    print(f"      F1: {result['mean_f1']:.4f} ± {result['std_f1']:.4f}")
    print(f"      Architecture: {hidden_layers}")
    
    return results


# %%
# =============================================================================
# CURRENT HYPERPARAMETERS (BASELINE)
# =============================================================================

CURRENT_HYPERPARAMS = {
    'Ordinal': {
        'Logistic Regression': {'C': 100, 'penalty': 'l2', 'solver': 'newton-cg'},
        'Linear Regression': {'alpha': 1.0},
        'SVM (RBF)': {'C': 10, 'gamma': 'auto'},
        'SVM (Linear)': {'C': 1.0},
        'Neural Network': {'learning_rate': 0.0001, 'epochs': 100, 'batch_size': 64, 
                          'hidden_layers': [128, 64, 32], 'dropout_rate': 0.0, 
                          'activation': 'relu', 'weight_decay': 0.0}
    },
    'One-Hot': {
        'Logistic Regression': {'C': 1, 'penalty': 'l2', 'solver': 'newton-cg'},
        'Linear Regression': {'alpha': 1.0},
        'SVM (RBF)': {'C': 100, 'gamma': 'auto'},
        'SVM (Linear)': {'C': 1.0},
        'Neural Network': {'learning_rate': 0.001, 'epochs': 200, 'batch_size': 64,
                          'hidden_layers': [128, 64, 32], 'dropout_rate': 0.0,
                          'activation': 'relu', 'weight_decay': 0.0}
    },
    'Full Sequence': {
        'Logistic Regression': {'C': 0.01, 'penalty': 'l2', 'solver': 'newton-cg'},
        'Linear Regression': {'alpha': 1.0},
        'SVM (RBF)': {'C': 100, 'gamma': 'auto'},
        'SVM (Linear)': {'C': 0.1},
        'Neural Network': {'learning_rate': 0.0001, 'epochs': 200, 'batch_size': 32,
                          'hidden_layers': [128, 64, 32], 'dropout_rate': 0.0,
                          'activation': 'relu', 'weight_decay': 0.0}
    }
}

# Current F1 scores from model_comparison.py results
CURRENT_F1_SCORES = {
    'Ordinal': {
        'Logistic Regression': 0.402,
        'Linear Regression': 0.366,
        'SVM (RBF)': 0.556,
        'SVM (Linear)': 0.421,
        'Neural Network': 0.388
    },
    'One-Hot': {
        'Logistic Regression': 0.460,
        'Linear Regression': 0.430,
        'SVM (RBF)': 0.552,
        'SVM (Linear)': 0.317,
        'Neural Network': 0.477
    },
    'Full Sequence': {
        'Logistic Regression': 0.533,
        'Linear Regression': 0.511,
        'SVM (RBF)': 0.591,
        'SVM (Linear)': 0.558,
        'Neural Network': 0.530
    }
}


# %%
# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_optimization_comparison(all_results: Dict, output_dir: str):
    """Generate comparison plots for current vs optimized hyperparameters with error bars."""
    
    encodings = ['Ordinal', 'One-Hot', 'Full Sequence']
    models = ['Logistic Regression', 'Linear Regression', 'SVM (RBF)', 'SVM (Linear)', 'Neural Network']
    
    # Plot 1: Grouped bar chart by encoding with error bars
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, encoding in enumerate(encodings):
        ax = axes[idx]
        
        x = np.arange(len(models))
        width = 0.35
        
        current_scores = [CURRENT_F1_SCORES[encoding][m] for m in models]
        optimized_means = [all_results[encoding][m]['mean_f1'] for m in models]
        optimized_stds = [all_results[encoding][m]['std_f1'] for m in models]
        
        bars1 = ax.bar(x - width/2, current_scores, width, label='Current', 
                       color='steelblue', alpha=0.7)
        bars2 = ax.bar(x + width/2, optimized_means, width, label='Optimized (mean ± std)', 
                       color='darkorange', alpha=0.7, yerr=optimized_stds, capsize=3)
        
        ax.set_xlabel('')
        ax.set_ylabel('F1 Score' if idx == 0 else '')
        ax.set_title(f'{encoding} Encoding', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(' ', '\n') for m in models], fontsize=9)
        ax.set_ylim(0, 0.8)
        ax.legend(loc='upper right')
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
        for i, bar in enumerate(bars2):
            height = optimized_means[i]
            std = optimized_stds[i]
            ax.annotate(f'{height:.2f}±{std:.2f}', xy=(bar.get_x() + bar.get_width()/2, height + std),
                       xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=7)
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'hyperparameter_comparison.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"\nComparison plot saved to: {fig_path}")
    plt.show()
    
    # Plot 2: Improvement heatmap
    fig, ax = plt.subplots(figsize=(10, 6))
    
    improvement_data = []
    for encoding in encodings:
        row = []
        for model in models:
            current = CURRENT_F1_SCORES[encoding][model]
            optimized = all_results[encoding][model]['mean_f1']
            improvement = optimized - current
            row.append(improvement)
        improvement_data.append(row)
    
    improvement_df = pd.DataFrame(improvement_data, index=encodings, columns=models)
    
    sns.heatmap(improvement_df, annot=True, fmt='.3f', cmap='RdYlGn', center=0,
                ax=ax, cbar_kws={'label': 'F1 Improvement'})
    ax.set_title('F1 Score Improvement (Optimized Mean - Current)', fontsize=12, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('')
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'improvement_heatmap.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"Improvement heatmap saved to: {fig_path}")
    plt.show()
    
    # Plot 3: Variance across seeds heatmap
    fig, ax = plt.subplots(figsize=(10, 6))
    
    std_data = []
    for encoding in encodings:
        row = []
        for model in models:
            std = all_results[encoding][model]['std_f1']
            row.append(std)
        std_data.append(row)
    
    std_df = pd.DataFrame(std_data, index=encodings, columns=models)
    
    sns.heatmap(std_df, annot=True, fmt='.3f', cmap='YlOrRd', 
                ax=ax, cbar_kws={'label': 'Std Dev across seeds'})
    ax.set_title('F1 Score Variability Across Seeds (lower = more stable)', fontsize=12, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('')
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'seed_variability_heatmap.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"Seed variability heatmap saved to: {fig_path}")
    plt.show()
    
    return None


def plot_optimization_history(all_results: Dict, output_dir: str):
    """Plot optimization history for each model (using best seed's study)."""
    
    encodings = ['Ordinal', 'One-Hot', 'Full Sequence']
    models = ['Logistic Regression', 'Linear Regression', 'SVM (RBF)', 'SVM (Linear)', 'Neural Network']
    
    fig, axes = plt.subplots(3, 5, figsize=(20, 12))
    
    for row_idx, encoding in enumerate(encodings):
        for col_idx, model in enumerate(models):
            ax = axes[row_idx, col_idx]
            
            # Use the study from the best seed
            all_studies = all_results[encoding][model]['all_studies']
            all_scores = all_results[encoding][model]['all_scores']
            best_idx = np.argmax(all_scores)
            study = all_studies[best_idx]
            
            # Get optimization history
            trials = study.trials
            values = [t.value for t in trials if t.value is not None]
            best_values = np.maximum.accumulate(values)
            
            ax.plot(range(len(values)), values, 'o-', alpha=0.3, markersize=3, label='Trial')
            ax.plot(range(len(best_values)), best_values, 'r-', linewidth=2, label='Best')
            
            if row_idx == 0:
                ax.set_title(model.replace(' ', '\n'), fontsize=10, fontweight='bold')
            if col_idx == 0:
                ax.set_ylabel(f'{encoding}\nF1 Score', fontsize=10)
            if row_idx == 2:
                ax.set_xlabel('Trial')
            
            ax.set_ylim(0, 0.8)
            
            if row_idx == 0 and col_idx == 4:
                ax.legend(loc='lower right', fontsize=8)
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'optimization_history.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"Optimization history saved to: {fig_path}")
    plt.show()


# %%
# =============================================================================
# REPORT GENERATION
# =============================================================================

def generate_report(all_results: Dict, output_dir: str):
    """Generate a comprehensive report of the optimization results."""
    
    encodings = ['Ordinal', 'One-Hot', 'Full Sequence']
    models = ['Logistic Regression', 'Linear Regression', 'SVM (RBF)', 'SVM (Linear)', 'Neural Network']
    
    report_lines = []
    report_lines.append("=" * 90)
    report_lines.append("HYPERPARAMETER OPTIMIZATION REPORT (Multi-Seed)")
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"Seeds: {SEEDS}")
    report_lines.append("=" * 90)
    
    report_lines.append("\n\n## SUMMARY: F1 SCORE COMPARISON\n")
    report_lines.append("-" * 90)
    
    # Summary table
    header = f"{'Model':<25} | {'Encoding':<15} | {'Current':<10} | {'Opt Mean':<10} | {'Opt Std':<10} | {'Δ':<10}"
    report_lines.append(header)
    report_lines.append("-" * 90)
    
    total_improvement = 0
    improvements = []
    
    for encoding in encodings:
        for model in models:
            current = CURRENT_F1_SCORES[encoding][model]
            mean_f1 = all_results[encoding][model]['mean_f1']
            std_f1 = all_results[encoding][model]['std_f1']
            delta = mean_f1 - current
            total_improvement += delta
            improvements.append(delta)
            
            delta_str = f"+{delta:.3f}" if delta >= 0 else f"{delta:.3f}"
            report_lines.append(f"{model:<25} | {encoding:<15} | {current:<10.3f} | {mean_f1:<10.3f} | {std_f1:<10.3f} | {delta_str:<10}")
    
    report_lines.append("-" * 90)
    avg_improvement = np.mean(improvements)
    report_lines.append(f"{'AVERAGE IMPROVEMENT':<25} | {'':<15} | {'':<10} | {'':<10} | {'':<10} | {avg_improvement:+.3f}")
    
    # Per-seed results
    report_lines.append("\n\n## PER-SEED RESULTS\n")
    report_lines.append("-" * 90)
    
    for encoding in encodings:
        report_lines.append(f"\n### {encoding} Encoding\n")
        header = f"{'Model':<25} | " + " | ".join([f"Seed {s}" for s in SEEDS])
        report_lines.append(header)
        report_lines.append("-" * 70)
        
        for model in models:
            scores = all_results[encoding][model]['all_scores']
            scores_str = " | ".join([f"{s:.3f}" for s in scores])
            report_lines.append(f"{model:<25} | {scores_str}")
    
    # Best hyperparameters per encoding
    report_lines.append("\n\n## OPTIMIZED HYPERPARAMETERS (from best seed)\n")
    
    for encoding in encodings:
        report_lines.append(f"\n### {encoding} Encoding\n")
        report_lines.append("-" * 60)
        
        for model in models:
            params = all_results[encoding][model]['best_params']
            mean_f1 = all_results[encoding][model]['mean_f1']
            std_f1 = all_results[encoding][model]['std_f1']
            best_seed = all_results[encoding][model]['best_seed']
            
            report_lines.append(f"\n**{model}** (F1 = {mean_f1:.4f} ± {std_f1:.4f}, best seed: {best_seed})")
            for key, value in params.items():
                if not key.startswith('hidden_size_'):  # Skip individual layer sizes
                    report_lines.append(f"  - {key}: {value}")
    
    # Recommendations
    report_lines.append("\n\n## RECOMMENDATIONS\n")
    report_lines.append("-" * 60)
    
    for encoding in encodings:
        best_model = max(models, key=lambda m: all_results[encoding][m]['mean_f1'])
        mean_f1 = all_results[encoding][best_model]['mean_f1']
        std_f1 = all_results[encoding][best_model]['std_f1']
        report_lines.append(f"\n{encoding}: Use **{best_model}** (F1 = {mean_f1:.4f} ± {std_f1:.4f})")
    
    # Overall best
    overall_best = None
    overall_best_f1 = 0
    for encoding in encodings:
        for model in models:
            f1 = all_results[encoding][model]['mean_f1']
            if f1 > overall_best_f1:
                overall_best_f1 = f1
                overall_best_std = all_results[encoding][model]['std_f1']
                overall_best = (model, encoding)
    
    report_lines.append(f"\n**Overall Best**: {overall_best[0]} with {overall_best[1]} encoding (F1 = {overall_best_f1:.4f} ± {overall_best_std:.4f})")
    
    # Write report
    report_text = '\n'.join(report_lines)
    report_path = os.path.join(output_dir, 'optimization_report.txt')
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"\nReport saved to: {report_path}")
    print("\n" + report_text)
    
    return report_text


def save_best_hyperparameters(all_results: Dict, output_dir: str):
    """Save best hyperparameters to JSON file with multi-seed statistics."""
    
    encodings = ['Ordinal', 'One-Hot', 'Full Sequence']
    models = ['Logistic Regression', 'Linear Regression', 'SVM (RBF)', 'SVM (Linear)', 'Neural Network']
    
    # Prepare serializable results (remove study objects)
    serializable_results = {
        'metadata': {
            'seeds': SEEDS,
            'n_seeds': len(SEEDS),
            'generated': datetime.now().isoformat()
        },
        'results': {}
    }
    
    for encoding in encodings:
        serializable_results['results'][encoding] = {}
        for model in models:
            serializable_results['results'][encoding][model] = {
                'best_params': all_results[encoding][model]['best_params'],
                'mean_f1': float(all_results[encoding][model]['mean_f1']),
                'std_f1': float(all_results[encoding][model]['std_f1']),
                'all_scores': [float(s) for s in all_results[encoding][model]['all_scores']],
                'best_seed': int(all_results[encoding][model]['best_seed'])
            }
    
    json_path = os.path.join(output_dir, 'best_hyperparameters.json')
    with open(json_path, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"Best hyperparameters saved to: {json_path}")


# %%
# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

def run_experiment(n_trials: int = 50):
    """Main function to run the hyperparameter optimization experiment with multiple seeds."""
    
    # Get paths
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    experiments_dir = os.path.dirname(__file__)
    
    print("=" * 80)
    print("HYPERPARAMETER OPTIMIZATION EXPERIMENT (Multi-Seed)")
    print("=" * 80)
    print(f"\nMethod: Bayesian Optimization (TPE)")
    print(f"Trials per model per seed: {n_trials}")
    print(f"Seeds: {SEEDS} ({len(SEEDS)} runs per model)")
    print(f"Total trials per model: {n_trials * len(SEEDS)}")
    print(f"Validation: 10-fold Stratified CV")
    print(f"Metric: F1 macro")
    print(f"Device: {DEVICE}")
    
    # Load data
    print("\nLoading data...")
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
    
    print(f"Single point mutations (alpha): {len(sp_data_alpha)}")
    print(f"Grouped mutations (alpha): {len(data_alpha.groupby('OID'))}")
    
    all_results = {}
    
    # ==================== ORDINAL ENCODING ====================
    y_ordinal = label_encoder.fit_transform(sp_data_alpha['Effect'])
    encoded_df = encode_columns(sp_data_alpha, columns_to_encode)
    X_ordinal = encoded_df[['AA position'] + columns_to_encode]
    
    all_results['Ordinal'] = run_optimization_for_encoding('Ordinal', X_ordinal, y_ordinal, n_trials)
    
    # ==================== ONE-HOT ENCODING ====================
    y_onehot = label_encoder.fit_transform(sp_data_alpha['Effect'])
    encoded_df, new_columns_headers = one_hot_encode_columns(sp_data_alpha, columns_to_encode)
    features_to_use = ['AA position'] + new_columns_headers
    X_onehot = encoded_df[features_to_use]
    
    all_results['One-Hot'] = run_optimization_for_encoding('One-Hot', X_onehot, y_onehot, n_trials)
    
    # ==================== FULL SEQUENCE ENCODING ====================
    X_seq, y_seq = data_to_encoded_sequences(data_alpha, wildtype_sequences)
    y_seq = y_seq.values
    
    all_results['Full Sequence'] = run_optimization_for_encoding('Full Sequence', X_seq, y_seq, n_trials)
    
    # ==================== GENERATE OUTPUTS ====================
    print("\n" + "=" * 80)
    print("GENERATING OUTPUTS")
    print("=" * 80)
    
    # Save best hyperparameters
    save_best_hyperparameters(all_results, experiments_dir)
    
    # Generate plots
    plot_optimization_comparison(all_results, experiments_dir)
    plot_optimization_history(all_results, experiments_dir)
    
    # Generate report
    generate_report(all_results, experiments_dir)
    
    return all_results


# %%
if __name__ == "__main__":
    # Number of trials per model (increase for better optimization, decrease for faster runs)
    # Recommended: 50-100 for thorough search
    N_TRIALS = 50
    
    results = run_experiment(n_trials=N_TRIALS)
