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
5. Random Forest
6. LightGBM
7. K-Nearest Neighbors (KNN)
8. Gaussian Process Classifier
9. Neural Network (VEPNet) - including architecture tuning

Optimization:
- Method: Bayesian Optimization (TPE sampler via Optuna)
- Validation: 10-fold Stratified Cross-Validation
- Metric: F1 macro score
- Robustness: Each trial evaluated across 5 different random seeds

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic
import lightgbm as lgb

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

# -----------------------------------------------------------------------------
# DATA-DRIVEN HYPERPARAMETER RANGES PER ENCODING
# Based on analysis of pairwise distances and feature characteristics:
#
# Ordinal:      4 features,  180 samples, median distance ~2.7 (scaled)
# One-Hot:      43 features, 180 samples, median distance ~7.8 (scaled)
# Full Sequence: 699 features, 210 samples, median distance ~9.2 (scaled, high variance)
#
# Key insights:
# - Small dataset (180-210 samples) → stronger regularization, simpler models
# - Class imbalance (31-95 per class) → class weighting important
# - High-dim Full Sequence → needs more regularization, larger length scales
# -----------------------------------------------------------------------------

# Encoding-specific hyperparameter bounds
ENCODING_HYPERPARAMS = {
    'Ordinal': {
        # Low-dim, small dataset
        'logistic_C': (1e-3, 50),
        'ridge_alpha': (1e-2, 100),
        'svm_rbf_C': (0.1, 500),
        'svm_rbf_gamma': (1e-4, 5),
        'svm_linear_C': (1e-3, 50),
        'rf_max_depth': (3, 15),
        'rf_n_estimators': (50, 300),
        'lgbm_max_depth': (2, 10),
        'lgbm_num_leaves': (5, 50),
        'knn_n_neighbors': (3, 30),  # k=1 distance ~0.01, k=5 ~0.5
        'gp_length_scale': (0.5, 5.0),  # median distance ~2.7
        'nn_hidden_max': 128,
        'nn_layers_max': 3,
    },
    'One-Hot': {
        # Medium-dim, sparse binary features
        'logistic_C': (1e-3, 20),
        'ridge_alpha': (0.1, 100),
        'svm_rbf_C': (0.1, 200),
        'svm_rbf_gamma': (1e-4, 1),
        'svm_linear_C': (1e-3, 20),
        'rf_max_depth': (3, 12),
        'rf_n_estimators': (50, 300),
        'lgbm_max_depth': (2, 8),
        'lgbm_num_leaves': (5, 40),
        'knn_n_neighbors': (3, 25),  # k=5 distance ~3.5-4.5
        'gp_length_scale': (2.0, 15.0),  # median distance ~7.8
        'nn_hidden_max': 128,
        'nn_layers_max': 3,
    },
    'Full Sequence': {
        # High-dim, needs strong regularization
        'logistic_C': (1e-4, 5),
        'ridge_alpha': (1.0, 500),
        'svm_rbf_C': (0.01, 100),
        'svm_rbf_gamma': (1e-5, 0.1),
        'svm_linear_C': (1e-4, 5),
        'rf_max_depth': (2, 10),
        'rf_n_estimators': (50, 200),
        'lgbm_max_depth': (2, 6),
        'lgbm_num_leaves': (5, 30),
        'knn_n_neighbors': (3, 20),  # k=5 distance ~2.6-5.3
        'gp_length_scale': (3.0, 60.0),  # median ~9.2, high variance up to 51
        'nn_hidden_max': 256,
        'nn_layers_max': 4,
    }
}

# Current encoding context (set during optimization)
_current_encoding = 'Ordinal'


def set_encoding_context(encoding: str):
    """Set the current encoding context for hyperparameter ranges."""
    global _current_encoding
    _current_encoding = encoding


def get_hp(key: str):
    """Get hyperparameter bounds for current encoding."""
    return ENCODING_HYPERPARAMS[_current_encoding][key]


def create_logistic_regression_objective(X, y):
    """Create objective function for Logistic Regression optimization.
    
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Hyperparameter ranges adapted per encoding.
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        C_min, C_max = get_hp('logistic_C')
        C = trial.suggest_float('C', C_min, C_max, log=True)
        penalty = trial.suggest_categorical('penalty', ['l1', 'l2'])
        
        # Solver depends on penalty
        if penalty == 'l1':
            solver = 'saga'
        else:
            solver = trial.suggest_categorical('solver', ['lbfgs', 'newton-cg', 'saga'])
        
        # Evaluate across all seeds for robust hyperparameter selection
        seed_scores = []
        for seed in SEEDS:
            model = LogisticRegression(
                C=C, penalty=penalty, solver=solver, 
                max_iter=10000, random_state=seed, n_jobs=-1,
                class_weight='balanced'  # Handle class imbalance
            )
            cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
            scorer = make_scorer(f1_score, average='macro')
            scores = cross_val_score(model, X_arr, y, cv=cv, scoring=scorer, n_jobs=-1)
            seed_scores.append(scores.mean())
        
        return np.mean(seed_scores)
    
    return objective


def create_linear_regression_objective(X, y):
    """Create objective function for Linear Regression (RidgeClassifier) optimization.
    
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Hyperparameter ranges adapted per encoding.
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        alpha_min, alpha_max = get_hp('ridge_alpha')
        alpha = trial.suggest_float('alpha', alpha_min, alpha_max, log=True)
        
        # Evaluate across all seeds for robust hyperparameter selection
        seed_scores = []
        for seed in SEEDS:
            model = RidgeClassifier(alpha=alpha, random_state=seed, class_weight='balanced')
            cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
            scorer = make_scorer(f1_score, average='macro')
            scores = cross_val_score(model, X_arr, y, cv=cv, scoring=scorer, n_jobs=-1)
            seed_scores.append(scores.mean())
        
        return np.mean(seed_scores)
    
    return objective


def create_svm_rbf_objective(X, y):
    """Create objective function for SVM (RBF) optimization.
    
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Hyperparameter ranges adapted per encoding based on pairwise distance analysis.
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        C_min, C_max = get_hp('svm_rbf_C')
        gamma_min, gamma_max = get_hp('svm_rbf_gamma')
        
        C = trial.suggest_float('C', C_min, C_max, log=True)
        gamma = trial.suggest_categorical('gamma_type', ['scale', 'auto', 'float'])
        
        if gamma == 'float':
            gamma_value = trial.suggest_float('gamma', gamma_min, gamma_max, log=True)
        else:
            gamma_value = gamma
        
        # Evaluate across all seeds for robust hyperparameter selection
        seed_scores = []
        for seed in SEEDS:
            model = SVC(kernel='rbf', C=C, gamma=gamma_value, max_iter=10000, 
                       random_state=seed, class_weight='balanced')
            cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
            scorer = make_scorer(f1_score, average='macro')
            scores = cross_val_score(model, X_arr, y, cv=cv, scoring=scorer, n_jobs=-1)
            seed_scores.append(scores.mean())
        
        return np.mean(seed_scores)
    
    return objective


def create_svm_linear_objective(X, y):
    """Create objective function for SVM (Linear) optimization.
    
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Hyperparameter ranges adapted per encoding.
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        C_min, C_max = get_hp('svm_linear_C')
        C = trial.suggest_float('C', C_min, C_max, log=True)
        
        # Evaluate across all seeds for robust hyperparameter selection
        seed_scores = []
        for seed in SEEDS:
            model = SVC(kernel='linear', C=C, max_iter=10000, random_state=seed,
                       class_weight='balanced')
            cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
            scorer = make_scorer(f1_score, average='macro')
            scores = cross_val_score(model, X_arr, y, cv=cv, scoring=scorer, n_jobs=-1)
            seed_scores.append(scores.mean())
        
        return np.mean(seed_scores)
    
    return objective


def create_neural_network_objective(X, y, use_scaling=True):
    """Create objective function for Neural Network optimization with architecture tuning.
    
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Architecture complexity adapted per encoding (simpler for low-dim, deeper for high-dim).
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        # Architecture hyperparameters - adapted per encoding
        hidden_max = get_hp('nn_hidden_max')
        layers_max = get_hp('nn_layers_max')
        
        n_layers = trial.suggest_int('n_layers', 1, layers_max)
        hidden_layers = []
        for i in range(n_layers):
            hidden_size = trial.suggest_int(f'hidden_size_{i}', 16, hidden_max, step=16)
            hidden_layers.append(hidden_size)
        
        # Training hyperparameters
        learning_rate = trial.suggest_float('learning_rate', 1e-5, 1e-2, log=True)
        batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
        epochs = trial.suggest_int('epochs', 50, 250, step=50)
        
        # Regularization - slightly stronger for small dataset
        dropout_rate = trial.suggest_float('dropout_rate', 0.0, 0.5, step=0.1)
        weight_decay = trial.suggest_float('weight_decay', 1e-5, 1e-1, log=True)
        
        # Activation function
        activation = trial.suggest_categorical('activation', ['relu', 'leaky_relu', 'elu', 'tanh'])
        
        # Evaluate across all seeds for robust hyperparameter selection
        seed_scores = []
        
        for seed in SEEDS:
            # Set random states for this seed
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            random.seed(seed)
            np.random.seed(seed)
            
            cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
            fold_scores = []
            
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
                fold_scores.append(score)
            
            seed_scores.append(np.mean(fold_scores))
        
        return np.mean(seed_scores)
    
    return objective


def create_random_forest_objective(X, y):
    """Create objective function for Random Forest optimization.
    
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Tree depth and complexity adapted per encoding to prevent overfitting.
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        depth_min, depth_max = get_hp('rf_max_depth')
        n_est_min, n_est_max = get_hp('rf_n_estimators')
        
        n_estimators = trial.suggest_int('n_estimators', n_est_min, n_est_max, step=50)
        max_depth = trial.suggest_int('max_depth', depth_min, depth_max)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
        min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
        max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', None])
        class_weight = trial.suggest_categorical('class_weight', ['balanced', 'balanced_subsample'])
        
        # Evaluate across all seeds for robust hyperparameter selection
        seed_scores = []
        for seed in SEEDS:
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                max_features=max_features,
                class_weight=class_weight,
                random_state=seed,
                n_jobs=-1
            )
            cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
            scorer = make_scorer(f1_score, average='macro')
            scores = cross_val_score(model, X_arr, y, cv=cv, scoring=scorer, n_jobs=-1)
            seed_scores.append(scores.mean())
        
        return np.mean(seed_scores)
    
    return objective


def create_lightgbm_objective(X, y):
    """Create objective function for LightGBM optimization.
    
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Tree complexity and regularization adapted per encoding.
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        depth_min, depth_max = get_hp('lgbm_max_depth')
        leaves_min, leaves_max = get_hp('lgbm_num_leaves')
        
        n_estimators = trial.suggest_int('n_estimators', 50, 300, step=50)
        max_depth = trial.suggest_int('max_depth', depth_min, depth_max)
        learning_rate = trial.suggest_float('learning_rate', 0.01, 0.3, log=True)
        num_leaves = trial.suggest_int('num_leaves', leaves_min, leaves_max)
        min_child_samples = trial.suggest_int('min_child_samples', 5, 50)
        subsample = trial.suggest_float('subsample', 0.5, 1.0)
        colsample_bytree = trial.suggest_float('colsample_bytree', 0.5, 1.0)
        reg_alpha = trial.suggest_float('reg_alpha', 1e-3, 10, log=True)
        reg_lambda = trial.suggest_float('reg_lambda', 1e-3, 10, log=True)
        class_weight = trial.suggest_categorical('class_weight', ['balanced', None])
        
        # Evaluate across all seeds for robust hyperparameter selection
        seed_scores = []
        for seed in SEEDS:
            model = lgb.LGBMClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                num_leaves=num_leaves,
                min_child_samples=min_child_samples,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                reg_alpha=reg_alpha,
                reg_lambda=reg_lambda,
                class_weight=class_weight,
                random_state=seed,
                verbosity=-1,
                n_jobs=-1
            )
            cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
            scorer = make_scorer(f1_score, average='macro')
            scores = cross_val_score(model, X_arr, y, cv=cv, scoring=scorer, n_jobs=-1)
            seed_scores.append(scores.mean())
        
        return np.mean(seed_scores)
    
    return objective


def create_knn_objective(X, y):
    """Create objective function for K-Nearest Neighbors optimization.
    
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Note: KNN with scaling applied inside CV to prevent data leakage.
    K range adapted per encoding based on nearest neighbor distance analysis.
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        k_min, k_max = get_hp('knn_n_neighbors')
        
        n_neighbors = trial.suggest_int('n_neighbors', k_min, k_max)
        weights = trial.suggest_categorical('weights', ['uniform', 'distance'])
        metric = trial.suggest_categorical('metric', ['euclidean', 'manhattan', 'minkowski'])
        
        if metric == 'minkowski':
            p = trial.suggest_int('p', 1, 5)
        else:
            p = 2  # default
        
        # Evaluate across all seeds for robust hyperparameter selection
        seed_scores = []
        for seed in SEEDS:
            cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
            fold_scores = []
            
            for train_idx, val_idx in cv.split(X_arr, y):
                X_train, X_val = X_arr[train_idx], X_arr[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                # Apply scaling (important for KNN)
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_val_scaled = scaler.transform(X_val)
                
                model = KNeighborsClassifier(
                    n_neighbors=n_neighbors,
                    weights=weights,
                    metric=metric,
                    p=p,
                    n_jobs=-1
                )
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_val_scaled)
                score = f1_score(y_val, y_pred, average='macro')
                fold_scores.append(score)
            
            seed_scores.append(np.mean(fold_scores))
        
        return np.mean(seed_scores)
    
    return objective


def create_gp_classifier_objective(X, y):
    """Create objective function for Gaussian Process Classifier optimization.
    
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Length scale range adapted per encoding based on pairwise distance analysis:
    - Ordinal: median distance ~2.7, range [0.5, 5.0]
    - One-Hot: median distance ~7.8, range [2.0, 15.0]  
    - Full Sequence: median distance ~9.2 (high variance), range [3.0, 60.0]
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        ls_min, ls_max = get_hp('gp_length_scale')
        
        kernel_type = trial.suggest_categorical('kernel_type', ['rbf', 'matern', 'rational_quadratic'])
        length_scale = trial.suggest_float('length_scale', ls_min, ls_max, log=True)
        
        if kernel_type == 'rbf':
            kernel = RBF(length_scale=length_scale)
        elif kernel_type == 'matern':
            nu = trial.suggest_categorical('nu', [0.5, 1.5, 2.5])
            kernel = Matern(length_scale=length_scale, nu=nu)
        else:  # rational_quadratic
            alpha = trial.suggest_float('alpha', 0.1, 10.0, log=True)
            kernel = RationalQuadratic(length_scale=length_scale, alpha=alpha)
        
        n_restarts = trial.suggest_int('n_restarts_optimizer', 0, 3)
        
        # Evaluate across all seeds for robust hyperparameter selection
        seed_scores = []
        for seed in SEEDS:
            cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
            fold_scores = []
            
            for train_idx, val_idx in cv.split(X_arr, y):
                X_train, X_val = X_arr[train_idx], X_arr[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                # Apply scaling (important for GP)
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_val_scaled = scaler.transform(X_val)
                
                model = GaussianProcessClassifier(
                    kernel=kernel,
                    n_restarts_optimizer=n_restarts,
                    random_state=seed,
                    n_jobs=-1
                )
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_val_scaled)
                score = f1_score(y_val, y_pred, average='macro')
                fold_scores.append(score)
            
            seed_scores.append(np.mean(fold_scores))
        
        return np.mean(seed_scores)
    
    return objective


# %%
# =============================================================================
# OPTIMIZATION RUNNER
# =============================================================================

# Multiple seeds for robust evaluation
SEEDS = [42, 123, 456, 789, 1011]


def optimize_model(model_name: str, objective_fn, n_trials: int = 50) -> Tuple[Dict, float, Any]:
    """Run Bayesian optimization for a model.
    
    Each trial internally evaluates across all seeds for robust hyperparameter selection.
    """
    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=42)  # Fixed seed for reproducible optimization
    )
    
    study.optimize(objective_fn, n_trials=n_trials, show_progress_bar=True)
    
    best_params = study.best_params
    best_score = study.best_value
    
    return best_params, best_score, study


def run_optimization_for_encoding(encoding_name: str, X, y, n_trials: int = 50) -> Dict:
    """Run optimization for all models on a given encoding.
    
    Each trial evaluates across all seeds internally for robust hyperparameter selection.
    Hyperparameter ranges are automatically adapted based on the encoding type.
    """
    
    # Set encoding context for hyperparameter ranges
    set_encoding_context(encoding_name)
    
    print(f"\n{'='*60}")
    print(f"Optimizing for: {encoding_name} Encoding")
    print(f"Each trial evaluates across {len(SEEDS)} seeds: {SEEDS}")
    print(f"Hyperparameter ranges: adapted for {encoding_name}")
    print(f"{'='*60}")
    
    results = {}
    
    # 1. Logistic Regression
    print(f"\n[1/9] Logistic Regression ({n_trials} trials, each evaluated across {len(SEEDS)} seeds)...")
    objective = create_logistic_regression_objective(X, y)
    best_params, best_score, study = optimize_model("Logistic Regression", objective, n_trials)
    results['Logistic Regression'] = {
        'best_params': best_params,
        'mean_f1': best_score,
        'study': study
    }
    print(f"      F1 (mean across seeds): {best_score:.4f}")
    
    # 2. Linear Regression
    print(f"\n[2/9] Linear Regression ({n_trials} trials, each evaluated across {len(SEEDS)} seeds)...")
    objective = create_linear_regression_objective(X, y)
    best_params, best_score, study = optimize_model("Linear Regression", objective, n_trials)
    results['Linear Regression'] = {
        'best_params': best_params,
        'mean_f1': best_score,
        'study': study
    }
    print(f"      F1 (mean across seeds): {best_score:.4f}")
    
    # 3. SVM (RBF)
    print(f"\n[3/9] SVM (RBF) ({n_trials} trials, each evaluated across {len(SEEDS)} seeds)...")
    objective = create_svm_rbf_objective(X, y)
    best_params, best_score, study = optimize_model("SVM (RBF)", objective, n_trials)
    results['SVM (RBF)'] = {
        'best_params': best_params,
        'mean_f1': best_score,
        'study': study
    }
    print(f"      F1 (mean across seeds): {best_score:.4f}")
    
    # 4. SVM (Linear)
    print(f"\n[4/9] SVM (Linear) ({n_trials} trials, each evaluated across {len(SEEDS)} seeds)...")
    objective = create_svm_linear_objective(X, y)
    best_params, best_score, study = optimize_model("SVM (Linear)", objective, n_trials)
    results['SVM (Linear)'] = {
        'best_params': best_params,
        'mean_f1': best_score,
        'study': study
    }
    print(f"      F1 (mean across seeds): {best_score:.4f}")
    
    # 5. Random Forest
    print(f"\n[5/9] Random Forest ({n_trials} trials, each evaluated across {len(SEEDS)} seeds)...")
    objective = create_random_forest_objective(X, y)
    best_params, best_score, study = optimize_model("Random Forest", objective, n_trials)
    results['Random Forest'] = {
        'best_params': best_params,
        'mean_f1': best_score,
        'study': study
    }
    print(f"      F1 (mean across seeds): {best_score:.4f}")
    
    # 6. LightGBM
    print(f"\n[6/9] LightGBM ({n_trials} trials, each evaluated across {len(SEEDS)} seeds)...")
    objective = create_lightgbm_objective(X, y)
    best_params, best_score, study = optimize_model("LightGBM", objective, n_trials)
    results['LightGBM'] = {
        'best_params': best_params,
        'mean_f1': best_score,
        'study': study
    }
    print(f"      F1 (mean across seeds): {best_score:.4f}")
    
    # 7. KNN
    print(f"\n[7/9] KNN ({n_trials} trials, each evaluated across {len(SEEDS)} seeds)...")
    objective = create_knn_objective(X, y)
    best_params, best_score, study = optimize_model("KNN", objective, n_trials)
    results['KNN'] = {
        'best_params': best_params,
        'mean_f1': best_score,
        'study': study
    }
    print(f"      F1 (mean across seeds): {best_score:.4f}")
    
    # 8. Gaussian Process
    print(f"\n[8/9] Gaussian Process ({n_trials} trials, each evaluated across {len(SEEDS)} seeds)...")
    objective = create_gp_classifier_objective(X, y)
    best_params, best_score, study = optimize_model("Gaussian Process", objective, n_trials)
    results['Gaussian Process'] = {
        'best_params': best_params,
        'mean_f1': best_score,
        'study': study
    }
    print(f"      F1 (mean across seeds): {best_score:.4f}")
    
    # 9. Neural Network (with scaling)
    print(f"\n[9/9] Neural Network ({n_trials} trials, each evaluated across {len(SEEDS)} seeds)...")
    objective = create_neural_network_objective(X, y, use_scaling=True)
    best_params, best_score, study = optimize_model("Neural Network", objective, n_trials)
    
    # Reconstruct hidden layers from best params
    n_layers = best_params['n_layers']
    hidden_layers = [best_params[f'hidden_size_{i}'] for i in range(n_layers)]
    best_params['hidden_layers'] = hidden_layers
    
    results['Neural Network'] = {
        'best_params': best_params,
        'mean_f1': best_score,
        'study': study
    }
    print(f"      F1 (mean across seeds): {best_score:.4f}")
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
        'Random Forest': {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 2},
        'LightGBM': {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1},
        'KNN': {'n_neighbors': 5, 'weights': 'uniform', 'metric': 'euclidean'},
        'Gaussian Process': {'kernel_type': 'rbf', 'length_scale': 1.0},
        'Neural Network': {'learning_rate': 0.0001, 'epochs': 100, 'batch_size': 64, 
                          'hidden_layers': [128, 64, 32], 'dropout_rate': 0.0, 
                          'activation': 'relu', 'weight_decay': 0.0}
    },
    'One-Hot': {
        'Logistic Regression': {'C': 1, 'penalty': 'l2', 'solver': 'newton-cg'},
        'Linear Regression': {'alpha': 1.0},
        'SVM (RBF)': {'C': 100, 'gamma': 'auto'},
        'SVM (Linear)': {'C': 1.0},
        'Random Forest': {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 2},
        'LightGBM': {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1},
        'KNN': {'n_neighbors': 5, 'weights': 'uniform', 'metric': 'euclidean'},
        'Gaussian Process': {'kernel_type': 'rbf', 'length_scale': 1.0},
        'Neural Network': {'learning_rate': 0.001, 'epochs': 200, 'batch_size': 64,
                          'hidden_layers': [128, 64, 32], 'dropout_rate': 0.0,
                          'activation': 'relu', 'weight_decay': 0.0}
    },
    'Full Sequence': {
        'Logistic Regression': {'C': 0.01, 'penalty': 'l2', 'solver': 'newton-cg'},
        'Linear Regression': {'alpha': 1.0},
        'SVM (RBF)': {'C': 100, 'gamma': 'auto'},
        'SVM (Linear)': {'C': 0.1},
        'Random Forest': {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 2},
        'LightGBM': {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1},
        'KNN': {'n_neighbors': 5, 'weights': 'uniform', 'metric': 'euclidean'},
        'Gaussian Process': {'kernel_type': 'rbf', 'length_scale': 1.0},
        'Neural Network': {'learning_rate': 0.0001, 'epochs': 200, 'batch_size': 32,
                          'hidden_layers': [128, 64, 32], 'dropout_rate': 0.0,
                          'activation': 'relu', 'weight_decay': 0.0}
    }
}

# Current F1 scores from model_comparison.py results
# New models (RF, LightGBM, KNN, GP) set to None - will be computed during optimization
CURRENT_F1_SCORES = {
    'Ordinal': {
        'Logistic Regression': 0.402,
        'Linear Regression': 0.366,
        'SVM (RBF)': 0.556,
        'SVM (Linear)': 0.421,
        'Random Forest': None,  # New model - no baseline
        'LightGBM': None,  # New model - no baseline
        'KNN': None,  # New model - no baseline
        'Gaussian Process': None,  # New model - no baseline
        'Neural Network': 0.388
    },
    'One-Hot': {
        'Logistic Regression': 0.460,
        'Linear Regression': 0.430,
        'SVM (RBF)': 0.552,
        'SVM (Linear)': 0.317,
        'Random Forest': None,  # New model - no baseline
        'LightGBM': None,  # New model - no baseline
        'KNN': None,  # New model - no baseline
        'Gaussian Process': None,  # New model - no baseline
        'Neural Network': 0.477
    },
    'Full Sequence': {
        'Logistic Regression': 0.533,
        'Linear Regression': 0.511,
        'SVM (RBF)': 0.591,
        'SVM (Linear)': 0.558,
        'Random Forest': None,  # New model - no baseline
        'LightGBM': None,  # New model - no baseline
        'KNN': None,  # New model - no baseline
        'Gaussian Process': None,  # New model - no baseline
        'Neural Network': 0.530
    }
}


# %%
# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_optimization_comparison(all_results: Dict, output_dir: str):
    """Generate comparison plots for current vs optimized hyperparameters."""
    
    encodings = ['Ordinal', 'One-Hot', 'Full Sequence']
    models = ['Logistic Regression', 'Linear Regression', 'SVM (RBF)', 'SVM (Linear)', 
              'Random Forest', 'LightGBM', 'KNN', 'Gaussian Process', 'Neural Network']
    
    # Plot 1: Grouped bar chart by encoding (only models with baselines)
    models_with_baseline = [m for m in models if CURRENT_F1_SCORES['Ordinal'][m] is not None]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, encoding in enumerate(encodings):
        ax = axes[idx]
        
        x = np.arange(len(models_with_baseline))
        width = 0.35
        
        current_scores = [CURRENT_F1_SCORES[encoding][m] for m in models_with_baseline]
        optimized_scores = [all_results[encoding][m]['mean_f1'] for m in models_with_baseline]
        
        bars1 = ax.bar(x - width/2, current_scores, width, label='Current', 
                       color='steelblue', alpha=0.7)
        bars2 = ax.bar(x + width/2, optimized_scores, width, label='Optimized (mean across seeds)', 
                       color='darkorange', alpha=0.7)
        
        ax.set_xlabel('')
        ax.set_ylabel('F1 Score' if idx == 0 else '')
        ax.set_title(f'{encoding} Encoding', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(' ', '\n') for m in models_with_baseline], fontsize=9)
        ax.set_ylim(0, 0.8)
        ax.legend(loc='upper right')
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        
        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
        for i, bar in enumerate(bars2):
            height = optimized_scores[i]
            ax.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'hyperparameter_comparison.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"\nComparison plot saved to: {fig_path}")
    plt.show()
    
    # Plot 2: All models F1 scores (optimized only for new models)
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    for idx, encoding in enumerate(encodings):
        ax = axes[idx]
        
        x = np.arange(len(models))
        optimized_scores = [all_results[encoding][m]['mean_f1'] for m in models]
        
        # Color bars differently for new vs existing models
        colors = ['darkorange' if CURRENT_F1_SCORES[encoding][m] is not None else 'forestgreen' 
                  for m in models]
        
        bars = ax.bar(x, optimized_scores, color=colors, alpha=0.7)
        
        ax.set_xlabel('')
        ax.set_ylabel('F1 Score' if idx == 0 else '')
        ax.set_title(f'{encoding} Encoding', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(' ', '\n') for m in models], fontsize=8, rotation=45, ha='right')
        ax.set_ylim(0, 0.8)
        ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=8)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='darkorange', alpha=0.7, label='Existing models (optimized)'),
                       Patch(facecolor='forestgreen', alpha=0.7, label='New models')]
    fig.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(0.99, 0.99))
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'all_models_comparison.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"All models comparison saved to: {fig_path}")
    plt.show()
    
    # Plot 3: Improvement heatmap (only for models with baselines)
    fig, ax = plt.subplots(figsize=(10, 6))
    
    improvement_data = []
    for encoding in encodings:
        row = []
        for model in models_with_baseline:
            current = CURRENT_F1_SCORES[encoding][model]
            optimized = all_results[encoding][model]['mean_f1']
            improvement = optimized - current
            row.append(improvement)
        improvement_data.append(row)
    
    improvement_df = pd.DataFrame(improvement_data, index=encodings, columns=models_with_baseline)
    
    sns.heatmap(improvement_df, annot=True, fmt='.3f', cmap='RdYlGn', center=0,
                ax=ax, cbar_kws={'label': 'F1 Improvement'})
    ax.set_title('F1 Score Improvement (Optimized - Current)', fontsize=12, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('')
    
    plt.tight_layout()
    fig_path = os.path.join(output_dir, 'improvement_heatmap.png')
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    print(f"Improvement heatmap saved to: {fig_path}")
    plt.show()
    
    return None


def plot_optimization_history(all_results: Dict, output_dir: str):
    """Plot optimization history for each model."""
    
    encodings = ['Ordinal', 'One-Hot', 'Full Sequence']
    models = ['Logistic Regression', 'Linear Regression', 'SVM (RBF)', 'SVM (Linear)', 
              'Random Forest', 'LightGBM', 'KNN', 'Gaussian Process', 'Neural Network']
    
    fig, axes = plt.subplots(3, 9, figsize=(36, 12))
    
    for row_idx, encoding in enumerate(encodings):
        for col_idx, model in enumerate(models):
            ax = axes[row_idx, col_idx]
            
            study = all_results[encoding][model]['study']
            
            # Get optimization history
            trials = study.trials
            values = [t.value for t in trials if t.value is not None]
            best_values = np.maximum.accumulate(values)
            
            ax.plot(range(len(values)), values, 'o-', alpha=0.3, markersize=3, label='Trial')
            ax.plot(range(len(best_values)), best_values, 'r-', linewidth=2, label='Best')
            
            if row_idx == 0:
                ax.set_title(model.replace(' ', '\n'), fontsize=9, fontweight='bold')
            if col_idx == 0:
                ax.set_ylabel(f'{encoding}\nF1 Score', fontsize=10)
            if row_idx == 2:
                ax.set_xlabel('Trial')
            
            ax.set_ylim(0, 0.8)
            
            if row_idx == 0 and col_idx == 8:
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
    models = ['Logistic Regression', 'Linear Regression', 'SVM (RBF)', 'SVM (Linear)', 
              'Random Forest', 'LightGBM', 'KNN', 'Gaussian Process', 'Neural Network']
    
    report_lines = []
    report_lines.append("=" * 90)
    report_lines.append("HYPERPARAMETER OPTIMIZATION REPORT (Robust Multi-Seed Evaluation)")
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"Seeds used per trial: {SEEDS}")
    report_lines.append("Each trial's score = mean F1 across all seeds (robust selection)")
    report_lines.append("=" * 90)
    
    report_lines.append("\n\n## SUMMARY: F1 SCORE COMPARISON\n")
    report_lines.append("-" * 90)
    
    # Summary table
    header = f"{'Model':<25} | {'Encoding':<15} | {'Current':<10} | {'Optimized':<10} | {'Δ':<10}"
    report_lines.append(header)
    report_lines.append("-" * 90)
    
    improvements = []
    
    for encoding in encodings:
        for model in models:
            current = CURRENT_F1_SCORES[encoding][model]
            optimized = all_results[encoding][model]['mean_f1']
            
            if current is not None:
                delta = optimized - current
                improvements.append(delta)
                delta_str = f"+{delta:.3f}" if delta >= 0 else f"{delta:.3f}"
                current_str = f"{current:.3f}"
            else:
                delta_str = "NEW"
                current_str = "N/A"
            
            report_lines.append(f"{model:<25} | {encoding:<15} | {current_str:<10} | {optimized:<10.3f} | {delta_str:<10}")
    
    report_lines.append("-" * 90)
    if improvements:
        avg_improvement = np.mean(improvements)
        report_lines.append(f"{'AVG IMPROVEMENT (existing)':<25} | {'':<15} | {'':<10} | {'':<10} | {avg_improvement:+.3f}")
    
    # Best hyperparameters per encoding
    report_lines.append("\n\n## OPTIMIZED HYPERPARAMETERS\n")
    report_lines.append("Note: These hyperparameters are robust - each was selected by optimizing")
    report_lines.append(f"      mean F1 across {len(SEEDS)} different random seeds per trial.")
    
    for encoding in encodings:
        report_lines.append(f"\n### {encoding} Encoding\n")
        report_lines.append("-" * 60)
        
        for model in models:
            params = all_results[encoding][model]['best_params']
            f1 = all_results[encoding][model]['mean_f1']
            
            report_lines.append(f"\n**{model}** (F1 = {f1:.4f})")
            for key, value in params.items():
                if not key.startswith('hidden_size_'):  # Skip individual layer sizes
                    report_lines.append(f"  - {key}: {value}")
    
    # Recommendations
    report_lines.append("\n\n## RECOMMENDATIONS\n")
    report_lines.append("-" * 60)
    
    for encoding in encodings:
        best_model = max(models, key=lambda m: all_results[encoding][m]['mean_f1'])
        f1 = all_results[encoding][best_model]['mean_f1']
        report_lines.append(f"\n{encoding}: Use **{best_model}** (F1 = {f1:.4f})")
    
    # Overall best
    overall_best = None
    overall_best_f1 = 0
    for encoding in encodings:
        for model in models:
            f1 = all_results[encoding][model]['mean_f1']
            if f1 > overall_best_f1:
                overall_best_f1 = f1
                overall_best = (model, encoding)
    
    report_lines.append(f"\n**Overall Best**: {overall_best[0]} with {overall_best[1]} encoding (F1 = {overall_best_f1:.4f})")
    
    # Write report
    report_text = '\n'.join(report_lines)
    report_path = os.path.join(output_dir, 'optimization_report.txt')
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"\nReport saved to: {report_path}")
    print("\n" + report_text)
    
    return report_text


def save_best_hyperparameters(all_results: Dict, output_dir: str):
    """Save best hyperparameters to JSON file."""
    
    encodings = ['Ordinal', 'One-Hot', 'Full Sequence']
    models = ['Logistic Regression', 'Linear Regression', 'SVM (RBF)', 'SVM (Linear)', 
              'Random Forest', 'LightGBM', 'KNN', 'Gaussian Process', 'Neural Network']
    
    # Prepare serializable results (remove study objects)
    serializable_results = {
        'metadata': {
            'seeds': SEEDS,
            'n_seeds': len(SEEDS),
            'evaluation_method': 'Each trial evaluated as mean F1 across all seeds (robust selection)',
            'generated': datetime.now().isoformat()
        },
        'results': {}
    }
    
    for encoding in encodings:
        serializable_results['results'][encoding] = {}
        for model in models:
            serializable_results['results'][encoding][model] = {
                'best_params': all_results[encoding][model]['best_params'],
                'mean_f1': float(all_results[encoding][model]['mean_f1'])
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
    """Main function to run the hyperparameter optimization experiment.
    
    Each trial evaluates across all seeds for robust hyperparameter selection.
    """
    
    # Get paths
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    experiments_dir = os.path.dirname(__file__)
    
    print("=" * 80)
    print("HYPERPARAMETER OPTIMIZATION EXPERIMENT (Robust Multi-Seed)")
    print("=" * 80)
    print(f"\nMethod: Bayesian Optimization (TPE)")
    print(f"Trials per model: {n_trials}")
    print(f"Seeds evaluated per trial: {SEEDS}")
    print(f"Each trial score = mean F1 across {len(SEEDS)} seeds")
    print(f"Validation: 10-fold Stratified CV (per seed)")
    print(f"Metric: F1 macro (averaged across seeds)")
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
    N_TRIALS = 100
    
    results = run_experiment(n_trials=N_TRIALS)
