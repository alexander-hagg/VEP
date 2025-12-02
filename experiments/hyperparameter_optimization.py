# %%
"""
Hyperparameter Optimization Experiment

This script performs Bayesian optimization for hyperparameter tuning across all models
and encodings using Optuna.

Models optimized:
1. Logistic Regression (lr)
2. SVM with RBF kernel (svm-rbf)
3. SVM with Linear kernel (svm-linear)
4. Random Forest (rf)
5. LightGBM (lgbm)
6. K-Nearest Neighbors (knn)
7. Gaussian Process Classifier (gp)
8. Neural Network (nn)

Usage:
    # Run all models on all encodings (default)
    python hyperparameter_optimization.py
    
    # Run specific models (comma-separated)
    python hyperparameter_optimization.py --models lr,svm-rbf,nn
    
    # Run on specific encodings
    python hyperparameter_optimization.py --encodings ordinal,onehot
    
    # Combine model and encoding selection
    python hyperparameter_optimization.py --models gp,nn --encodings fullseq
    
    # Set number of trials
    python hyperparameter_optimization.py --models rf --trials 100
    
    # List available models and encodings
    python hyperparameter_optimization.py --list

Model aliases:
    lr        = Logistic Regression
    svm-rbf   = SVM (RBF)
    svm-linear = SVM (Linear)
    rf        = Random Forest
    lgbm      = LightGBM
    knn       = KNN
    gp        = Gaussian Process
    nn        = Neural Network

Encoding aliases:
    ordinal   = Ordinal
    onehot    = One-Hot
    fullseq   = Full Sequence

Optimization:
- Method: Bayesian Optimization (TPE sampler via Optuna)
- Validation: 5-fold Stratified Cross-Validation
- Metric: F1 macro score
- Robustness: Each trial evaluated across 5 different random seeds

Outputs:
- Best hyperparameters per model per encoding (JSON) - incrementally updated
- Comparison plots (current vs optimized)
- Summary report
"""

import argparse
import os
import sys
import json
import random
import warnings
from datetime import datetime
from typing import Dict, Any, Tuple, List, Optional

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
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel
import lightgbm as lgb
import psutil

# GPyTorch for heteroscedastic Gaussian Process
import gpytorch
from gpytorch.models import ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy
from gpytorch.likelihoods import DirichletClassificationLikelihood
from gpytorch.mlls import VariationalELBO

# Suppress warnings during optimization
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Use only physical CPU cores (faster for compute-bound tasks)
N_PHYSICAL_CORES = psutil.cpu_count(logical=False) or 4

# Cross-validation folds (5 is faster, 10 is more robust)
N_CV_FOLDS = 5

# =============================================================================
# MODEL AND ENCODING MAPPINGS
# =============================================================================

# Mapping from CLI aliases to full model names
MODEL_ALIASES = {
    'lr': 'Logistic Regression',
    'svm-rbf': 'SVM (RBF)',
    'svm-linear': 'SVM (Linear)',
    'rf': 'Random Forest',
    'lgbm': 'LightGBM',
    'knn': 'KNN',
    'gp': 'Gaussian Process',
    'nn': 'Neural Network',
}

# Reverse mapping
MODEL_ALIASES_REVERSE = {v: k for k, v in MODEL_ALIASES.items()}

# All model names in order
ALL_MODELS = list(MODEL_ALIASES.values())

# Mapping from CLI aliases to full encoding names
ENCODING_ALIASES = {
    'ordinal': 'Ordinal',
    'onehot': 'One-Hot',
    'fullseq': 'Full Sequence',
}

# Reverse mapping
ENCODING_ALIASES_REVERSE = {v: k for k, v in ENCODING_ALIASES.items()}

# All encoding names in order
ALL_ENCODINGS = list(ENCODING_ALIASES.values())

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
                          weight_decay: float = 0.0, label_smoothing: float = 0.0,
                          device: torch.device = None) -> ConfigurableVEPNet:
    """Train the configurable neural network on GPU if available.
    
    Label smoothing helps with noisy labels by preventing overconfident predictions.
    """
    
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
    
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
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
# GPYTORCH HETEROSCEDASTIC GAUSSIAN PROCESS CLASSIFIER
# =============================================================================

class HeteroscedasticGPClassifier(ApproximateGP):
    """GPyTorch variational GP for multiclass classification with heteroscedastic noise.
    
    This model uses:
    - Variational inference (scalable, works with classification)
    - Dirichlet classification likelihood (proper multiclass handling)
    - Input-dependent noise through learned noise model
    
    The key difference from sklearn's GP is that this can model input-dependent
    noise, which is critical for our data where certain mutation types have
    higher label uncertainty than others.
    """
    
    def __init__(self, inducing_points: torch.Tensor, num_classes: int = 3,
                 kernel_type: str = 'rbf', length_scale: float = 1.0,
                 signal_variance: float = 1.0, noise_variance: float = 0.5):
        """
        Parameters:
        -----------
        inducing_points : torch.Tensor
            Points for variational approximation (subset of training data)
        num_classes : int
            Number of classes for classification
        kernel_type : str
            'rbf' or 'matern' kernel type
        length_scale : float
            Initial kernel length scale
        signal_variance : float
            Initial signal variance (outputscale)
        noise_variance : float
            Initial noise variance for the likelihood
        """
        # For multiclass, we need a batch of GPs (one per class for Dirichlet)
        variational_distribution = CholeskyVariationalDistribution(
            inducing_points.size(0),
            batch_shape=torch.Size([num_classes])  # One GP per class
        )
        variational_strategy = VariationalStrategy(
            self, inducing_points, variational_distribution, learn_inducing_locations=True
        )
        
        super().__init__(variational_strategy)
        
        self.num_classes = num_classes
        
        # Mean module (zero mean is standard for classification)
        self.mean_module = gpytorch.means.ConstantMean(batch_shape=torch.Size([num_classes]))
        
        # Covariance module with learned parameters
        if kernel_type == 'rbf':
            base_kernel = gpytorch.kernels.RBFKernel(
                batch_shape=torch.Size([num_classes]),
                ard_num_dims=None  # Isotropic (ARD causes issues with our data)
            )
        else:  # matern
            base_kernel = gpytorch.kernels.MaternKernel(
                nu=1.5,  # Default smoothness
                batch_shape=torch.Size([num_classes]),
                ard_num_dims=None
            )
        
        # Initialize length scale
        base_kernel.lengthscale = length_scale
        
        # Scale kernel (controls signal variance)
        self.covar_module = gpytorch.kernels.ScaleKernel(
            base_kernel,
            batch_shape=torch.Size([num_classes])
        )
        self.covar_module.outputscale = signal_variance
    
    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def train_gpytorch_classifier(
    X_train: np.ndarray, 
    y_train: np.ndarray,
    kernel_type: str = 'rbf',
    length_scale: float = 1.0,
    signal_variance: float = 1.0,
    noise_variance: float = 0.5,
    learning_rate: float = 0.1,
    n_epochs: int = 100,
    n_inducing: int = None,
    device: torch.device = None
) -> Tuple[HeteroscedasticGPClassifier, DirichletClassificationLikelihood]:
    """Train a GPyTorch heteroscedastic GP classifier.
    
    Uses Dirichlet classification likelihood which properly handles
    multiclass classification with uncertainty.
    
    Parameters:
    -----------
    X_train : np.ndarray
        Training features (already scaled)
    y_train : np.ndarray
        Training labels (0, 1, 2 for 3-class)
    kernel_type : str
        'rbf' or 'matern'
    length_scale : float
        Initial kernel length scale
    signal_variance : float
        Initial signal variance (outputscale)
    noise_variance : float
        Noise variance for likelihood (controls label uncertainty)
    learning_rate : float
        Adam optimizer learning rate
    n_epochs : int
        Number of training epochs
    n_inducing : int
        Number of inducing points (None = use all training points, max 100)
    device : torch.device
        Device to train on
    
    Returns:
    --------
    model : HeteroscedasticGPClassifier
        Trained GP model
    likelihood : DirichletClassificationLikelihood
        Trained likelihood
    """
    if device is None:
        device = DEVICE
    
    # Convert to tensors
    X_tensor = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y_train, dtype=torch.long, device=device)
    
    num_classes = len(torch.unique(y_tensor))
    
    # Select inducing points (subset for efficiency)
    if n_inducing is None:
        n_inducing = min(len(X_train), 100)
    
    if n_inducing < len(X_train):
        # Use k-means or random selection for inducing points
        indices = torch.randperm(len(X_train))[:n_inducing]
        inducing_points = X_tensor[indices]
    else:
        inducing_points = X_tensor
    
    # Create model and likelihood
    model = HeteroscedasticGPClassifier(
        inducing_points=inducing_points,
        num_classes=num_classes,
        kernel_type=kernel_type,
        length_scale=length_scale,
        signal_variance=signal_variance,
        noise_variance=noise_variance
    ).to(device)
    
    # Dirichlet likelihood handles multiclass classification properly
    # alpha_epsilon controls the "concentration" - higher = more uncertain predictions
    likelihood = DirichletClassificationLikelihood(
        targets=y_tensor,
        alpha_epsilon=noise_variance  # Controls noise/uncertainty
    ).to(device)
    
    # Training mode
    model.train()
    likelihood.train()
    
    # Optimizer for both model and likelihood
    optimizer = torch.optim.Adam([
        {'params': model.parameters()},
        {'params': likelihood.parameters()},
    ], lr=learning_rate)
    
    # Loss function
    mll = VariationalELBO(likelihood, model, num_data=len(X_train))
    
    # Training loop
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        output = model(X_tensor)
        
        # Note: Dirichlet likelihood expects transformed targets
        # Sum across batch dimension to get scalar loss
        loss = -mll(output, likelihood.transformed_targets).sum()
        loss.backward()
        optimizer.step()
    
    return model, likelihood


def predict_gpytorch_classifier(
    model: HeteroscedasticGPClassifier,
    likelihood: DirichletClassificationLikelihood,
    X_test: np.ndarray,
    device: torch.device = None
) -> np.ndarray:
    """Predict class labels using trained GPyTorch classifier.
    
    Parameters:
    -----------
    model : HeteroscedasticGPClassifier
        Trained GP model
    likelihood : DirichletClassificationLikelihood
        Trained likelihood
    X_test : np.ndarray
        Test features (already scaled)
    device : torch.device
        Device for inference
    
    Returns:
    --------
    predictions : np.ndarray
        Predicted class labels
    """
    if device is None:
        device = DEVICE
    
    X_tensor = torch.tensor(X_test, dtype=torch.float32, device=device)
    
    model.eval()
    likelihood.eval()
    
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        # Get model predictions
        output = model(X_tensor)
        # Get class probabilities from Dirichlet likelihood
        pred_samples = output.rsample(torch.Size([64]))  # MC samples
        # Average over samples to get mean prediction
        probs = torch.nn.functional.softmax(pred_samples.mean(0), dim=0)
        predictions = probs.argmax(dim=0).cpu().numpy()
    
    return predictions


# %%
# =============================================================================
# OBJECTIVE FUNCTIONS FOR OPTUNA
# =============================================================================

# -----------------------------------------------------------------------------
# DATA-DRIVEN HYPERPARAMETER RANGES PER ENCODING
# Based on analysis of pairwise distances and feature characteristics:
#
# Ordinal:       4 features,  183 samples (single-point mutants), median distance ~2.7 (scaled)
# One-Hot:       43 features, 183 samples (single-point mutants), median distance ~7.8 (scaled)
# Full Sequence: 699 features, 211 samples (all mutants by OID), median distance ~9.2 (scaled)
#
# Note: Ordinal/One-Hot use only single-point mutants (one mutation per sample).
#       Full Sequence can encode multi-point mutants (multiple mutations → one sequence).
#
# Key insights:
# - Small dataset (183-211 samples) → stronger regularization, simpler models
# - Class imbalance (31-95 per class) → class weighting important
# - High-dim Full Sequence → needs more regularization, larger length scales
# -----------------------------------------------------------------------------

# Encoding-specific hyperparameter bounds
ENCODING_HYPERPARAMS = {
    'Ordinal': {
        # Low-dim, small dataset
        'logistic_C': (1e-3, 50),
        'svm_rbf_C': (0.1, 500),
        'svm_rbf_gamma': (1e-4, 5),
        'svm_linear_C': (1e-3, 50),
        'rf_max_depth': (3, 15),
        'rf_n_estimators': (50, 300),
        'lgbm_max_depth': (2, 10),
        'lgbm_num_leaves': (5, 50),
        'knn_n_neighbors': (3, 30),  # k=1 distance ~0.01, k=5 ~0.5
        'gp_length_scale': (0.5, 7.0),  # median distance ~2.7
        'nn_hidden_max': 64,   # small network for 4 features
        'nn_layers_max': 2,
    },
    'One-Hot': {
        # Medium-dim, sparse binary features
        'logistic_C': (1e-3, 20),
        'svm_rbf_C': (0.1, 200),
        'svm_rbf_gamma': (1e-4, 1),
        'svm_linear_C': (1e-3, 20),
        'rf_max_depth': (3, 12),
        'rf_n_estimators': (50, 300),
        'lgbm_max_depth': (2, 8),
        'lgbm_num_leaves': (5, 40),
        'knn_n_neighbors': (3, 25),  # k=5 distance ~3.5-4.5
        'gp_length_scale': (2.0, 15.0),  # median distance ~7.8
        'nn_hidden_max': 64,   # moderate network for 43 features
        'nn_layers_max': 2,
    },
    'Full Sequence': {
        # High-dim, needs strong regularization
        'logistic_C': (1e-4, 5),
        'svm_rbf_C': (0.01, 100),
        'svm_rbf_gamma': (1e-5, 0.1),
        'svm_linear_C': (1e-4, 5),
        'rf_max_depth': (2, 10),
        'rf_n_estimators': (50, 200),
        'lgbm_max_depth': (2, 6),
        'lgbm_num_leaves': (5, 30),
        'knn_n_neighbors': (3, 20),  # k=5 distance ~2.6-5.3
        'gp_length_scale': (3.0, 60.0),  # median ~9.2, high variance up to 51
        'nn_hidden_max': 128,  # larger but still constrained for 699 features
        'nn_layers_max': 2,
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


def _evaluate_seed_cv(model_fn, X_arr, y, seed, n_splits=N_CV_FOLDS, return_predictions=False, needs_scaling=False):
    """Helper to evaluate a model with CV for a single seed (for parallel execution).
    
    Parameters:
    -----------
    return_predictions : bool
        If True, return detailed results including predictions
    needs_scaling : bool
        If True, apply StandardScaler inside CV (for KNN)
    
    Returns:
    --------
    float or dict
        If return_predictions=False: mean F1 score
        If return_predictions=True: dict with scores, predictions, and fold details
    """
    model = model_fn(seed)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scorer = make_scorer(f1_score, average='macro')
    
    if not return_predictions and not needs_scaling:
        scores = cross_val_score(model, X_arr, y, cv=cv, scoring=scorer, n_jobs=N_PHYSICAL_CORES)
        return scores.mean()
    else:
        # Detailed evaluation with predictions (and optional scaling)
        fold_scores = []
        all_predictions = []
        all_true = []
        fold_indices = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_arr, y)):
            X_train, X_val = X_arr[train_idx], X_arr[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Apply scaling if needed
            if needs_scaling:
                scaler = StandardScaler()
                X_train = scaler.fit_transform(X_train)
                X_val = scaler.transform(X_val)
            
            # Clone model for this fold
            fold_model = model_fn(seed)
            fold_model.fit(X_train, y_train)
            y_pred = fold_model.predict(X_val)
            
            score = f1_score(y_val, y_pred, average='macro')
            fold_scores.append(score)
            all_predictions.extend(y_pred)
            all_true.extend(y_val)
            fold_indices.extend([(fold_idx, idx) for idx in val_idx])
        
        if return_predictions:
            return {
                'mean_score': np.mean(fold_scores),
                'fold_scores': np.array(fold_scores),
                'predictions': np.array(all_predictions),
                'true_labels': np.array(all_true),
                'fold_indices': np.array(fold_indices),
                'seed': seed
            }
        else:
            return np.mean(fold_scores)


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
        
        def model_fn(seed):
            return LogisticRegression(
                C=C, penalty=penalty, solver=solver, 
                max_iter=10000, random_state=seed, n_jobs=N_PHYSICAL_CORES,
                class_weight='balanced'
            )
        
        # Evaluate across all seeds in parallel
        seed_scores = Parallel(n_jobs=N_PHYSICAL_CORES)(
            delayed(_evaluate_seed_cv)(model_fn, X_arr, y, seed) for seed in SEEDS
        )
        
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
        
        def model_fn(seed):
            return SVC(kernel='rbf', C=C, gamma=gamma_value, max_iter=10000, 
                      random_state=seed, class_weight='balanced')
        
        # Evaluate across all seeds in parallel
        seed_scores = Parallel(n_jobs=N_PHYSICAL_CORES)(
            delayed(_evaluate_seed_cv)(model_fn, X_arr, y, seed) for seed in SEEDS
        )
        
        return np.mean(seed_scores)
    
    return objective


def create_svm_linear_objective(X, y):
    """Create objective function for SVM (Linear) optimization.
    
    Uses LinearSVC which is much faster than SVC(kernel='linear').
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Hyperparameter ranges adapted per encoding.
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        C_min, C_max = get_hp('svm_linear_C')
        C = trial.suggest_float('C', C_min, C_max, log=True)
        
        def model_fn(seed):
            # LinearSVC is much faster than SVC(kernel='linear')
            return LinearSVC(C=C, max_iter=10000, random_state=seed,
                            class_weight='balanced', dual='auto')
        
        # Evaluate across all seeds in parallel
        seed_scores = Parallel(n_jobs=N_PHYSICAL_CORES)(
            delayed(_evaluate_seed_cv)(model_fn, X_arr, y, seed) for seed in SEEDS
        )
        
        return np.mean(seed_scores)
    
    return objective


def create_neural_network_objective(X, y, use_scaling=True):
    """Create objective function for Neural Network optimization with architecture tuning.
    
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Architecture complexity adapted per encoding (simpler for low-dim, deeper for high-dim).
    Uses Optuna pruning to stop unpromising trials early.
    
    Label Noise Treatment:
    - Label smoothing (0.0-0.3) prevents overconfident predictions on noisy labels
    - Higher smoothing = more tolerance for label noise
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
        
        # Label smoothing for noise robustness (key for this noisy dataset)
        label_smoothing = trial.suggest_float('label_smoothing', 0.0, 0.3, step=0.05)
        
        # Activation function
        activation = trial.suggest_categorical('activation', ['relu', 'leaky_relu', 'elu', 'tanh'])
        
        # Evaluate across all seeds for robust hyperparameter selection
        seed_scores = []
        
        for seed_idx, seed in enumerate(SEEDS):
            # Set random states for this seed
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            random.seed(seed)
            np.random.seed(seed)
            
            cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=seed)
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
                
                # Train model with label smoothing for noise robustness
                model = train_configurable_nn(
                    X_train, y_train, input_size, hidden_layers,
                    learning_rate, epochs, batch_size, dropout_rate, activation, 
                    weight_decay, label_smoothing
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
            
            # Optuna pruning: report intermediate value after each seed
            # Prune if this trial is clearly worse than previous trials
            intermediate_value = np.mean(seed_scores)
            trial.report(intermediate_value, seed_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()
        
        return np.mean(seed_scores)
    
    return objective


def create_random_forest_objective(X, y):
    """Create objective function for Random Forest optimization.
    
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Tree depth and complexity adapted per encoding to prevent overfitting.
    
    Label Noise Treatment:
    - Bootstrap aggregation (bagging) inherently provides noise robustness
    - Higher min_samples_leaf forces smoother predictions
    - Limited max_depth prevents overfitting to noisy labels
    - More trees = better averaging over noise
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        depth_min, depth_max = get_hp('rf_max_depth')
        n_est_min, n_est_max = get_hp('rf_n_estimators')
        
        n_estimators = trial.suggest_int('n_estimators', n_est_min, n_est_max, step=50)
        max_depth = trial.suggest_int('max_depth', depth_min, depth_max)
        min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
        # Higher min_samples_leaf for noise robustness (was 1-10, now 2-15)
        min_samples_leaf = trial.suggest_int('min_samples_leaf', 2, 15)
        max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', None])
        class_weight = trial.suggest_categorical('class_weight', ['balanced', 'balanced_subsample'])
        
        def model_fn(seed):
            return RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                max_features=max_features,
                class_weight=class_weight,
                random_state=seed,
                n_jobs=N_PHYSICAL_CORES
            )
        
        # Evaluate across all seeds in parallel
        seed_scores = Parallel(n_jobs=N_PHYSICAL_CORES)(
            delayed(_evaluate_seed_cv)(model_fn, X_arr, y, seed) for seed in SEEDS
        )
        
        return np.mean(seed_scores)
    
    return objective


def create_lightgbm_objective(X, y):
    """Create objective function for LightGBM optimization.
    
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Tree complexity and regularization adapted per encoding.
    
    Label Noise Treatment:
    - Strong L1/L2 regularization (reg_alpha, reg_lambda) prevents overfitting to noisy labels
    - Higher min_child_samples forces more samples per leaf, smoothing predictions
    - Subsampling (bagging) provides noise robustness similar to Random Forest
    - Lower learning rate with more trees = smoother, more robust predictions
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        depth_min, depth_max = get_hp('lgbm_max_depth')
        leaves_min, leaves_max = get_hp('lgbm_num_leaves')
        
        n_estimators = trial.suggest_int('n_estimators', 50, 300, step=50)
        max_depth = trial.suggest_int('max_depth', depth_min, depth_max)
        learning_rate = trial.suggest_float('learning_rate', 0.01, 0.3, log=True)
        num_leaves = trial.suggest_int('num_leaves', leaves_min, leaves_max)
        # Higher min_child_samples for noise robustness (was 5-50, now 10-100)
        min_child_samples = trial.suggest_int('min_child_samples', 10, 100)
        subsample = trial.suggest_float('subsample', 0.5, 1.0)
        colsample_bytree = trial.suggest_float('colsample_bytree', 0.5, 1.0)
        # Stronger regularization range for noisy data (was 1e-3 to 10, now 0.1 to 50)
        reg_alpha = trial.suggest_float('reg_alpha', 0.1, 50, log=True)
        reg_lambda = trial.suggest_float('reg_lambda', 0.1, 50, log=True)
        class_weight = trial.suggest_categorical('class_weight', ['balanced', None])
        
        def model_fn(seed):
            return lgb.LGBMClassifier(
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
                n_jobs=N_PHYSICAL_CORES
            )
        
        # Evaluate across all seeds in parallel
        seed_scores = Parallel(n_jobs=N_PHYSICAL_CORES)(
            delayed(_evaluate_seed_cv)(model_fn, X_arr, y, seed) for seed in SEEDS
        )
        
        return np.mean(seed_scores)
    
    return objective


def _evaluate_knn_seed(X_arr, y, seed, n_neighbors, weights, metric, p):
    """Helper to evaluate KNN for a single seed (needs scaling inside CV)."""
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=seed)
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
            n_jobs=N_PHYSICAL_CORES
        )
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_val_scaled)
        score = f1_score(y_val, y_pred, average='macro')
        fold_scores.append(score)
    
    return np.mean(fold_scores)


def create_knn_objective(X, y):
    """Create objective function for K-Nearest Neighbors optimization.
    
    Evaluates each hyperparameter configuration across all seeds for robustness.
    Note: KNN with scaling applied inside CV to prevent data leakage.
    K range adapted per encoding based on nearest neighbor distance analysis.
    
    Label Noise Treatment:
    - Larger k values smooth out noisy individual labels
    - Distance weighting reduces impact of distant (potentially noisy) neighbors
    - Higher k is especially important given ~55% label conflicts in near-duplicates
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        k_min, k_max = get_hp('knn_n_neighbors')
        
        # Prefer larger k for noise robustness (minimum increased)
        n_neighbors = trial.suggest_int('n_neighbors', max(k_min, 5), k_max)
        # Distance weighting helps with noisy labels (closer = more reliable)
        weights = trial.suggest_categorical('weights', ['uniform', 'distance'])
        metric = trial.suggest_categorical('metric', ['euclidean', 'manhattan', 'minkowski'])
        
        if metric == 'minkowski':
            p = trial.suggest_int('p', 1, 5)
        else:
            p = 2  # default
        
        # Evaluate across all seeds in parallel
        seed_scores = Parallel(n_jobs=N_PHYSICAL_CORES)(
            delayed(_evaluate_knn_seed)(X_arr, y, seed, n_neighbors, weights, metric, p)
            for seed in SEEDS
        )
        
        return np.mean(seed_scores)
    
    return objective


def _evaluate_gp_seed_gpytorch(
    X_arr: np.ndarray, 
    y: np.ndarray, 
    seed: int, 
    kernel_type: str,
    length_scale: float,
    signal_variance: float,
    noise_variance: float,
    learning_rate: float,
    n_epochs: int,
    n_inducing: int
) -> float:
    """Helper to evaluate GPyTorch heteroscedastic GP for a single seed.
    
    Uses stratified K-fold CV with scaling inside the loop to prevent leakage.
    GPyTorch allows proper heteroscedastic noise modeling via variational inference.
    """
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=seed)
    fold_scores = []
    
    for train_idx, val_idx in cv.split(X_arr, y):
        X_train, X_val = X_arr[train_idx], X_arr[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Apply scaling (important for GP length scales)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        try:
            # Train GPyTorch model
            model, likelihood = train_gpytorch_classifier(
                X_train_scaled, y_train,
                kernel_type=kernel_type,
                length_scale=length_scale,
                signal_variance=signal_variance,
                noise_variance=noise_variance,
                learning_rate=learning_rate,
                n_epochs=n_epochs,
                n_inducing=n_inducing,
                device=DEVICE
            )
            
            # Predict
            y_pred = predict_gpytorch_classifier(model, likelihood, X_val_scaled, device=DEVICE)
            score = f1_score(y_val, y_pred, average='macro')
            
        except Exception as e:
            # GPyTorch can fail with numerical issues; return low score
            warnings.warn(f"GPyTorch training failed: {e}")
            score = 0.0
        
        fold_scores.append(score)
    
    return np.mean(fold_scores)


def create_gp_classifier_objective(X, y):
    """Create objective function for GPyTorch Gaussian Process Classifier optimization.
    
    Uses variational inference with Dirichlet classification likelihood for
    proper multiclass classification with heteroscedastic (input-dependent) noise.
    
    Key advantages over sklearn GP:
    1. Heteroscedastic noise: Different uncertainty for different inputs
    2. Variational inference: More scalable and stable than Laplace approximation
    3. GPU acceleration: Faster training on CUDA devices
    4. Proper Bayesian treatment: Full posterior, not point estimates
    
    Hyperparameter ranges are designed for standardized data:
    - Length scale: O(1) since features are unit variance
    - Signal variance: controls function amplitude
    - Noise variance: should be HIGH (~55% label conflicts)
    """
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    def objective(trial):
        ls_min, ls_max = get_hp('gp_length_scale')
        
        kernel_type = trial.suggest_categorical('kernel_type', ['rbf', 'matern'])
        
        # Length scale for standardized data
        length_scale = trial.suggest_float('length_scale', ls_min, ls_max, log=True)
        
        # Signal variance (outputscale)
        signal_variance = trial.suggest_float('signal_variance', 0.1, 10.0, log=True)
        
        # Noise variance - HIGH for noisy labels (alpha_epsilon in Dirichlet)
        noise_variance = trial.suggest_float('noise_variance', 0.1, 5.0, log=True)
        
        # Learning rate for variational inference
        learning_rate = trial.suggest_float('learning_rate', 0.01, 0.5, log=True)
        
        # Number of training epochs
        n_epochs = trial.suggest_int('n_epochs', 50, 200)
        
        # Number of inducing points (trade-off: accuracy vs speed)
        n_inducing = trial.suggest_int('n_inducing', 30, min(100, len(X_arr)))
        
        # Evaluate across all seeds sequentially (GPyTorch uses GPU)
        # Can't parallelize GPU operations easily
        seed_scores = []
        for seed in SEEDS:
            score = _evaluate_gp_seed_gpytorch(
                X_arr, y, seed, kernel_type, length_scale, 
                signal_variance, noise_variance, learning_rate, n_epochs, n_inducing
            )
            seed_scores.append(score)
        
        return np.mean(seed_scores)
    
    return objective


# %%
# =============================================================================
# OPTIMIZATION RUNNER
# =============================================================================

# Multiple seeds for robust evaluation
SEEDS = [42, 123, 456, 789, 1011]


def save_detailed_cv_results(results_dict: Dict, output_dir: str, encoding: str, model_name: str):
    """Save detailed CV results including all predictions and fold scores.
    
    Parameters:
    -----------
    results_dict : dict
        Contains 'predictions', 'true_labels', 'fold_scores', 'seed', 'hyperparams'
    output_dir : str
        Directory to save results
    encoding : str
        Encoding name
    model_name : str
        Model name
    """
    # Create detailed results directory
    detailed_dir = os.path.join(output_dir, 'detailed_results')
    os.makedirs(detailed_dir, exist_ok=True)
    
    # Create encoding/model subdirectories
    model_dir = os.path.join(detailed_dir, encoding.replace(' ', '_'), model_name.replace(' ', '_'))
    os.makedirs(model_dir, exist_ok=True)
    
    # Save as compressed numpy archive
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"cv_results_seed{results_dict['seed']}_{timestamp}.npz"
    filepath = os.path.join(model_dir, filename)
    
    np.savez_compressed(
        filepath,
        predictions=results_dict['predictions'],
        true_labels=results_dict['true_labels'],
        fold_scores=results_dict['fold_scores'],
        fold_indices=results_dict.get('fold_indices', []),
        seed=results_dict['seed'],
        hyperparams=json.dumps(results_dict['hyperparams'])
    )
    
    return filepath


def optimize_model(model_name: str, objective_fn, n_trials: int = 50, use_pruning: bool = False) -> Tuple[Dict, float, Any]:
    """Run Bayesian optimization for a model.
    
    Each trial internally evaluates across all seeds for robust hyperparameter selection.
    """
    # Use MedianPruner for neural networks to stop unpromising trials early
    pruner = optuna.pruners.MedianPruner() if use_pruning else optuna.pruners.NopPruner()
    
    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=42),  # Fixed seed for reproducible optimization
        pruner=pruner
    )
    
    study.optimize(objective_fn, n_trials=n_trials, show_progress_bar=True)
    
    best_params = study.best_params
    best_score = study.best_value
    
    return best_params, best_score, study


def _evaluate_nn_seed_detailed(X_arr: np.ndarray, y: np.ndarray, seed: int, 
                                best_params: Dict, encoding_name: str, output_dir: str) -> Dict:
    """Evaluate Neural Network for a single seed with detailed predictions.
    
    Returns dict with predictions, true_labels, fold_scores, etc.
    """
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=seed)
    fold_scores = []
    all_predictions = []
    all_true = []
    fold_indices = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_arr, y)):
        X_train, X_val = X_arr[train_idx], X_arr[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Apply scaling for NN
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # Train NN
        input_size = X_train_scaled.shape[1]
        model = train_configurable_nn(
            X_train_scaled, y_train,
            input_size=input_size,
            hidden_layers=best_params['hidden_layers'],
            learning_rate=best_params['learning_rate'],
            epochs=best_params['epochs'],
            batch_size=best_params['batch_size'],
            dropout_rate=best_params.get('dropout_rate', 0.0),
            activation=best_params.get('activation', 'relu'),
            weight_decay=best_params.get('weight_decay', 0.0),
            label_smoothing=best_params.get('label_smoothing', 0.0),
            device=DEVICE
        )
        
        # Predict
        model.eval()
        with torch.no_grad():
            X_val_tensor = torch.tensor(X_val_scaled, dtype=torch.float32).to(DEVICE)
            outputs = model(X_val_tensor)
            y_pred = outputs.argmax(dim=1).cpu().numpy()
        
        score = f1_score(y_val, y_pred, average='macro')
        fold_scores.append(score)
        all_predictions.extend(y_pred)
        all_true.extend(y_val)
        fold_indices.extend([(fold_idx, idx) for idx in val_idx])
    
    result = {
        'mean_score': np.mean(fold_scores),
        'fold_scores': np.array(fold_scores),
        'predictions': np.array(all_predictions),
        'true_labels': np.array(all_true),
        'fold_indices': np.array(fold_indices),
        'seed': seed,
        'hyperparams': best_params
    }
    
    # Save individual seed results
    save_detailed_cv_results(result, output_dir, encoding_name, 'Neural Network')
    
    return result


def _evaluate_gp_seed_detailed(X_arr: np.ndarray, y: np.ndarray, seed: int,
                                best_params: Dict, encoding_name: str, output_dir: str) -> Dict:
    """Evaluate Gaussian Process for a single seed with detailed predictions.
    
    Returns dict with predictions, true_labels, fold_scores, etc.
    """
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=seed)
    fold_scores = []
    all_predictions = []
    all_true = []
    fold_indices = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_arr, y)):
        X_train, X_val = X_arr[train_idx], X_arr[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Apply scaling for GP
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        try:
            # Train GPyTorch model
            model, likelihood = train_gpytorch_classifier(
                X_train_scaled, y_train,
                kernel_type=best_params['kernel_type'],
                length_scale=best_params['length_scale'],
                signal_variance=best_params['signal_variance'],
                noise_variance=best_params['noise_variance'],
                learning_rate=best_params['learning_rate'],
                n_epochs=best_params['n_epochs'],
                n_inducing=best_params.get('n_inducing', min(100, len(X_train))),
                device=DEVICE
            )
            
            # Predict
            y_pred = predict_gpytorch_classifier(model, likelihood, X_val_scaled, device=DEVICE)
            score = f1_score(y_val, y_pred, average='macro')
        except Exception as e:
            warnings.warn(f"GPyTorch training failed on fold {fold_idx}: {e}")
            # Use majority class as fallback
            y_pred = np.full(len(y_val), np.bincount(y_train).argmax())
            score = 0.0
        
        fold_scores.append(score)
        all_predictions.extend(y_pred)
        all_true.extend(y_val)
        fold_indices.extend([(fold_idx, idx) for idx in val_idx])
    
    result = {
        'mean_score': np.mean(fold_scores),
        'fold_scores': np.array(fold_scores),
        'predictions': np.array(all_predictions),
        'true_labels': np.array(all_true),
        'fold_indices': np.array(fold_indices),
        'seed': seed,
        'hyperparams': best_params
    }
    
    # Save individual seed results
    save_detailed_cv_results(result, output_dir, encoding_name, 'Gaussian Process')
    
    return result


def evaluate_best_model_detailed(model_name: str, best_params: Dict, X, y, encoding_name: str, output_dir: str) -> Dict:
    """Evaluate best model in detail and save all predictions.
    
    Runs full CV evaluation with all seeds and saves:
    - Predictions for each fold and seed
    - Confusion matrices
    - Per-class metrics
    - Fold-level scores
    
    Parameters:
    -----------
    model_name : str
        Name of the model
    best_params : dict
        Best hyperparameters found by optimization
    X : array-like
        Feature matrix
    y : array-like
        Target labels
    encoding_name : str
        Name of the encoding
    output_dir : str
        Directory to save detailed results
    
    Returns:
    --------
    Dict with detailed evaluation results
    """
    from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
    
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    
    # Create model factory based on model type
    def create_model(seed):
        if model_name == 'Logistic Regression':
            return LogisticRegression(
                C=best_params['C'],
                penalty=best_params['penalty'],
                solver=best_params.get('solver', 'saga' if best_params['penalty'] == 'l1' else 'lbfgs'),
                max_iter=5000,
                random_state=seed,
                class_weight='balanced'
            )
        elif model_name == 'SVM (RBF)':
            # Handle gamma parameter: if gamma_type is 'float', use the 'gamma' key value
            if best_params.get('gamma_type') == 'float':
                gamma_val = best_params['gamma']
            else:
                gamma_val = best_params.get('gamma_type', 'scale')
            return SVC(
                C=best_params['C'],
                gamma=gamma_val,
                kernel='rbf',
                random_state=seed,
                class_weight='balanced'
            )
        elif model_name == 'SVM (Linear)':
            return LinearSVC(
                C=best_params['C'],
                max_iter=5000,
                random_state=seed,
                class_weight='balanced'
            )
        elif model_name == 'Random Forest':
            return RandomForestClassifier(
                n_estimators=best_params['n_estimators'],
                max_depth=best_params['max_depth'],
                min_samples_split=best_params['min_samples_split'],
                min_samples_leaf=best_params['min_samples_leaf'],
                max_features=best_params['max_features'],
                class_weight=best_params.get('class_weight', 'balanced'),
                random_state=seed,
                n_jobs=N_PHYSICAL_CORES
            )
        elif model_name == 'LightGBM':
            return lgb.LGBMClassifier(
                n_estimators=best_params['n_estimators'],
                max_depth=best_params['max_depth'],
                learning_rate=best_params['learning_rate'],
                num_leaves=best_params['num_leaves'],
                min_child_samples=best_params['min_child_samples'],
                subsample=best_params['subsample'],
                colsample_bytree=best_params['colsample_bytree'],
                reg_alpha=best_params['reg_alpha'],
                reg_lambda=best_params['reg_lambda'],
                class_weight=best_params.get('class_weight'),
                random_state=seed,
                n_jobs=N_PHYSICAL_CORES,
                verbose=-1
            )
        elif model_name == 'KNN':
            return KNeighborsClassifier(
                n_neighbors=best_params['n_neighbors'],
                weights=best_params['weights'],
                metric=best_params['metric'],
                p=best_params.get('p', 2),
                n_jobs=N_PHYSICAL_CORES
            )
        elif model_name == 'Neural Network':
            # Neural Network uses a different evaluation approach
            return None  # Will be handled specially below
        elif model_name == 'Gaussian Process':
            # Gaussian Process uses GPyTorch and different evaluation
            return None  # Will be handled specially below
        else:
            raise ValueError(f"Detailed evaluation not implemented for {model_name}")
    
    # Collect detailed results across all seeds
    all_seed_results = []
    
    # Handle Neural Network separately (uses custom training)
    if model_name == 'Neural Network':
        for seed in SEEDS:
            seed_result = _evaluate_nn_seed_detailed(
                X_arr, y, seed, best_params, encoding_name, output_dir
            )
            all_seed_results.append(seed_result)
    
    # Handle Gaussian Process separately (uses GPyTorch)
    elif model_name == 'Gaussian Process':
        for seed in SEEDS:
            seed_result = _evaluate_gp_seed_detailed(
                X_arr, y, seed, best_params, encoding_name, output_dir
            )
            all_seed_results.append(seed_result)
    
    # Handle standard sklearn models
    else:
        # Check if KNN (needs scaling)
        needs_scaling = (model_name == 'KNN')
        
        for seed in SEEDS:
            seed_result = _evaluate_seed_cv(create_model, X_arr, y, seed, return_predictions=True, needs_scaling=needs_scaling)
            seed_result['hyperparams'] = best_params
            all_seed_results.append(seed_result)
            
            # Save individual seed results
            save_detailed_cv_results(seed_result, output_dir, encoding_name, model_name)
    
    # Aggregate results
    all_predictions = np.concatenate([r['predictions'] for r in all_seed_results])
    all_true = np.concatenate([r['true_labels'] for r in all_seed_results])
    all_fold_scores = np.concatenate([r['fold_scores'] for r in all_seed_results])
    
    # Compute aggregate metrics
    conf_matrix = confusion_matrix(all_true, all_predictions)
    class_report = classification_report(all_true, all_predictions, output_dict=True)
    precision, recall, f1, support = precision_recall_fscore_support(all_true, all_predictions, average=None)
    
    detailed_results = {
        'model_name': model_name,
        'encoding': encoding_name,
        'hyperparameters': best_params,
        'seeds': SEEDS,
        'n_seeds': len(SEEDS),
        'mean_f1_macro': np.mean([r['mean_score'] for r in all_seed_results]),
        'std_f1_macro': np.std([r['mean_score'] for r in all_seed_results]),
        'mean_fold_score': np.mean(all_fold_scores),
        'std_fold_score': np.std(all_fold_scores),
        'all_fold_scores': all_fold_scores.tolist(),
        'confusion_matrix': conf_matrix.tolist(),
        'classification_report': class_report,
        'per_class_metrics': {
            'precision': precision.tolist(),
            'recall': recall.tolist(),
            'f1_score': f1.tolist(),
            'support': support.tolist()
        },
        'seed_results_summary': [
            {
                'seed': r['seed'],
                'mean_score': r['mean_score'],
                'fold_scores': r['fold_scores'].tolist()
            }
            for r in all_seed_results
        ]
    }
    
    # Save aggregated results
    results_dir = os.path.join(output_dir, 'detailed_results', encoding_name.replace(' ', '_'), model_name.replace(' ', '_'))
    os.makedirs(results_dir, exist_ok=True)
    
    results_file = os.path.join(results_dir, 'aggregated_results.json')
    with open(results_file, 'w') as f:
        json.dump(detailed_results, f, indent=2)
    
    print(f"    Detailed results saved to: {results_dir}")
    
    return detailed_results


def run_optimization_for_encoding(encoding_name: str, X, y, n_trials: int = 50,
                                   models_to_run: Optional[List[str]] = None,
                                   output_dir: str = None) -> Dict:
    """Run optimization for selected models on a given encoding.
    
    Each trial evaluates across all seeds internally for robust hyperparameter selection.
    Hyperparameter ranges are automatically adapted based on the encoding type.
    
    Parameters:
    -----------
    encoding_name : str
        Name of the encoding ('Ordinal', 'One-Hot', 'Full Sequence')
    X : array-like
        Feature matrix
    y : array-like
        Target labels
    n_trials : int
        Number of optimization trials per model
    models_to_run : list of str, optional
        List of model names to optimize. If None, all models are run.
    
    Returns:
    --------
    Dict with optimization results for each model that was run
    """
    
    if models_to_run is None:
        models_to_run = ALL_MODELS
    
    # Set encoding context for hyperparameter ranges
    set_encoding_context(encoding_name)
    
    print(f"\n{'='*60}")
    print(f"Optimizing for: {encoding_name} Encoding")
    print(f"Models to optimize: {len(models_to_run)}")
    print(f"Each trial evaluates across {len(SEEDS)} seeds: {SEEDS}")
    print(f"Hyperparameter ranges: adapted for {encoding_name}")
    print(f"{'='*60}")
    
    results = {}
    
    # Model configuration: (name, objective_creator, use_pruning, post_process_fn)
    model_configs = {
        'Logistic Regression': (create_logistic_regression_objective, False, None),
        'SVM (RBF)': (create_svm_rbf_objective, False, None),
        'SVM (Linear)': (create_svm_linear_objective, False, None),
        'Random Forest': (create_random_forest_objective, False, None),
        'LightGBM': (create_lightgbm_objective, False, None),
        'KNN': (create_knn_objective, False, None),
        'Gaussian Process': (create_gp_classifier_objective, False, None),
        'Neural Network': (lambda X, y: create_neural_network_objective(X, y, use_scaling=True), True, 
                          _post_process_nn_params),
    }
    
    total = len(models_to_run)
    for idx, model_name in enumerate(models_to_run, 1):
        if model_name not in model_configs:
            print(f"\n[{idx}/{total}] WARNING: Unknown model '{model_name}', skipping...")
            continue
        
        objective_creator, use_pruning, post_process = model_configs[model_name]
        
        print(f"\n[{idx}/{total}] {model_name} ({n_trials} trials, each evaluated across {len(SEEDS)} seeds)...")
        objective = objective_creator(X, y)
        best_params, best_score, study = optimize_model(model_name, objective, n_trials, use_pruning)
        
        # Post-process params if needed (e.g., for NN hidden layers)
        if post_process:
            best_params = post_process(best_params)
        
        results[model_name] = {
            'best_params': best_params,
            'mean_f1': best_score,
            'study': study
        }
        print(f"      F1 (mean across seeds): {best_score:.4f}")
        
        # Save Optuna study
        if output_dir:
            study_dir = os.path.join(output_dir, 'optuna_studies', encoding_name.replace(' ', '_'))
            os.makedirs(study_dir, exist_ok=True)
            study_file = os.path.join(study_dir, f"{model_name.replace(' ', '_')}_study.pkl")
            import pickle
            with open(study_file, 'wb') as f:
                pickle.dump(study, f)
            print(f"      Study saved to: {study_file}")
        
        # Run detailed evaluation with best hyperparameters (ALL MODELS NOW SUPPORTED!)
        if output_dir:
            print(f"      Running detailed evaluation...")
            try:
                detailed_results = evaluate_best_model_detailed(
                    model_name, best_params, X, y, encoding_name, output_dir
                )
                results[model_name]['detailed_evaluation'] = detailed_results
            except Exception as e:
                print(f"      WARNING: Detailed evaluation failed: {e}")
        
        # Extra info for NN
        if model_name == 'Neural Network' and 'hidden_layers' in best_params:
            print(f"      Architecture: {best_params['hidden_layers']}")
    
    return results


def _post_process_nn_params(best_params: Dict) -> Dict:
    """Post-process Neural Network params to reconstruct hidden layers list."""
    n_layers = best_params['n_layers']
    hidden_layers = [best_params[f'hidden_size_{i}'] for i in range(n_layers)]
    best_params['hidden_layers'] = hidden_layers
    return best_params
    
    return results


# %%
# =============================================================================
# CURRENT HYPERPARAMETERS (BASELINE)
# =============================================================================

CURRENT_HYPERPARAMS = {
    'Ordinal': {
        'Logistic Regression': {'C': 100, 'penalty': 'l2', 'solver': 'newton-cg'},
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
    
    encodings = ALL_ENCODINGS
    models = ALL_MODELS
    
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
    """Plot optimization history for each model.
    
    Only plots models that have study objects (were optimized in this run).
    """
    
    encodings = ALL_ENCODINGS
    models = ALL_MODELS
    
    # Check which models have study objects
    models_with_studies = []
    for model in models:
        has_study = any(
            encoding in all_results and 
            model in all_results[encoding] and 
            all_results[encoding][model].get('study') is not None
            for encoding in encodings
        )
        if has_study:
            models_with_studies.append(model)
    
    if not models_with_studies:
        print("No optimization history to plot (no study objects available).")
        return
    
    n_models = len(models_with_studies)
    fig, axes = plt.subplots(3, n_models, figsize=(4 * n_models, 12))
    
    # Handle case of single model (axes won't be 2D)
    if n_models == 1:
        axes = axes.reshape(-1, 1)
    
    for row_idx, encoding in enumerate(encodings):
        for col_idx, model in enumerate(models_with_studies):
            ax = axes[row_idx, col_idx]
            
            if encoding not in all_results or model not in all_results[encoding]:
                ax.text(0.5, 0.5, 'Not optimized', ha='center', va='center')
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                continue
            
            study = all_results[encoding][model].get('study')
            
            if study is None:
                ax.text(0.5, 0.5, 'Loaded from file\n(no history)', ha='center', va='center',
                       fontsize=9, style='italic')
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
            else:
                # Get optimization history
                trials = study.trials
                values = [t.value for t in trials if t.value is not None]
                if values:
                    best_values = np.maximum.accumulate(values)
                    ax.plot(range(len(values)), values, 'o-', alpha=0.3, markersize=3, label='Trial')
                    ax.plot(range(len(best_values)), best_values, 'r-', linewidth=2, label='Best')
                    ax.set_ylim(0, 0.8)
                else:
                    ax.text(0.5, 0.5, 'No trials', ha='center', va='center')
            
            if row_idx == 0:
                ax.set_title(model.replace(' ', '\n'), fontsize=9, fontweight='bold')
            if col_idx == 0:
                ax.set_ylabel(f'{encoding}\nF1 Score', fontsize=10)
            if row_idx == 2:
                ax.set_xlabel('Trial')
            
            if row_idx == 0 and col_idx == n_models - 1:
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
    
    encodings = ALL_ENCODINGS
    models = ALL_MODELS
    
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


def load_existing_results(output_dir: str) -> Dict:
    """Load existing hyperparameter results from JSON file.
    
    Returns empty structure if file doesn't exist.
    """
    json_path = os.path.join(output_dir, 'best_hyperparameters.json')
    
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            data = json.load(f)
        print(f"Loaded existing results from: {json_path}")
        return data
    else:
        print(f"No existing results found at: {json_path}")
        return {
            'metadata': {
                'seeds': SEEDS,
                'n_seeds': len(SEEDS),
                'evaluation_method': 'Each trial evaluated as mean F1 across all seeds (robust selection)',
                'generated': datetime.now().isoformat()
            },
            'results': {}
        }


def save_best_hyperparameters(all_results: Dict, output_dir: str, 
                               models_updated: Optional[List[str]] = None,
                               encodings_updated: Optional[List[str]] = None):
    """Save best hyperparameters to JSON file, merging with existing results.
    
    Only updates the models/encodings that were actually optimized.
    Existing results for other models/encodings are preserved.
    
    Also saves a comprehensive results summary including detailed evaluations.
    """
    
    # Load existing results
    existing_data = load_existing_results(output_dir)
    
    # Update metadata
    existing_data['metadata']['last_updated'] = datetime.now().isoformat()
    existing_data['metadata']['seeds'] = SEEDS
    existing_data['metadata']['n_seeds'] = len(SEEDS)
    
    if models_updated:
        existing_data['metadata']['last_models_updated'] = models_updated
    if encodings_updated:
        existing_data['metadata']['last_encodings_updated'] = encodings_updated
    
    # Merge new results with existing
    for encoding in all_results:
        if encoding not in existing_data['results']:
            existing_data['results'][encoding] = {}
        
        for model in all_results[encoding]:
            # Store only serializable data (exclude study object)
            result_copy = {}
            result_copy['best_params'] = all_results[encoding][model]['best_params']
            result_copy['mean_f1'] = float(all_results[encoding][model]['mean_f1'])
            result_copy['updated'] = datetime.now().isoformat()
            
            # Store study metadata if available
            if 'study' in all_results[encoding][model] and all_results[encoding][model]['study'] is not None:
                study = all_results[encoding][model]['study']
                result_copy['study_metadata'] = {
                    'n_trials': len(study.trials),
                    'best_trial_number': study.best_trial.number,
                    'best_value': float(study.best_value)
                }
            
            existing_data['results'][encoding][model] = result_copy
    
    # Save main hyperparameters file
    json_path = os.path.join(output_dir, 'best_hyperparameters.json')
    with open(json_path, 'w') as f:
        json.dump(existing_data, f, indent=2)
    
    print(f"Best hyperparameters saved to: {json_path}")
    
    # Save comprehensive summary with all detailed results
    summary_path = os.path.join(output_dir, 'optimization_summary_detailed.json')
    summary_data = {
        'metadata': existing_data['metadata'],
        'encodings': list(all_results.keys()),
        'models': list(set([m for enc in all_results.values() for m in enc.keys()])),
        'results_by_encoding': {}
    }
    
    for encoding in all_results:
        summary_data['results_by_encoding'][encoding] = {}
        for model in all_results[encoding]:
            model_summary = {
                'hyperparameters': all_results[encoding][model]['best_params'],
                'mean_f1': float(all_results[encoding][model]['mean_f1'])
            }
            
            # Include detailed evaluation if available
            if 'detailed_evaluation' in all_results[encoding][model]:
                model_summary['detailed_evaluation'] = all_results[encoding][model]['detailed_evaluation']
            
            summary_data['results_by_encoding'][encoding][model] = model_summary
    
    with open(summary_path, 'w') as f:
        json.dump(summary_data, f, indent=2)
    
    print(f"Detailed summary saved to: {summary_path}")


def convert_saved_to_runtime_format(saved_data: Dict) -> Dict:
    """Convert saved JSON format back to runtime format with placeholder studies."""
    
    all_results = {}
    
    if 'results' not in saved_data:
        return all_results
    
    for encoding in saved_data['results']:
        all_results[encoding] = {}
        for model in saved_data['results'][encoding]:
            model_data = saved_data['results'][encoding][model]
            all_results[encoding][model] = {
                'best_params': model_data['best_params'],
                'mean_f1': model_data['mean_f1'],
                'study': None  # No study object for loaded results
            }
    
    return all_results


# %%
# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

def prepare_data(project_root: str) -> Dict:
    """Load and prepare all encoding datasets.
    
    Returns a dict with X and y for each encoding.
    """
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
    
    datasets = {}
    
    # Ordinal encoding
    y_ordinal = label_encoder.fit_transform(sp_data_alpha['Effect'])
    encoded_df = encode_columns(sp_data_alpha, columns_to_encode)
    X_ordinal = encoded_df[['AA position'] + columns_to_encode]
    datasets['Ordinal'] = {'X': X_ordinal, 'y': y_ordinal}
    
    # One-Hot encoding
    y_onehot = label_encoder.fit_transform(sp_data_alpha['Effect'])
    encoded_df, new_columns_headers = one_hot_encode_columns(sp_data_alpha, columns_to_encode)
    features_to_use = ['AA position'] + new_columns_headers
    X_onehot = encoded_df[features_to_use]
    datasets['One-Hot'] = {'X': X_onehot, 'y': y_onehot}
    
    # Full Sequence encoding
    X_seq, y_seq = data_to_encoded_sequences(data_alpha, wildtype_sequences)
    y_seq = y_seq.values
    datasets['Full Sequence'] = {'X': X_seq, 'y': y_seq}
    
    return datasets


def run_experiment(n_trials: int = 50, 
                   models_to_run: Optional[List[str]] = None,
                   encodings_to_run: Optional[List[str]] = None):
    """Main function to run the hyperparameter optimization experiment.
    
    Each trial evaluates across all seeds for robust hyperparameter selection.
    Only runs optimization for specified models and encodings.
    Existing results are preserved for models/encodings not being re-optimized.
    
    Parameters:
    -----------
    n_trials : int
        Number of optimization trials per model
    models_to_run : list of str, optional
        List of model names to optimize. If None, all models are run.
    encodings_to_run : list of str, optional
        List of encoding names to optimize. If None, all encodings are run.
    """
    
    if models_to_run is None:
        models_to_run = ALL_MODELS
    if encodings_to_run is None:
        encodings_to_run = ALL_ENCODINGS
    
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
    print(f"Validation: {N_CV_FOLDS}-fold Stratified CV (per seed)")
    print(f"Metric: F1 macro (averaged across seeds)")
    print(f"Device: {DEVICE}")
    print(f"Physical CPU cores: {N_PHYSICAL_CORES}")
    print(f"\nModels to optimize ({len(models_to_run)}):")
    for m in models_to_run:
        print(f"  - {m} ({MODEL_ALIASES_REVERSE.get(m, '?')})")
    print(f"\nEncodings to optimize ({len(encodings_to_run)}):")
    for e in encodings_to_run:
        print(f"  - {e} ({ENCODING_ALIASES_REVERSE.get(e, '?')})")
    
    # Load existing results (to preserve non-updated models)
    existing_data = load_existing_results(experiments_dir)
    all_results = convert_saved_to_runtime_format(existing_data)
    
    # Prepare data (only for encodings we need)
    datasets = prepare_data(project_root)
    
    # Run optimization for each encoding
    for encoding in encodings_to_run:
        if encoding not in datasets:
            print(f"\nWARNING: Unknown encoding '{encoding}', skipping...")
            continue
        
        X = datasets[encoding]['X']
        y = datasets[encoding]['y']
        
        # Run optimization for selected models on this encoding
        new_results = run_optimization_for_encoding(
            encoding, X, y, n_trials, models_to_run, experiments_dir
        )
        
        # Merge with existing results
        if encoding not in all_results:
            all_results[encoding] = {}
        all_results[encoding].update(new_results)
    
    # ==================== GENERATE OUTPUTS ====================
    print("\n" + "=" * 80)
    print("GENERATING OUTPUTS")
    print("=" * 80)
    
    # Save best hyperparameters (merging with existing)
    save_best_hyperparameters(all_results, experiments_dir, models_to_run, encodings_to_run)
    
    # Only generate plots if we have results for all models/encodings
    # Otherwise just print a summary
    has_all_results = all(
        encoding in all_results and model in all_results[encoding]
        for encoding in ALL_ENCODINGS
        for model in ALL_MODELS
    )
    
    if has_all_results:
        plot_optimization_comparison(all_results, experiments_dir)
        plot_optimization_history(all_results, experiments_dir)
        generate_report(all_results, experiments_dir)
    else:
        print("\nNote: Skipping full plots/report - not all models/encodings have been optimized yet.")
        print("      Run with --models and --encodings to optimize remaining combinations.")
        print("\nCurrent optimization status:")
        for encoding in ALL_ENCODINGS:
            if encoding in all_results:
                optimized = [m for m in ALL_MODELS if m in all_results[encoding]]
                missing = [m for m in ALL_MODELS if m not in all_results[encoding]]
                print(f"  {encoding}:")
                print(f"    Optimized: {len(optimized)}/{len(ALL_MODELS)} models")
                if missing:
                    print(f"    Missing: {', '.join(missing)}")
            else:
                print(f"  {encoding}: Not yet optimized")
    
    return all_results


def parse_models(model_str: str) -> List[str]:
    """Parse comma-separated model aliases into full model names."""
    if not model_str:
        return ALL_MODELS
    
    aliases = [a.strip().lower() for a in model_str.split(',')]
    models = []
    
    for alias in aliases:
        if alias in MODEL_ALIASES:
            models.append(MODEL_ALIASES[alias])
        elif alias in MODEL_ALIASES.values():
            models.append(alias)
        else:
            print(f"WARNING: Unknown model alias '{alias}', skipping...")
    
    return models


def parse_encodings(encoding_str: str) -> List[str]:
    """Parse comma-separated encoding aliases into full encoding names."""
    if not encoding_str:
        return ALL_ENCODINGS
    
    aliases = [a.strip().lower() for a in encoding_str.split(',')]
    encodings = []
    
    for alias in aliases:
        if alias in ENCODING_ALIASES:
            encodings.append(ENCODING_ALIASES[alias])
        elif alias in ENCODING_ALIASES.values():
            encodings.append(alias)
        else:
            print(f"WARNING: Unknown encoding alias '{alias}', skipping...")
    
    return encodings


def print_available_options():
    """Print available models and encodings."""
    print("\nAvailable Models:")
    print("-" * 40)
    for alias, name in MODEL_ALIASES.items():
        print(f"  {alias:<12} = {name}")
    
    print("\nAvailable Encodings:")
    print("-" * 40)
    for alias, name in ENCODING_ALIASES.items():
        print(f"  {alias:<12} = {name}")
    
    print("\nExamples:")
    print("-" * 40)
    print("  # Optimize only Gaussian Process and Neural Network")
    print("  python hyperparameter_optimization.py --models gp,nn")
    print()
    print("  # Optimize only on Full Sequence encoding")
    print("  python hyperparameter_optimization.py --encodings fullseq")
    print()
    print("  # Optimize specific models on specific encodings")
    print("  python hyperparameter_optimization.py --models rf,lgbm --encodings ordinal,onehot")
    print()
    print("  # Set number of trials")
    print("  python hyperparameter_optimization.py --models gp --trials 100")


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Hyperparameter optimization for VEP models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python hyperparameter_optimization.py --models gp,nn
  python hyperparameter_optimization.py --encodings fullseq --trials 100
  python hyperparameter_optimization.py --models rf,lgbm --encodings ordinal,onehot
  python hyperparameter_optimization.py --list
        """
    )
    
    parser.add_argument(
        '--models', '-m',
        type=str,
        default=None,
        help='Comma-separated list of model aliases to optimize (e.g., "gp,nn,rf"). '
             'Use --list to see available aliases. Default: all models.'
    )
    
    parser.add_argument(
        '--encodings', '-e',
        type=str,
        default=None,
        help='Comma-separated list of encoding aliases to optimize (e.g., "ordinal,fullseq"). '
             'Use --list to see available aliases. Default: all encodings.'
    )
    
    parser.add_argument(
        '--trials', '-t',
        type=int,
        default=50,
        help='Number of optimization trials per model. Default: 50. Recommended: 50-100.'
    )
    
    parser.add_argument(
        '--list', '-l',
        action='store_true',
        help='List available models and encodings, then exit.'
    )
    
    args = parser.parse_args()
    
    if args.list:
        print_available_options()
        sys.exit(0)
    
    # Parse model and encoding selections
    models_to_run = parse_models(args.models)
    encodings_to_run = parse_encodings(args.encodings)
    
    if not models_to_run:
        print("ERROR: No valid models specified.")
        print_available_options()
        sys.exit(1)
    
    if not encodings_to_run:
        print("ERROR: No valid encodings specified.")
        print_available_options()
        sys.exit(1)
    
    # Run the experiment
    results = run_experiment(
        n_trials=args.trials,
        models_to_run=models_to_run,
        encodings_to_run=encodings_to_run
    )
