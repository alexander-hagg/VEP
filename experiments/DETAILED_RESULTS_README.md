# Detailed Results Documentation

## Overview

The hyperparameter optimization script now saves comprehensive data for in-depth post-hoc analysis. All predictions, cross-validation results, and metrics are preserved for every model, encoding, and hyperparameter configuration.

## Directory Structure

After running the optimization, the following structure is created:

```
experiments/
├── best_hyperparameters.json              # Best hyperparameters (compact)
├── optimization_summary_detailed.json     # Comprehensive summary with all metrics
├── optimization_report.txt                # Human-readable report
├── detailed_results/                      # Detailed CV results per model
│   ├── Ordinal/
│   │   ├── Logistic_Regression/
│   │   │   ├── cv_results_seed42_*.npz   # Predictions for seed 42
│   │   │   ├── cv_results_seed123_*.npz  # Predictions for seed 123
│   │   │   ├── cv_results_seed456_*.npz  # Predictions for seed 456
│   │   │   ├── cv_results_seed789_*.npz  # Predictions for seed 789
│   │   │   ├── cv_results_seed1011_*.npz # Predictions for seed 1011
│   │   │   └── aggregated_results.json   # Aggregated metrics
│   │   ├── SVM_RBF/
│   │   ├── Random_Forest/
│   │   └── ...
│   ├── One-Hot/
│   └── Full_Sequence/
└── optuna_studies/                        # Optuna study objects
    ├── Ordinal/
    │   ├── Logistic_Regression_study.pkl
    │   ├── SVM_RBF_study.pkl
    │   └── ...
    ├── One-Hot/
    └── Full_Sequence/
```

## File Formats

### 1. Cross-Validation Results (*.npz files)

Each `.npz` file contains detailed results for one seed:

**Load with:**
```python
import numpy as np

data = np.load('cv_results_seed42_*.npz', allow_pickle=True)
predictions = data['predictions']      # Predicted labels for all samples
true_labels = data['true_labels']      # True labels for all samples
fold_scores = data['fold_scores']      # F1 score per fold
fold_indices = data['fold_indices']    # (fold_idx, sample_idx) pairs
seed = data['seed']                    # Random seed used
hyperparams = json.loads(str(data['hyperparams']))  # Hyperparameters
```

**Contents:**
- `predictions`: numpy array of predicted class labels (0, 1, 2)
- `true_labels`: numpy array of true class labels
- `fold_scores`: F1 macro score for each CV fold
- `fold_indices`: Array of (fold_id, sample_index) tuples
- `seed`: Random seed used for this evaluation
- `hyperparams`: JSON string of hyperparameters used

### 2. Aggregated Results (aggregated_results.json)

JSON file with comprehensive metrics aggregated across all seeds:

**Structure:**
```json
{
  "model_name": "Logistic Regression",
  "encoding": "Ordinal",
  "hyperparameters": { ... },
  "seeds": [42, 123, 456, 789, 1011],
  "n_seeds": 5,
  "mean_f1_macro": 0.456,
  "std_f1_macro": 0.023,
  "mean_fold_score": 0.451,
  "std_fold_score": 0.087,
  "all_fold_scores": [0.42, 0.48, ...],
  "confusion_matrix": [[30, 5, 2], [8, 45, 3], ...],
  "classification_report": {
    "0": {"precision": 0.75, "recall": 0.81, ...},
    "1": { ... },
    "2": { ... },
    "accuracy": 0.72,
    "macro avg": { ... },
    "weighted avg": { ... }
  },
  "per_class_metrics": {
    "precision": [0.75, 0.82, 0.68],
    "recall": [0.81, 0.80, 0.71],
    "f1_score": [0.78, 0.81, 0.69],
    "support": [37, 56, 31]
  },
  "seed_results_summary": [
    {
      "seed": 42,
      "mean_score": 0.458,
      "fold_scores": [0.42, 0.48, 0.46, 0.45, 0.47]
    },
    ...
  ]
}
```

**Key Fields:**
- `mean_f1_macro`: Average F1 macro across all seeds (main metric)
- `std_f1_macro`: Standard deviation across seeds (stability measure)
- `confusion_matrix`: Aggregated confusion matrix (all predictions)
- `classification_report`: Per-class metrics in sklearn format
- `seed_results_summary`: Individual results per seed

### 3. Optimization Summary (optimization_summary_detailed.json)

Complete summary of all optimizations with nested structure:

**Structure:**
```json
{
  "metadata": {
    "last_updated": "2024-12-01T10:30:00",
    "seeds": [42, 123, 456, 789, 1011],
    "n_seeds": 5,
    "last_models_updated": ["Logistic Regression", "SVM (RBF)"],
    "last_encodings_updated": ["Ordinal", "One-Hot"]
  },
  "encodings": ["Ordinal", "One-Hot", "Full Sequence"],
  "models": ["Logistic Regression", "SVM (RBF)", ...],
  "results_by_encoding": {
    "Ordinal": {
      "Logistic Regression": {
        "hyperparameters": { "C": 10.5, "penalty": "l2", ... },
        "mean_f1": 0.456,
        "detailed_evaluation": { ... }  // Full aggregated_results content
      },
      ...
    },
    ...
  }
}
```

### 4. Optuna Studies (*.pkl files)

Pickled Optuna study objects containing full optimization history:

**Load with:**
```python
import pickle

with open('Logistic_Regression_study.pkl', 'rb') as f:
    study = pickle.load(f)

# Access optimization history
best_trial = study.best_trial
all_trials = study.trials
optimization_history = study.trials_dataframe()
```

## Usage Examples

### Example 1: Analyze Prediction Patterns

```python
import numpy as np
import pandas as pd
import json
from glob import glob

# Load all CV results for a specific model
model_dir = 'detailed_results/Ordinal/Logistic_Regression/'
cv_files = glob(f'{model_dir}cv_results_seed*.npz')

all_predictions = []
all_true = []

for file in cv_files:
    data = np.load(file, allow_pickle=True)
    all_predictions.append(data['predictions'])
    all_true.append(data['true_labels'])

# Analyze prediction consistency across seeds
predictions_array = np.vstack(all_predictions)
# For each sample, check how many seeds agree
prediction_agreement = np.apply_along_axis(
    lambda x: np.bincount(x).max() / len(x), 
    axis=0, 
    arr=predictions_array
)

print(f"Samples with 100% agreement: {(prediction_agreement == 1.0).sum()}")
print(f"Samples with <80% agreement: {(prediction_agreement < 0.8).sum()}")
```

### Example 2: Compare Hyperparameter Sensitivity

```python
import pickle
import optuna

# Load Optuna study
with open('optuna_studies/Ordinal/Random_Forest_study.pkl', 'rb') as f:
    study = pickle.load(f)

# Get trials dataframe
df = study.trials_dataframe()

# Analyze hyperparameter importance
from optuna.importance import get_param_importances
importances = get_param_importances(study)
print("Hyperparameter importances:")
for param, importance in sorted(importances.items(), key=lambda x: x[1], reverse=True):
    print(f"  {param}: {importance:.4f}")

# Plot optimization history
optuna.visualization.plot_optimization_history(study).show()
optuna.visualization.plot_param_importances(study).show()
```

### Example 3: Analyze Per-Class Performance

```python
import json

# Load aggregated results
with open('detailed_results/Ordinal/Logistic_Regression/aggregated_results.json', 'r') as f:
    results = json.load(f)

# Extract per-class metrics
class_names = ['loss-of-function', 'no-net-effect', 'gain-of-function']
per_class = results['per_class_metrics']

for i, class_name in enumerate(class_names):
    print(f"\n{class_name}:")
    print(f"  Precision: {per_class['precision'][i]:.3f}")
    print(f"  Recall:    {per_class['recall'][i]:.3f}")
    print(f"  F1-score:  {per_class['f1_score'][i]:.3f}")
    print(f"  Support:   {per_class['support'][i]}")

# Analyze confusion matrix
import numpy as np
conf_matrix = np.array(results['confusion_matrix'])
print("\nConfusion Matrix:")
print(conf_matrix)

# Misclassification analysis
for i, true_class in enumerate(class_names):
    for j, pred_class in enumerate(class_names):
        if i != j:
            count = conf_matrix[i, j]
            if count > 0:
                print(f"{true_class} → {pred_class}: {count} samples")
```

### Example 4: Cross-Seed Stability Analysis

```python
import json

# Load aggregated results
with open('detailed_results/Ordinal/SVM_RBF/aggregated_results.json', 'r') as f:
    results = json.load(f)

# Analyze seed-to-seed variation
seed_results = results['seed_results_summary']
scores = [sr['mean_score'] for sr in seed_results]

print(f"Mean F1 (across seeds): {np.mean(scores):.4f}")
print(f"Std F1 (across seeds):  {np.std(scores):.4f}")
print(f"Min F1: {np.min(scores):.4f}")
print(f"Max F1: {np.max(scores):.4f}")
print(f"Range: {np.max(scores) - np.min(scores):.4f}")

# Check if any seed is significantly different
from scipy import stats
if len(scores) > 2:
    # Coefficient of variation
    cv = np.std(scores) / np.mean(scores)
    print(f"Coefficient of Variation: {cv:.4f}")
```

### Example 5: Extract All Predictions for Analysis

```python
import numpy as np
import pandas as pd
from glob import glob

def load_all_predictions(encoding, model):
    """Load all predictions across all seeds and folds."""
    model_dir = f'detailed_results/{encoding}/{model}/'
    cv_files = sorted(glob(f'{model_dir}cv_results_seed*.npz'))
    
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

# Usage
predictions_df = load_all_predictions('Ordinal', 'Logistic_Regression')

# Find samples with inconsistent predictions across seeds
inconsistent = predictions_df.groupby('sample_idx').apply(
    lambda x: x['predicted_label'].nunique() > 1
)
print(f"Samples with inconsistent predictions: {inconsistent.sum()}")

# Analyze these samples
inconsistent_samples = inconsistent[inconsistent].index
for sample_idx in inconsistent_samples[:5]:  # First 5
    sample_data = predictions_df[predictions_df['sample_idx'] == sample_idx]
    print(f"\nSample {sample_idx}:")
    print(f"  True label: {sample_data['true_label'].iloc[0]}")
    print(f"  Predictions: {sample_data['predicted_label'].value_counts().to_dict()}")
```

## What Gets Saved

### For Each Model × Encoding Combination:

1. **Best Hyperparameters** (in `best_hyperparameters.json` and `optimization_summary_detailed.json`)
   - Optimal parameter values found by Bayesian optimization
   - Mean F1 score across seeds
   - Timestamp of optimization

2. **Cross-Validation Results** (5 `.npz` files per model, one per seed)
   - All predictions for every sample
   - True labels
   - Fold assignments
   - Per-fold F1 scores

3. **Aggregated Metrics** (in `aggregated_results.json`)
   - Confusion matrix (summed across all seeds)
   - Classification report (precision, recall, F1 per class)
   - Seed-level statistics (mean, std)
   - Per-fold scores across all seeds

4. **Optimization History** (in `.pkl` study files)
   - All trial hyperparameters tested
   - Trial scores
   - Optimization trajectory
   - Can be used for hyperparameter importance analysis

## Notes

- **Seeds**: Each model is evaluated with 5 different random seeds (42, 123, 456, 789, 1011) to ensure robustness
- **Cross-Validation**: 5-fold stratified CV is used for each seed
- **Total Evaluations**: Each model × encoding gets 25 evaluations (5 seeds × 5 folds)
- **Storage**: `.npz` files are compressed numpy archives for efficiency
- **Reproducibility**: All random seeds are saved, enabling exact reproduction

## Models with Detailed Results

All models are now supported for detailed evaluation:
- Logistic Regression
- SVM (RBF)
- SVM (Linear)
- Random Forest
- LightGBM
- K-Nearest Neighbors
- **Neural Network** (uses custom training pipeline)
- **Gaussian Process** (uses GPyTorch with variational inference)

## Incremental Updates

The system supports incremental optimization:
- Run optimization for specific models: `--models lr,svm-rbf`
- Run optimization for specific encodings: `--encodings ordinal`
- Previously optimized models are preserved
- New results are merged with existing ones
- Each update adds new timestamped `.npz` files

## Data Integrity

All saved data includes:
- Timestamps for tracking when optimizations were run
- Random seeds for reproducibility
- Hyperparameters used for each evaluation
- Allows full reconstruction of any result
