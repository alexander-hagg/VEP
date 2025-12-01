# Quick Start Guide: Comprehensive Results Analysis

## Overview

The hyperparameter optimization pipeline now saves **everything** for in-depth post-hoc analysis:
- All predictions (every fold, every seed)
- Cross-validation metrics
- Confusion matrices
- Hyperparameter optimization histories
- Per-class performance metrics

## Files Created

### 1. Core Implementation
- `hyperparameter_optimization.py` - **Enhanced** with comprehensive saving
- `analysis_helpers.py` - **New** Python module for loading and analyzing results
- `analysis_examples.py` - **New** Example analyses to get you started

### 2. Documentation
- `IMPLEMENTATION_SUMMARY.md` - Overview of what was implemented
- `DETAILED_RESULTS_README.md` - Complete documentation of data formats
- `QUICK_START.md` - This file

## Quick Start

### Step 1: Run Optimization (saves all data automatically)

```bash
# Run all models on all encodings
python hyperparameter_optimization.py

# Or run specific models only
python hyperparameter_optimization.py --models lr,svm-rbf,rf

# Or specific encodings
python hyperparameter_optimization.py --encodings ordinal
```

**What gets saved:**
- `detailed_results/` - All predictions and metrics per model
- `optuna_studies/` - Complete optimization histories
- `best_hyperparameters.json` - Best parameters (compact)
- `optimization_summary_detailed.json` - Full results with all metrics

### Step 2: Run Example Analyses

```bash
# Run all analysis examples
python analysis_examples.py
```

This will:
1. Compare models across encodings
2. Find difficult samples
3. Analyze seed stability
4. Show per-class performance
5. Extract hyperparameter importance
6. Export predictions to CSV

### Step 3: Custom Analysis

```python
from analysis_helpers import *

# Load predictions for a specific model
df = load_cv_results('Ordinal', 'Logistic Regression')

# Get aggregate metrics
metrics = load_aggregated_results('Ordinal', 'Logistic Regression')

# Analyze prediction consistency
consistency = analyze_prediction_consistency('Ordinal', 'Logistic Regression')

# Find difficult samples
difficult = find_difficult_samples('Ordinal', 'Logistic Regression', threshold=0.7)

# Plot confusion matrix
fig = plot_confusion_matrix('Ordinal', 'Logistic Regression')
plt.show()
```

## What You Can Analyze

### 1. Sample-Level Analysis
- Which samples are hardest to predict?
- Are predictions consistent across seeds?
- What features characterize misclassified samples?

```python
# Find samples with low prediction agreement
difficult = find_difficult_samples('Ordinal', 'SVM (RBF)', threshold=0.6)
print(difficult[['sample_idx', 'true_label', 'prediction_agreement']])
```

### 2. Model Comparison
- Which model performs best overall?
- Which model is most stable?
- How do models differ in per-class performance?

```python
# Compare all models on one encoding
models = ['Logistic Regression', 'SVM (RBF)', 'Random Forest']
comparison = compare_models('Ordinal', models)
print(comparison)
```

### 3. Hyperparameter Analysis
- Which hyperparameters matter most?
- What are optimal ranges?
- How did optimization converge?

```python
# Get hyperparameter importance
importance = get_hyperparameter_importance('Ordinal', 'Random Forest')
print(importance)

# Load full Optuna study for detailed analysis
study = load_optuna_study('Ordinal', 'Random Forest')
df_trials = study.trials_dataframe()
```

### 4. Stability Analysis
- How much do results vary across seeds?
- Which models are most robust?
- Are some folds consistently harder?

```python
# Plot seed stability
fig = plot_seed_stability('Ordinal', 'Logistic Regression')
plt.show()

# Get seed-level statistics
agg = load_aggregated_results('Ordinal', 'Logistic Regression')
print(f"Mean F1: {agg['mean_f1_macro']:.4f}")
print(f"Std F1:  {agg['std_f1_macro']:.4f}")
```

### 5. Error Analysis
- What are common misclassification patterns?
- Which class pairs are most confused?
- Are errors systematic across models?

```python
# Plot confusion matrix
fig = plot_confusion_matrix('Ordinal', 'SVM (RBF)')
plt.show()

# Get confusion matrix data
agg = load_aggregated_results('Ordinal', 'SVM (RBF)')
conf_matrix = np.array(agg['confusion_matrix'])
```

## Command-Line Usage

The `analysis_helpers.py` module can also be used from the command line:

```bash
# Check prediction consistency
python analysis_helpers.py --encoding Ordinal --model "Logistic Regression" --action consistency

# Plot confusion matrix
python analysis_helpers.py --encoding Ordinal --model "SVM (RBF)" --action confusion

# Analyze seed stability
python analysis_helpers.py --encoding Ordinal --model "Random Forest" --action stability

# Find difficult samples
python analysis_helpers.py --encoding Ordinal --model "LightGBM" --action difficult

# Get hyperparameter importance
python analysis_helpers.py --encoding "One-Hot" --model "Random Forest" --action importance

# Export predictions to CSV
python analysis_helpers.py --encoding Ordinal --model "KNN" --action export --output knn_predictions.csv
```

## Data Formats

### Predictions File (`.npz`)

```python
data = np.load('cv_results_seed42_*.npz', allow_pickle=True)

# Available fields:
predictions = data['predictions']      # Predicted labels (0, 1, 2)
true_labels = data['true_labels']      # True labels
fold_scores = data['fold_scores']      # F1 per fold
fold_indices = data['fold_indices']    # (fold_id, sample_idx) pairs
seed = data['seed']                    # Random seed
hyperparams = json.loads(str(data['hyperparams']))  # Hyperparameters
```

### Aggregated Results (`.json`)

```python
with open('aggregated_results.json', 'r') as f:
    agg = json.load(f)

# Key metrics:
mean_f1 = agg['mean_f1_macro']           # Average across seeds
std_f1 = agg['std_f1_macro']             # Stability measure
conf_matrix = agg['confusion_matrix']     # Confusion matrix
class_report = agg['classification_report']  # Per-class metrics
```

### Optuna Study (`.pkl`)

```python
with open('study.pkl', 'rb') as f:
    study = pickle.load(f)

# Access optimization history:
best_trial = study.best_trial
all_trials = study.trials
df_trials = study.trials_dataframe()

# Visualize:
import optuna
optuna.visualization.plot_optimization_history(study).show()
optuna.visualization.plot_param_importances(study).show()
```

## Directory Structure After Running

```
experiments/
├── best_hyperparameters.json           # Best params (compact)
├── optimization_summary_detailed.json  # Full results
├── detailed_results/                   # All predictions
│   ├── Ordinal/
│   │   ├── Logistic_Regression/
│   │   │   ├── cv_results_seed42_*.npz
│   │   │   ├── cv_results_seed123_*.npz
│   │   │   ├── ... (5 seeds total)
│   │   │   └── aggregated_results.json
│   │   ├── SVM_RBF/
│   │   └── ... (all models)
│   ├── One-Hot/
│   └── Full_Sequence/
└── optuna_studies/                     # Optimization histories
    ├── Ordinal/
    │   ├── Logistic_Regression_study.pkl
    │   └── ... (all models)
    ├── One-Hot/
    └── Full_Sequence/
```

## Tips

### 1. Start with Example Analyses
Run `python analysis_examples.py` first to see what's possible.

### 2. Check What's Available
```python
import os
from glob import glob

# See what models have been optimized
encodings = os.listdir('detailed_results/')
for enc in encodings:
    models = os.listdir(f'detailed_results/{enc}')
    print(f"{enc}: {models}")
```

### 3. Focus on Specific Questions
Don't try to analyze everything at once. Pick a specific question:
- "Which samples are hardest to classify?"
- "How stable is Random Forest compared to SVM?"
- "Which hyperparameters matter most?"

### 4. Use Visualizations
The plotting functions make it easy to spot patterns:
```python
# Quick visual comparison
plot_confusion_matrix('Ordinal', 'SVM (RBF)')
plot_seed_stability('Ordinal', 'Random Forest')
```

### 5. Export for External Tools
Export to CSV for analysis in R, Excel, or other tools:
```python
export_predictions_to_csv('Ordinal', 'Logistic Regression', 'predictions.csv')
```

## Common Questions

**Q: Which models support detailed results?**
A: **All of them!** Logistic Regression, SVM (RBF/Linear), Random Forest, LightGBM, KNN, Neural Network, and Gaussian Process.

**Q: How much disk space does this use?**
A: Typically 10-50 MB per model × encoding combination. Compressed `.npz` files are efficient.

**Q: Can I delete old results?**
A: Yes, just delete the corresponding directories. The system will regenerate on next run.

**Q: What if I only optimized some models?**
A: That's fine! The analysis functions will skip models without results.

**Q: Can I add more seeds?**
A: Yes, edit the `SEEDS` list in `hyperparameter_optimization.py` and re-run.

**Q: How do I reproduce a specific result?**
A: The seed, fold, and hyperparameters are all saved. Just reload the `.npz` file.

## Next Steps

1. **Run optimization** on your models of interest
2. **Explore with examples** using `analysis_examples.py`
3. **Dig deeper** with custom analyses using `analysis_helpers.py`
4. **Report findings** using the exported CSVs and plots

## Need Help?

- Check `DETAILED_RESULTS_README.md` for complete documentation
- Check `IMPLEMENTATION_SUMMARY.md` for technical details
- Look at `analysis_examples.py` for code examples
- All functions have detailed docstrings

## Happy Analyzing! 🎉
