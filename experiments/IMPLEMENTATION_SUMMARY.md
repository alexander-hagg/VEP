# Comprehensive Data Saving Implementation Summary

## What Has Been Added

The hyperparameter optimization script (`hyperparameter_optimization.py`) has been enhanced with comprehensive data saving capabilities to enable in-depth post-hoc analysis.

## Key Changes

### 1. Detailed Cross-Validation Results Saving

**New Function: `save_detailed_cv_results()`**
- Saves all predictions, true labels, fold scores, and fold indices for each seed
- Stored as compressed `.npz` files (efficient storage)
- One file per seed per model × encoding combination
- Includes hyperparameters used for that evaluation

**New Function: `_evaluate_seed_cv()` Enhanced**
- Now supports `return_predictions=True` parameter for detailed evaluation
- Returns complete fold-by-fold predictions instead of just aggregate scores
- Supports `needs_scaling=True` for models like KNN that require StandardScaler

### 2. Model-Specific Detailed Evaluation

**New Function: `evaluate_best_model_detailed()`**
- Runs full cross-validation with all seeds using best hyperparameters
- Saves predictions for each seed and fold
- Computes comprehensive aggregate metrics:
  - Confusion matrix (aggregated across all seeds)
  - Classification report (precision, recall, F1 per class)
  - Seed-level statistics (mean, std)
  - Per-fold scores across all evaluations
- Saves both individual seed results and aggregated metrics

**Supported Models:**
- Logistic Regression
- SVM (RBF)
- SVM (Linear)  
- Random Forest
- LightGBM
- K-Nearest Neighbors
- **Neural Network** (custom PyTorch training)
- **Gaussian Process** (GPyTorch variational inference)

All models now have full detailed evaluation support!

### 3. Optuna Study Persistence

**Enhancement in `run_optimization_for_encoding()`**
- Saves complete Optuna study objects as `.pkl` files
- Enables post-hoc analysis of optimization trajectory
- Can extract hyperparameter importances
- Can visualize convergence plots

### 4. Enhanced Results Saving

**Enhanced Function: `save_best_hyperparameters()`**
- Creates two output files:
  1. `best_hyperparameters.json` - Compact format with best params only
  2. `optimization_summary_detailed.json` - Comprehensive format with all metrics
- Includes study metadata (number of trials, best trial number)
- Merges with existing results (incremental updates)
- Stores detailed evaluation results when available

### 5. Directory Structure

```
experiments/
├── best_hyperparameters.json              # Best hyperparameters (compact)
├── optimization_summary_detailed.json     # Full summary with all metrics
├── optimization_report.txt                # Human-readable report
├── detailed_results/                      # New: CV results per model
│   ├── Ordinal/
│   │   ├── Logistic_Regression/
│   │   │   ├── cv_results_seed42_*.npz   # All predictions for seed 42
│   │   │   ├── cv_results_seed123_*.npz
│   │   │   ├── cv_results_seed456_*.npz
│   │   │   ├── cv_results_seed789_*.npz
│   │   │   ├── cv_results_seed1011_*.npz
│   │   │   └── aggregated_results.json   # Aggregated metrics
│   │   ├── SVM_RBF/
│   │   └── ...
│   ├── One-Hot/
│   └── Full_Sequence/
└── optuna_studies/                        # New: Optuna study objects
    ├── Ordinal/
    │   ├── Logistic_Regression_study.pkl
    │   └── ...
    ├── One-Hot/
    └── Full_Sequence/
```

## What Gets Saved

### For Each Model × Encoding Combination:

1. **Cross-Validation Results** (`.npz` files)
   - Shape: 5 files per model (one per seed)
   - Contents: predictions, true_labels, fold_scores, fold_indices, hyperparams
   - Total evaluations: 5 seeds × 5 folds = 25 data points per model

2. **Aggregated Results** (`aggregated_results.json`)
   - Mean and std F1 score across seeds
   - Mean and std fold scores
   - Complete confusion matrix
   - Classification report (sklearn format)
   - Per-class precision, recall, F1, support
   - Individual seed summaries

3. **Optuna Study** (`.pkl` file)
   - Complete optimization history
   - All trials and their hyperparameters
   - Trial scores
   - Can be used for importance analysis

4. **Best Hyperparameters** (in JSON files)
   - Optimal parameter values
   - Mean F1 score
   - Study metadata
   - Timestamp

## Usage

### Running Optimization (saves everything automatically)

```bash
# Run all models on all encodings
python hyperparameter_optimization.py

# Run specific models (saves detailed results)
python hyperparameter_optimization.py --models lr,svm-rbf,rf

# Run specific encodings
python hyperparameter_optimization.py --encodings ordinal,onehot
```

### Analyzing Saved Results

```python
# Use the helper module
from analysis_helpers import *

# Load all predictions for a model
df = load_cv_results('Ordinal', 'Logistic Regression')

# Load aggregated metrics
metrics = load_aggregated_results('Ordinal', 'Logistic Regression')

# Analyze prediction consistency across seeds
consistency = analyze_prediction_consistency('Ordinal', 'Logistic Regression')

# Find difficult samples
difficult = find_difficult_samples('Ordinal', 'Logistic Regression', threshold=0.7)

# Plot confusion matrix
fig = plot_confusion_matrix('Ordinal', 'Logistic Regression')

# Analyze seed stability
fig = plot_seed_stability('Ordinal', 'Logistic Regression')

# Get hyperparameter importance
importance = get_hyperparameter_importance('Ordinal', 'Logistic Regression')

# Export all predictions to CSV
export_predictions_to_csv('Ordinal', 'Logistic Regression', 'predictions.csv')
```

### Command-Line Analysis

```bash
# Check prediction consistency
python analysis_helpers.py --encoding Ordinal --model "Logistic Regression" --action consistency

# Plot confusion matrix
python analysis_helpers.py --encoding Ordinal --model "Logistic Regression" --action confusion

# Find difficult samples
python analysis_helpers.py --encoding Ordinal --model "Logistic Regression" --action difficult

# Export predictions
python analysis_helpers.py --encoding Ordinal --model "Logistic Regression" --action export --output results.csv
```

## Benefits

### 1. Reproducibility
- All random seeds saved
- Complete hyperparameter history available
- Can reproduce any result exactly

### 2. In-Depth Analysis
- Identify difficult samples (inconsistent predictions)
- Analyze per-class performance
- Study seed-to-seed variation
- Examine fold-level patterns

### 3. Model Comparison
- Compare prediction patterns across models
- Identify systematic errors
- Analyze confusion patterns
- Evaluate stability metrics

### 4. Hyperparameter Insights
- Extract importance from Optuna studies
- Visualize optimization trajectories
- Understand parameter sensitivity
- Identify optimal ranges

### 5. Incremental Updates
- Run partial optimizations
- Merge new results with existing
- Preserve previous optimizations
- Timestamp-based tracking

## Technical Details

### Storage Format
- **NPZ files**: Compressed numpy archives (efficient for arrays)
- **JSON files**: Human-readable, easy to parse
- **Pickle files**: Full Python objects (Optuna studies)

### Memory Efficiency
- Compression used for all array data
- Individual files per seed (parallelizable loading)
- Aggregated summaries for quick overview

### Data Integrity
- Timestamps on all files
- Seeds recorded for reproducibility
- Hyperparameters saved with predictions
- Validation through multiple seeds

## Files Created

### New Files
1. `DETAILED_RESULTS_README.md` - Comprehensive documentation
2. `analysis_helpers.py` - Python module for result analysis

### Enhanced Files
1. `hyperparameter_optimization.py` - Added saving functionality throughout

### Generated During Runs
- `detailed_results/*/` - CV predictions and metrics
- `optuna_studies/*/` - Optimization histories
- `optimization_summary_detailed.json` - Complete results summary

## Next Steps

### Recommended Analyses

1. **Sample-Level Analysis**
   - Identify consistently misclassified samples
   - Analyze features of difficult samples
   - Compare across models

2. **Class-Level Analysis**
   - Which classes are hardest to predict?
   - What are common confusion patterns?
   - Per-class model rankings

3. **Stability Analysis**
   - Which models are most stable across seeds?
   - Which hyperparameters affect stability most?
   - Fold-to-fold variation patterns

4. **Hyperparameter Analysis**
   - Parameter importance rankings
   - Optimal ranges per encoding
   - Interaction effects

5. **Error Analysis**
   - What features characterize errors?
   - Are errors consistent across models?
   - Can ensembling reduce errors?

## Example Analyses

See `DETAILED_RESULTS_README.md` for comprehensive examples including:
- Prediction consistency analysis
- Hyperparameter sensitivity studies
- Per-class performance breakdown
- Cross-seed stability evaluation
- Complete prediction extraction

## Limitations

- Large models may generate substantial data (hundreds of MB)
- Optuna studies can be memory-intensive for large trial counts
- Neural Network and Gaussian Process evaluations are slower due to their training complexity

## Future Enhancements

Potential additions:
- [ ] Per-trial predictions (not just best hyperparameters)
- [ ] Probability predictions (not just class labels)
- [ ] Feature importance analysis integration
- [ ] Automatic report generation with all analyses
- [ ] Interactive visualization dashboard
