# Complete Comparison: Noah's Thesis Work vs. Postdoc's Refactored Work

**Date**: 2025-01-24  
**Purpose**: Document exact methodological differences between Noah Plingen's thesis approach and the refactored codebase

---

## Executive Summary

| Aspect | Noah's Approach | Postdoc's Approach |
|--------|----------------|-------------------|
| **Philosophy** | Domain-driven feature engineering | Data-driven sequence encoding |
| **Best F1 Score** | ~0.50 (LightGBM, 40 features) | ~0.59 (SVM/RF, 699-dim fullseq) |
| **Feature Count** | 40 engineered features | 4-699 dimensions (encoding-dependent) |
| **Code Complexity** | High (feature extraction from PDB/AAIndex) | Moderate (sequence mutation + encoding) |

---

## 1. Data Input

### Noah's Approach
- **Raw Data File**: `data/raw/mutant_data.csv` (semicolon-delimited)
- **Wildtype Sequences**: `data/raw/wildtype_sequences.json`
- **Additional Data Sources**:
  - PDB structure files (3FPP, 7TUU, etc.) for RSA, B-factor, secondary structure
  - AAIndex database (~566 biochemical properties)
  - BLOSUM62 substitution matrix
  - Structural alignment files
- **Dataset Filtering**:
  - Primary: Alpha subunit only (`protein_subunit == 'alpha'`)
  - Cross-species: Human + Mouse
  - Final cleaned dataset: `data/processed/mutant_data_cleaned.csv`
- **Sample Size**: ~485 mutations after filtering

### Postdoc's Approach
- **Raw Data File**: `data/mutant_data.csv` (semicolon-delimited)
- **Wildtype Sequences**: `data/wildtype_sequences.json`
- **Additional Data Sources**: None (self-contained)
- **Dataset Filtering**:
  - Removes non-numeric positions
  - Removes non-substitution mutations (kept only substitutions)
  - Configurable: Can filter by subunit/species via CLI
  - Default: `--data-source cleaned` (cleaned dataset)
- **Sample Size**: ~485 mutations (cleaned data)

**Key Difference**: Noah's approach requires external databases (PDB, AAIndex) and structural data. Postdoc's approach works with raw sequence data only.

---

## 2. Data Preprocessing

### Noah's Approach: Feature Engineering Pipeline

**Code Location**: `archive/noah_thesis_code/features/`

#### 2.1 Feature Extraction
Implemented in [`FeatureExtractor`](archive/noah_thesis_code/features/feature_extractor.py):
```python
class FeatureExtractor(BaseEstimator, TransformerMixin):
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # 1. Aligned positions from structural alignment
        aligned_position = generate_aligned_positions(X)
        
        # 2. Amino acid properties (15 features)
        aa_properties = generate_amino_acid_properties(X, expected_properties="all")
        
        # 3. Property changes (15 features)
        aa_property_changes = generate_amino_acid_property_changes(X)
        
        # 4. BLOSUM62 scores (1 feature)
        blosum_scores = generate_matrix_score(X, matrix_name="BLOSUM62")
        
        # 5. Structural features (~18 features)
        structural_features = get_structural_features(X)
        
        return result  # 40 total features
```

#### 2.2 Feature Groups (from [`globals.py`](archive/noah_thesis_code/configs/globals.py))

**Total**: 40 domain-driven features organized into:

1. **Physicochemical** (15 features):
   - Hydrophobicity: `wildtype_aa_hydrophobicity`, `variant_aa_hydrophobicity`, `aa_hydrophobicity_change`
   - Net charge: `wildtype_aa_net_charge`, `variant_aa_net_charge`, `aa_net_charge_change`
   - Molecular weight: `wildtype_aa_molecular_weight`, `variant_aa_molecular_weight`, `aa_molecular_weight_change`
   - Polarity: `wildtype_aa_polarity`, `variant_aa_polarity`, `aa_polarity_change`
   - Bulkiness: `wildtype_aa_bulkiness`, `variant_aa_bulkiness`, `aa_bulkiness_change`

2. **Structural** (18 features):
   - RSA (relative solvent accessibility): `wildtype_rsa`, `variant_rsa`, `rsa_change`
   - Secondary structure: `wildtype_secondary_structure`, `variant_secondary_structure`, `secondary_structure_change`
   - B-factor: `wildtype_b_factor`, `variant_b_factor`, `b_factor_change`
   - C-beta density: `wildtype_c_beta_density`, `variant_c_beta_density`, `c_beta_density_change`
   - Flexibility: `wildtype_flexibility`, `variant_flexibility`, `flexibility_change`
   - Propensities: `wildtype_helix_propensity`, `variant_helix_propensity`, `wildtype_sheet_propensity`, `variant_sheet_propensity`
   - Subunit: `protein_subunit` (categorical)
   - Unmappable flag: `unmappable_to_structure`

3. **Sequential/Evolutionary** (4 features):
   - `blosum62_score`
   - `species` (categorical)
   - `aligned_position` (from structural alignment)
   - `mutation_position` (1-based index)

4. **Single Letter Code** (3 features):
   - `wildtype_aa` (categorical)
   - `variant_aa` (categorical)
   - Derived: `aa_change` or `aa_non_change`

#### 2.3 Preprocessing Pipeline
```python
# For pooling datasets (full feature extraction)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', constant_impute_features),  # Impute structural NaNs
            ('scaler', RobustScaler())
        ]), numerical_columns),
        ('cat', OneHotEncoder(
            sparse_output=False, drop='first', handle_unknown='ignore'
        ), categorical_columns)
    ]
)
```

**Imputation Strategy**: Missing structural features (e.g., unmappable residues) imputed with constant values via [`constant_impute_features()`](archive/noah_thesis_code/features/structural_features.py).

---

### Postdoc's Approach: Sequence Encoding Pipeline

**Code Location**: `archive/src/data_preprocessing.py` (original), now `vep/data/loaders.py` + `vep/features/`

#### 2.1 Sequence Mutation
Implemented in [`apply_mutation()`](archive/src/data_preprocessing.py):
```python
def apply_mutation(wt_seq: str, position: int, variant_aa: str, 
                   mod_type: str) -> str:
    """
    Apply mutation to wildtype sequence.
    
    Supports:
    - Substitution: Replace AA at position
    - Deletion: Remove AA at position
    - Insertion: Insert AA at position
    - Stop: Truncate sequence at position
    """
    if mod_type == 'substitution':
        return wt_seq[:position-1] + variant_aa + wt_seq[position:]
    elif mod_type == 'deletion':
        return wt_seq[:position-1] + wt_seq[position:]
    # ... (insertion, stop)
```

**Note**: Postdoc's cleaned dataset uses **only substitutions**, so mutation types are homogeneous.

#### 2.2 Sequence Encoding Strategies

**A. Ordinal Encoding** (4 features):
```python
# Features: [mutation_position, wildtype_aa, variant_aa, species]
# Amino acids mapped to integers: A=1, C=2, ..., Y=20
# Species: mouse=0, human=1 (one-hot with drop_first)
# Scaling: RobustScaler on position, OrdinalEncoder + RobustScaler on AAs
```

**B. One-Hot Encoding** (~43 features):
```python
# mutation_position (scaled) + one-hot(wildtype_aa, variant_aa, species)
# 20 AAs × 2 + species + position ≈ 43 features
```

**C. Full Sequence Encoding** (699 dimensions):
```python
# Integer encode entire mutant sequence: [1, 7, 5, ..., 20]
# Each position = integer 1-20 (0 for padding/unknown)
# Max sequence length = 699 (human alpha ENaC)
# Example: Human alpha mutant → [1, 7, 5, ..., 20] (699 values)
```

**D. Engineered Features** (~35-40 features):
- Reimplementation of Noah's approach in [`vep/features/engineered.py`](vep/features/engineered.py)
- Uses [`amino_acids_properties.csv`](data/amino_acids_properties.csv) for biochemical features
- **No structural features** (RSA, B-factor, etc.) due to lack of PDB integration

#### 2.3 Preprocessing Pipeline
```python
# Encoding-specific scalers applied in vep/training/runner.py
if encoding in ['ordinal', 'engineered']:
    scaler = RobustScaler()
elif encoding in ['onehot', 'fullseq']:
    scaler = StandardScaler()

# No missing value imputation (sequences always complete)
```

**Key Difference**: Noah's features are domain-driven (require expert knowledge + external data). Postdoc's features are data-driven (automatic from sequence).

---

## 3. Models and Hyperparameters

### Noah's Approach

**Code Location**: [`archive/noah_thesis_code/tuning/optuna_tuning.py`](archive/noah_thesis_code/tuning/optuna_tuning.py)

#### 3.1 Models Evaluated
1. **Logistic Regression**
2. **SVM** (combined RBF/Linear via kernel selection)
3. **Random Forest**
4. **LightGBM**

**Total**: 4 models

#### 3.2 Hyperparameter Spaces

**Logistic Regression**:
```python
C = trial.suggest_float('C', 1e-4, 1e4, log=True)
penalty = trial.suggest_categorical('penalty', ['l1', 'l2'])
solver = trial.suggest_categorical('solver', ['liblinear', 'saga'])
max_iter = trial.suggest_int('max_iter', 500, 2000)
class_weight = 'balanced'
random_state = 42
n_jobs = -1
```

**SVM**:
```python
C = trial.suggest_float('C', 1e-4, 1e3, log=True)  # Narrower range
kernel = trial.suggest_categorical('kernel', ['linear', 'rbf'])
gamma = trial.suggest_float('gamma', 1e-5, 1e1, log=True) if kernel == 'rbf'
class_weight = 'balanced'
random_state = 42
```

**Random Forest**:
```python
n_estimators = trial.suggest_int('n_estimators', 50, 500)
max_depth = trial.suggest_int('max_depth', 3, 15)
min_samples_split = trial.suggest_float('min_samples_split', 0.05, 0.2)
min_samples_leaf = trial.suggest_float('min_samples_leaf', 0.02, 0.1)
max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', 0.3, 0.6, 0.9])
class_weight = 'balanced'
random_state = 42
n_jobs = -1
```

**LightGBM**:
```python
learning_rate = trial.suggest_float('learning_rate', 0.01, 0.2, log=True)
num_leaves = trial.suggest_int('num_leaves', 5, 64)
max_depth = trial.suggest_int('max_depth', 3, 8)
min_child_samples = trial.suggest_int('min_child_samples', 5, 50)
subsample = trial.suggest_float('subsample', 0.5, 0.9)
colsample_bytree = trial.suggest_float('colsample_bytree', 0.5, 0.9)
reg_alpha = trial.suggest_float('reg_alpha', 1e-5, 1, log=True)
reg_lambda = trial.suggest_float('reg_lambda', 1e-5, 1, log=True)
class_weight = 'balanced'
random_state = 42
```

#### 3.3 Optimization Strategy
- **Library**: Optuna with TPE sampler
- **Trials**: 100 per model-encoding pair (configurable)
- **Timeout**: 300 seconds (5 minutes)
- **Inner CV**: 3-5 folds (stratified)
- **Outer CV**: 5 folds (stratified)
- **Seeds**: **Single seed (42)** for all experiments
- **Metric**: F1 macro-averaged
- **Class Weighting**: Always `balanced`

---

### Postdoc's Approach

**Code Location**: [`vep/models/registry.py`](vep/models/registry.py), [`vep/training/cross_validation.py`](vep/training/cross_validation.py)

#### 3.1 Models Evaluated
1. **Logistic Regression**
2. **SVM (RBF)**
3. **SVM (Linear)**
4. **Random Forest**
5. **LightGBM**
6. **K-Nearest Neighbors** (added)

**Total**: 6 models (8 if Neural Network and Gaussian Process included in archived code)

#### 3.2 Hyperparameter Spaces

**Logistic Regression**:
```python
C = trial.suggest_float('C', 1e-3, 1e3, log=True)
penalty = trial.suggest_categorical('penalty', ['l1', 'l2'])
solver = 'saga'  # FIXED (multiclass support with L1/L2)
max_iter = trial.suggest_int('max_iter', 500, 2000)
class_weight = 'balanced'
random_state = seed  # Multi-seed support
n_jobs = -1
```

**SVM (RBF)**:
```python
C = trial.suggest_float('C', 0.1, 100.0, log=True)  # Different range
gamma = trial.suggest_float('gamma', 0.001, 10.0, log=True)
class_weight = 'balanced'
random_state = seed
kernel = 'rbf'  # Separate models for RBF/Linear
```

**SVM (Linear)**:
```python
C = trial.suggest_float('C', 0.1, 100.0, log=True)
class_weight = 'balanced'
random_state = seed
kernel = 'linear'
```

**Random Forest**:
```python
n_estimators = trial.suggest_int('n_estimators', 50, 500)
max_depth = trial.suggest_int('max_depth', 3, 20)  # Deeper trees
min_samples_split = trial.suggest_int('min_samples_split', 2, 20)  # Integer instead of float
min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2', None])
class_weight = 'balanced'
random_state = seed
n_jobs = -1
```

**LightGBM**:
```python
learning_rate = trial.suggest_float('learning_rate', 0.01, 0.3, log=True)
num_leaves = trial.suggest_int('num_leaves', 20, 150)  # More leaves
max_depth = trial.suggest_int('max_depth', 3, 15)  # Deeper
min_child_samples = trial.suggest_int('min_child_samples', 5, 50)
subsample = trial.suggest_float('subsample', 0.6, 1.0)
colsample_bytree = trial.suggest_float('colsample_bytree', 0.6, 1.0)
reg_alpha = trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True)
reg_lambda = trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True)
n_estimators = trial.suggest_int('n_estimators', 50, 500)  # Added
class_weight = 'balanced'
random_state = seed
```

**K-Nearest Neighbors** (new):
```python
n_neighbors = trial.suggest_int('n_neighbors', 3, 15)
weights = trial.suggest_categorical('weights', ['uniform', 'distance'])
metric = trial.suggest_categorical('metric', ['euclidean', 'manhattan'])
```

#### 3.3 Optimization Strategy
- **Library**: Optuna with TPE sampler
- **Trials**: 50 per model-encoding-seed combination (default, configurable)
- **Timeout**: None (runs full trials)
- **Inner CV**: 5 folds (stratified)
- **Outer CV**: 5 folds (stratified)
- **Seeds**: **5 seeds (42, 123, 456, 789, 1011)** for robust estimates
- **Metric**: F1 macro-averaged
- **Class Weighting**: Always `balanced`

**Key Differences**:
1. **Multi-seed evaluation**: Postdoc uses 5 seeds for robustness; Noah uses single seed (42)
2. **Hyperparameter ranges**: Postdoc uses different ranges (e.g., wider C for SVM, deeper trees for RF)
3. **Model separation**: Postdoc separates SVM-RBF and SVM-Linear into distinct models
4. **Additional models**: KNN added in refactored code

---

## 4. Validation Strategy

### Noah's Approach

**Code Location**: [`archive/noah_thesis_code/tuning/optuna_tuning.py`](archive/noah_thesis_code/tuning/optuna_tuning.py)

```python
def perform_nested_cv(
    X, y, preprocessor, model_name,
    outer_cv_folds=5,
    inner_cv_folds=3,  # Fewer inner folds
    n_trials=15,
    use_all_samples=False,
    use_all_features=False
):
    # Outer loop: Evaluate generalization
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
        # Inner loop: Hyperparameter optimization
        study, best_params = run_hyperparameter_tuning(
            X_train_outer, y_train_outer,
            n_trials=n_trials,
            cv_folds=inner_cv_folds,  # 3 folds
            ...
        )
        
        # Train best model on outer training set
        best_model = get_model_with_best_params(model_name, best_params)
        pipeline = Pipeline([('preprocessor', preprocessor), ('classifier', best_model)])
        pipeline.fit(X_train_outer, y_train_outer)
        
        # Evaluate on outer test set
        y_pred_outer = pipeline.predict(X_test_outer)
        fold_score = f1_score(y_test_outer, y_pred_outer, average='macro')
        
        outer_scores.append(fold_score)
```

**Summary**:
- **Outer CV**: 5 folds
- **Inner CV**: 3-5 folds (typically 3 for speed)
- **Random State**: 42 (fixed)
- **Repetitions**: None (single run per model-encoding)
- **Parallelization**: `n_jobs=-1` for sklearn models

---

### Postdoc's Approach

**Code Location**: [`vep/training/cross_validation.py`](vep/training/cross_validation.py)

```python
def nested_cross_validation(
    X, y, model_name, encoding,
    n_outer_folds=5,
    n_inner_folds=5,
    seeds=[42, 123, 456, 789, 1011],  # Multi-seed
    n_trials=50,
    ...
) -> NestedCVResult:
    # Multi-seed outer loop
    for seed in seeds:
        outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        
        for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
            # Inner loop: Hyperparameter optimization
            study = optuna.create_study(...)
            study.optimize(objective, n_trials=n_trials)
            
            # Reconstruct best params from study.best_trial (fixed)
            best_params = get_hyperparameter_space(model_name, study.best_trial, encoding)
            
            # Train best model
            best_model = get_model(model_name, **best_params, random_state=seed)
            pipeline.fit(X_train_outer, y_train_outer)
            
            # Evaluate on outer test set
            y_pred_outer = pipeline.predict(X_test_outer)
            fold_score = f1_score(y_test_outer, y_pred_outer, average='macro')
            
            fold_results.append(FoldResult(...))
        
        seed_results.append(SeedResult(...))
    
    # Aggregate across seeds
    return NestedCVResult(
        overall_mean_f1=np.mean(per_seed_f1),
        overall_std_f1=np.std(per_seed_f1),
        ...
    )
```

**Summary**:
- **Outer CV**: 5 folds
- **Inner CV**: 5 folds (more robust)
- **Random States**: [42, 123, 456, 789, 1011] (5 seeds)
- **Repetitions**: 5 (one per seed)
- **Parallelization**: `n_jobs=1` (Optuna handles parallelization)

**Key Difference**: Postdoc's multi-seed approach provides confidence intervals and robustness estimates. Noah's single-seed approach is faster but less robust to random variation.

---

## 5. Output and Postprocessing

### Noah's Approach

**Output Files** (from [`train_single_job.py`](archive/noah_thesis_code/cluster/train_single_job.py)):
```python
result = {
    'dataset_name': dataset_name,
    'model_name': model_name,
    'outer_fold': outer_fold,
    'species': species,
    'protein_subunit': protein_subunit,
    'train_size': len(y_train),
    'test_size': len(y_test),
    
    # Hyperparameter optimization
    'n_trials': n_trials,
    'best_params': best_params,
    'best_cv_score': study.best_value,
    
    # Performance metrics
    'test_f1_score': test_f1,
    'classification_report': report_dict,
    'confusion_matrix': cm.tolist(),
    
    # Metadata
    'timestamp': datetime.now().isoformat(),
    'duration_seconds': duration_seconds,
}

# Save to: results/{dataset_name}/{model_name}/fold_{outer_fold}.json
```

**Aggregation** (from [`summarize_results_on_cluster.py`](archive/noah_thesis_code/cluster/summarize_results_on_cluster.py)):
- Aggregates JSON results across folds
- Computes mean/std F1 scores
- Generates summary tables and plots
- Output: `summary_report.json`, `summary_plots.png`

**Best Results** (from archived experiments):
```
Model: LightGBM
Encoding: Engineered features (40 features)
Dataset: Cross-species alpha
F1 Score: 0.50 ± 0.XX (5-fold CV, seed=42)
```

---

### Postdoc's Approach

**Output Files** (from [`vep/training/cross_validation.py`](vep/training/cross_validation.py)):
```python
@dataclass
class NestedCVResult:
    model_name: str
    encoding: str
    dataset_name: str
    seed_results: list[SeedResult]
    
    overall_mean_f1: float
    overall_std_f1: float
    per_seed_f1: list[float]
    
    n_samples: int
    n_features: int
    n_outer_folds: int
    n_inner_folds: int
    n_seeds: int
    timestamp: str
    
    def to_dict(self) -> dict:
        return {
            'model_name': self.model_name,
            'encoding': self.encoding,
            'overall_mean_f1': self.overall_mean_f1,
            'overall_std_f1': self.overall_std_f1,
            'per_seed_f1': self.per_seed_f1,  # [0.55, 0.58, 0.59, 0.60, 0.57]
            ...
        }
    
    def save(self, path: str) -> None:
        # Save to: results/{model_name}_{encoding}_{dataset_name}.json
```

**Aggregation** (from [`scripts/run_comparison.py`](scripts/run_comparison.py)):
- Saves detailed results per model-encoding pair
- Optionally generates comparison plots
- Output directory: `results/comparison_YYYYMMDD_HHMMSS/`

**Best Results** (from validation run):
```
Model: SVM (RBF) / Random Forest
Encoding: Full Sequence (699 dimensions)
Dataset: Cleaned (485 mutations)
F1 Score: 0.59 ± 0.05 (5-fold CV, 5 seeds)
```

**Key Differences**:
1. **Granularity**: Postdoc saves per-seed results; Noah saves per-fold results
2. **Structure**: Postdoc uses dataclasses for type safety; Noah uses dicts
3. **Aggregation**: Postdoc computes multi-seed statistics; Noah computes single-seed fold statistics

---

## 6. Computational Requirements

### Noah's Approach
- **Cluster**: SLURM-based HPC (required for PDB/AAIndex downloads)
- **Parallelization**: Job arrays (one job per fold)
- **Memory**: ~8-16 GB per job (structural data + feature extraction)
- **Runtime**: ~10-30 minutes per job (100 trials)
- **Total Jobs**: 4 models × 3 encodings × 5 folds = 60 jobs
- **Dependencies**: Biopython, PDB parser, AAIndex, structure alignment tools

### Postdoc's Approach
- **Cluster**: Optional (can run locally)
- **Parallelization**: Multi-core (Optuna + sklearn n_jobs)
- **Memory**: ~2-4 GB (sequence encoding only)
- **Runtime**: ~5-15 minutes per model-encoding pair (50 trials × 5 seeds)
- **Total Jobs**: 6 models × 4 encodings = 24 experiments (can run sequentially)
- **Dependencies**: Minimal (pandas, numpy, sklearn, optuna)

**Key Difference**: Noah's approach requires HPC infrastructure and external data. Postdoc's approach is lightweight and portable.

---

## 7. Code Architecture

### Noah's Approach
```
noah_thesis_code/
├── configs/
│   └── globals.py              # FEATURE_GROUPS, RANDOM_STATE=42
├── features/
│   ├── feature_extractor.py    # Main FeatureExtractor class
│   ├── aa_features.py          # AAIndex-based features
│   ├── structural_features.py  # PDB-based features (RSA, B-factor)
│   ├── sequence_features.py    # BLOSUM62 scores
│   └── position_features.py    # Structural alignment
├── preprocessing/
│   └── transformers.py         # Data aggregation decorators
├── tuning/
│   └── optuna_tuning.py        # Hyperparameter optimization
├── cluster/
│   ├── train_single_job.py     # Single job executor
│   ├── submit_jobs.sh          # SLURM submission script
│   └── summarize_results_on_cluster.py
└── data/
    ├── raw/
    │   ├── mutant_data.csv
    │   ├── wildtype_sequences.json
    │   └── pdb_files/          # PDB structures
    └── processed/
        └── mutant_data_cleaned.csv
```

**Architecture**: Modular feature extraction with heavy reliance on external data sources.

---

### Postdoc's Approach
```
vep/
├── config.py                   # Global config (DEFAULT_SEEDS, paths)
├── data/
│   ├── loaders.py              # Load datasets
│   └── preprocessing.py        # Sequence mutation
├── features/
│   ├── ordinal.py              # Ordinal encoding
│   ├── onehot.py               # One-hot encoding
│   ├── fullseq.py              # Full sequence encoding
│   └── engineered.py           # Engineered features (Noah's subset)
├── models/
│   └── registry.py             # Model factory + HP spaces
├── training/
│   ├── cross_validation.py     # Nested CV with multi-seed
│   └── runner.py               # Experiment orchestration
└── scripts/
    └── run_comparison.py       # CLI for running experiments

data/
├── mutant_data.csv
├── wildtype_sequences.json
└── amino_acids_properties.csv  # Biochemical properties only
```

**Architecture**: Streamlined pipeline with self-contained encoding strategies.

---

## 8. Key Methodological Differences

| Aspect | Noah | Postdoc |
|--------|------|---------|
| **Feature Philosophy** | Expert-driven (biology-informed) | Data-driven (sequence-informed) |
| **External Dependencies** | PDB, AAIndex, alignment tools | None |
| **Feature Count** | 40 (fixed) | 4-699 (encoding-dependent) |
| **Structural Data** | Yes (RSA, B-factor, secondary structure) | No |
| **Evolutionary Data** | Yes (BLOSUM62, alignment) | No (BLOSUM62 optional in engineered) |
| **Encoding Strategies** | 1 (engineered features) | 4 (ordinal, onehot, fullseq, engineered) |
| **Models** | 4 (LR, SVM, RF, LGBM) | 6 (LR, SVM-RBF, SVM-Linear, RF, LGBM, KNN) |
| **Seeds** | 1 (42) | 5 (42, 123, 456, 789, 1011) |
| **Inner CV Folds** | 3 | 5 |
| **Optimization Trials** | 100 | 50 |
| **Best F1** | ~0.50 (LGBM, engineered) | ~0.59 (SVM/RF, fullseq) |
| **Interpretability** | High (domain features) | Low (sequence embeddings) |
| **Reproducibility** | Medium (requires PDB/AAIndex) | High (self-contained) |
| **Computational Cost** | High (HPC required) | Low (laptop sufficient) |

---

## 9. Performance Comparison

### Noah's Best Results (from thesis)
```
Model: LightGBM
Encoding: Engineered (40 features)
Dataset: Cross-species alpha
F1 Score: 0.50 ± 0.XX
Seed: 42 (single)
```

### Postdoc's Best Results (from validation)
```
Model: SVM (RBF) / Random Forest
Encoding: Full Sequence (699 dimensions)
Dataset: Cleaned (485 mutations)
F1 Score: 0.59 ± 0.05
Seeds: [42, 123, 456, 789, 1011]
```

**Performance Gain**: +0.09 F1 score (~18% relative improvement)

---

## 10. Conclusions

### Advantages of Noah's Approach
1. **Interpretability**: Features have clear biological meaning (e.g., hydrophobicity change)
2. **Domain Knowledge**: Incorporates expert understanding of ENaC structure/function
3. **Structural Context**: Uses 3D structure information (RSA, B-factor)
4. **Evolutionary Context**: Incorporates BLOSUM62 and structural alignment
5. **Hypothesis Testing**: Can test importance of specific feature groups (e.g., "Do structural features improve predictions?")

### Disadvantages of Noah's Approach
1. **Complexity**: Requires PDB files, AAIndex database, alignment tools
2. **Maintenance**: External dependencies may break (PDB format changes)
3. **Scalability**: Cannot generalize to proteins without PDB structures
4. **Performance**: Lower F1 score (~0.50)
5. **Reproducibility**: Requires HPC cluster and external data downloads

---

### Advantages of Postdoc's Approach
1. **Performance**: Higher F1 score (~0.59)
2. **Simplicity**: Self-contained (no external data)
3. **Reproducibility**: Fully reproducible with minimal dependencies
4. **Scalability**: Can handle any protein with a sequence
5. **Robustness**: Multi-seed evaluation provides confidence intervals
6. **Flexibility**: Multiple encoding strategies (ordinal, onehot, fullseq, engineered)

### Disadvantages of Postdoc's Approach
1. **Interpretability**: Full sequence encoding is a "black box"
2. **Feature Engineering**: Engineered features lack structural data (RSA, B-factor)
3. **Domain Knowledge**: Does not leverage 3D structure or evolutionary context
4. **Overfitting Risk**: High-dimensional full sequence (699D) may overfit small dataset

---

## 11. Recommendations

### For Interpretation and Hypothesis Testing
→ Use **Noah's approach** with domain-driven features to understand biological mechanisms.

### For Prediction Performance
→ Use **Postdoc's approach** with full sequence encoding for maximum F1 score.

### For Production Deployment
→ Use **Postdoc's approach** (ordinal or onehot) for lightweight, portable models.

### For Future Work
→ **Hybrid approach**: Combine Noah's structural features (RSA, B-factor) with postdoc's full sequence encoding for best of both worlds.

---

## 12. Reproducibility Checklist

### To Reproduce Noah's Results:
1. Download PDB structures (3FPP, 7TUU)
2. Download AAIndex database
3. Run structural alignment
4. Extract features: `python noah_thesis_code/features/feature_extractor.py`
5. Run optimization: `sbatch noah_thesis_code/cluster/submit_jobs.sh`
6. Aggregate results: `python noah_thesis_code/cluster/summarize_results_on_cluster.py`

### To Reproduce Postdoc's Results:
1. Ensure Mamba environment is active: `mamba activate vep`
2. Verify data files exist: `data/mutant_data.csv`, `data/wildtype_sequences.json`
3. Run comparison: `python scripts/run_comparison.py --models svm_rbf random_forest --encodings fullseq --data-source cleaned --n-seeds 5 --n-trials 50`
4. Results saved to: `results/comparison_YYYYMMDD_HHMMSS/`

---

**End of Comparison Document**
