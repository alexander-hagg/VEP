# VEP Repository Refactoring Plan

## Executive Summary

This document outlines a comprehensive plan to refactor the VEP (Variant Effect Prediction) repository to:
1. **Reproduce** Noah Plingen's Master thesis results
2. **Integrate** postdoc research results
3. **Compare** both approaches systematically
4. **Conclude** with scientific recommendations

---

## Part 1: Deep Dive - Key Differences Between Approaches

### 1.1 Data Sources & Preprocessing

| Aspect | Noah's Thesis | Postdoc Work |
|--------|---------------|--------------|
| **Raw Data File** | `noah_thesis_code/data/raw/mutant_data.csv` | `data/mutant_data.csv` (same source) |
| **Cleaned Data** | `mutant_data_cleaned.csv` (338 rows) | Processed on-the-fly |
| **Column Names** | Standardized lowercase (`species`, `protein_subunit`, `mutation_position`, `wildtype_aa`, `variant_aa`) | Original format (`Species`, `ENaC subunit`, `AA position`, `Initial AA`, `New AA`) |
| **Label Encoding** | Numeric: 0=loss, 1=no-net, 2=gain | Same mapping |
| **Delimiter** | Semicolon `;` | Semicolon `;` |
| **Data Cleaning** | Pre-cleaned, drops `measuring_technique` | Runtime filtering |

### 1.2 Feature Engineering

| Feature Category | Noah's Thesis | Postdoc Work |
|------------------|---------------|--------------|
| **Amino Acid Properties** | ✅ 8 properties from AAIndex (hydrophobicity, charge, MW, polarity, bulkiness, flexibility, α-helix propensity, β-sheet propensity) | ❌ Not used directly |
| **Property Changes** | ✅ Δ values (wildtype→variant) for all 8 properties | ❌ Not used |
| **Structural Features** | ✅ RSA, B-factor, Cβ density, secondary structure (DSSP + mmCIF) | ❌ Not used |
| **Evolutionary** | ✅ BLOSUM62 scores, MSA-aligned positions | ❌ Not used |
| **Sequence Encoding** | Ordinal/One-Hot for AA identity only | ✅ Full sequence integer encoding (699 features) |

**Total Features:**
- Noah: ~40 engineered features
- Postdoc: 4 (ordinal), ~43 (one-hot), or ~699 (full sequence)

### 1.3 Models Compared

| Model | Noah | Postdoc |
|-------|------|---------|
| Logistic Regression | ✅ | ✅ |
| SVM (RBF) | ✅ | ✅ |
| SVM (Linear) | ❌ | ✅ |
| Random Forest | ✅ | ✅ |
| LightGBM | ✅ | ✅ |
| KNN | ❌ | ✅ |
| Gaussian Process | ❌ | ✅ |
| Neural Network | ❌ | ✅ |

### 1.4 Evaluation Methodology

| Aspect | Noah's Thesis | Postdoc Work |
|--------|---------------|--------------|
| **CV Strategy** | Nested 5-fold stratified (outer) + Optuna inner | 5-fold stratified + multi-seed evaluation |
| **Seeds** | Single `RANDOM_STATE=42` | 5 seeds: [42, 123, 456, 789, 1011] |
| **Metric** | F1 macro | F1 macro |
| **HP Optimization** | Optuna (100 trials) | Optuna (configurable trials) |
| **Scaling** | RobustScaler | StandardScaler |
| **Class Imbalance** | `class_weight='balanced'` in models | `class_weight='balanced'` + label smoothing (NN) |

### 1.5 Dataset Configurations

**Noah's Studies:**
1. `cross_species_alpha_ordinal` - Alpha subunit, ordinal encoding
2. `cross_species_alpha_onehot` - Alpha subunit, one-hot encoding  
3. `cross_species_alpha` - Alpha subunit, full features
4. Data pooling variants: `mouse_alpha`, `human_alpha`, `mouse_all_subunits`, `human_all_subunits`, `full_dataset`

**Postdoc Studies:**
1. `Ordinal` - Position + AA (integer encoded)
2. `One-Hot` - Position + AA + species (one-hot)
3. `Full Sequence` - Complete mutant sequence (padded)

### 1.6 Results Comparison

**Noah's Best Result (Cluster):**
| Model | Dataset | F1 Score |
|-------|---------|----------|
| Random Forest | cross_species_alpha_ordinal | 0.50 ± 0.11 |
| LightGBM | cross_species_alpha_ordinal | 0.50 ± 0.10 |

**Postdoc's Best Result:**
| Model | Encoding | F1 Score |
|-------|----------|----------|
| SVM (RBF) | Full Sequence | 0.59 |
| KNN | Ordinal | 0.57 |

### 1.7 Key Differences Summary

1. **Feature Philosophy:**
   - Noah: Domain-driven feature engineering (protein properties, structure)
   - Postdoc: Data-driven encoding (let the model learn from sequence)

2. **Structural Information:**
   - Noah: Uses PDB 6BQN for structural features (RSA, B-factor, secondary structure)
   - Postdoc: No structural information

3. **Sample Handling:**
   - Noah: Pre-cleaned dataset with 338 samples
   - Postdoc: Runtime processing from 414 unique mutations / 764 rows

4. **Reproducibility:**
   - Noah: HPC cluster infrastructure with SLURM
   - Postdoc: Local execution with comprehensive logging

---

## Part 2: Refactoring Plan

### Phase 1: Repository Structure (New Layout)

```
VEP/
├── README.md                    # Updated project overview
├── REFACTORING_PLAN.md         # This document
├── pyproject.toml              # Modern Python packaging
├── environment.yml             # Conda environment (unified)
│
├── data/                       # Unified data directory
│   ├── raw/
│   │   ├── mutant_data.csv           # Original mutation data
│   │   ├── wildtype_sequences.json   # Wildtype sequences
│   │   ├── wildtype_fastas/          # FASTA files
│   │   └── structure_files/          # PDB/mmCIF structures
│   ├── processed/
│   │   ├── cleaned_mutations.csv     # Standardized cleaned data
│   │   ├── alignment_mapping.pkl     # MSA position mappings
│   │   └── feature_cache/            # Cached extracted features
│   └── external/
│       └── amino_acids_properties.csv
│
├── vep/                        # Main Python package
│   ├── __init__.py
│   ├── config.py               # Global configuration
│   │
│   ├── data/                   # Data loading & preprocessing
│   │   ├── __init__.py
│   │   ├── loader.py           # Unified data loading
│   │   ├── cleaning.py         # Data cleaning pipeline
│   │   └── encoders.py         # Encoding strategies
│   │
│   ├── features/               # Feature extraction (from Noah)
│   │   ├── __init__.py
│   │   ├── aa_properties.py    # Amino acid features
│   │   ├── structural.py       # Structural features
│   │   ├── evolutionary.py     # BLOSUM, MSA features
│   │   └── extractor.py        # Unified feature extractor
│   │
│   ├── models/                 # Model definitions
│   │   ├── __init__.py
│   │   ├── classical.py        # Sklearn models
│   │   ├── neural.py           # PyTorch models
│   │   └── gaussian.py         # GP models
│   │
│   ├── training/               # Training pipelines
│   │   ├── __init__.py
│   │   ├── cross_validation.py # CV strategies
│   │   ├── hyperopt.py         # Optuna optimization
│   │   └── evaluation.py       # Metrics & reporting
│   │
│   └── utils/                  # Shared utilities
│       ├── __init__.py
│       ├── download.py         # Data downloading
│       └── visualization.py    # Plotting functions
│
├── experiments/                # Experiment configurations
│   ├── noah_thesis/            # Reproduce Noah's experiments
│   │   ├── config.yaml
│   │   ├── run_encoding_study.py
│   │   ├── run_pooling_study.py
│   │   └── run_ablation_study.py
│   │
│   ├── postdoc/                # Postdoc experiments
│   │   ├── config.yaml
│   │   ├── run_encoding_comparison.py
│   │   └── run_noise_analysis.py
│   │
│   └── comparison/             # Head-to-head comparison
│       ├── compare_approaches.py
│       └── generate_report.py
│
├── results/                    # All experimental results
│   ├── noah_thesis/
│   │   ├── encoding_study/
│   │   ├── pooling_study/
│   │   └── ablation_study/
│   ├── postdoc/
│   │   ├── ordinal/
│   │   ├── onehot/
│   │   └── fullseq/
│   └── comparison/
│       └── unified_comparison.json
│
├── notebooks/                  # Analysis notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_noah_reproduction.ipynb
│   ├── 03_postdoc_results.ipynb
│   ├── 04_comparison_analysis.ipynb
│   └── 05_final_conclusions.ipynb
│
├── docs/                       # Documentation
│   ├── data_dictionary.md
│   ├── feature_descriptions.md
│   └── model_configurations.md
│
├── tests/                      # Unit tests
│   ├── test_data_loading.py
│   ├── test_features.py
│   └── test_models.py
│
└── archive/                    # Original code (preserved)
    ├── noah_thesis_code/       # Noah's original implementation
    ├── src/                    # Original postdoc src/
    └── old_experiments/        # Original experiments/
```

### Phase 2: Implementation Tasks

#### Task 2.1: Data Unification
- [ ] Create standardized data schema
- [ ] Merge column naming conventions
- [ ] Implement unified data loader with caching
- [ ] Document data lineage and transformations

#### Task 2.2: Feature Module Consolidation
- [ ] Port Noah's feature extractors to new `vep/features/` module
- [ ] Add postdoc's encoding strategies as feature options
- [ ] Create feature registry for easy selection
- [ ] Implement feature caching for reproducibility

#### Task 2.3: Model Registry
- [ ] Create unified model factory
- [ ] Standardize hyperparameter spaces
- [ ] Implement consistent cross-validation
- [ ] Add comprehensive logging

#### Task 2.4: Experiment Framework
- [ ] Create YAML-based experiment configuration
- [ ] Implement experiment runner with checkpointing
- [ ] Add result serialization and comparison tools
- [ ] Build automated report generation

### Phase 3: Reproduction & Validation

#### 3.1 Reproduce Noah's Results
1. Run encoding study (ordinal, one-hot, full features)
2. Run data pooling study (6 dataset configurations)
3. Run feature ablation study (40+ ablations)
4. **Target**: Match published F1 ≈ 0.50 ± 0.11

#### 3.2 Validate Postdoc Results
1. Run encoding comparison (ordinal, one-hot, full sequence)
2. Apply noise treatment strategies
3. Multi-seed evaluation
4. **Target**: Confirm F1 ≈ 0.57-0.59 for best models

### Phase 4: Unified Comparison

#### 4.1 Fair Comparison Setup
- Same train/test splits (fixed seeds)
- Same CV strategy (5-fold stratified, 5 seeds)
- Same evaluation metrics (F1 macro, per-class F1, confusion matrices)
- Same hardware constraints (or documented differences)

#### 4.2 Comparison Dimensions
1. **Feature Engineering vs. Sequence Encoding**
   - Noah's 40 engineered features vs. postdoc's 699-dim sequence
   
2. **Model Performance**
   - All models on all feature sets
   
3. **Data Scope**
   - Alpha-only vs. all subunits
   - Mouse-only vs. cross-species

4. **Computational Cost**
   - Training time
   - Feature extraction overhead
   - Memory requirements

### Phase 5: Conclusions & Recommendations

#### 5.1 Scientific Questions to Answer
1. Does domain knowledge (structural features) improve over raw sequence encoding?
2. Which model architecture is most robust for small biological datasets?
3. How does data pooling (species/subunits) affect generalization?
4. What is the practical performance ceiling given label noise?

#### 5.2 Deliverables
- [ ] Unified results table with statistical tests
- [ ] Feature importance analysis (tree-based models)
- [ ] Recommendation for production VEP pipeline
- [ ] Published code with reproducibility instructions

---

## Part 3: Implementation Timeline

### Week 1: Foundation
- [ ] Create new package structure
- [ ] Port data loading modules
- [ ] Set up testing infrastructure
- [ ] Archive original code

### Week 2: Feature & Model Modules
- [ ] Migrate Noah's feature extractors
- [ ] Migrate postdoc's encoders
- [ ] Create unified model registry
- [ ] Implement evaluation framework

### Week 3: Experiments
- [ ] Run Noah's reproduction experiments
- [ ] Run postdoc's validation experiments
- [ ] Generate comparison results
- [ ] Statistical analysis

### Week 4: Documentation & Conclusions
- [ ] Write analysis notebooks
- [ ] Document findings
- [ ] Create final report
- [ ] Clean up and tag release

---

## Part 4: Technical Decisions

### 4.1 Python Packaging
- Use `pyproject.toml` with `setuptools`
- Support `pip install -e .` for development
- Define optional dependencies for HPC vs. local

### 4.2 Configuration Management
- YAML files for experiment configs
- Hydra or simple dataclasses for runtime config
- Environment variables for paths

### 4.3 Result Storage
- JSON for metrics and hyperparameters
- NPZ for predictions and CV folds
- Pickle for Optuna studies (with version tracking)

### 4.4 Reproducibility
- Fixed random seeds throughout
- Hash-based cache invalidation for features
- Git commit SHA in all result files
- Docker/Singularity for cluster deployment

---

## Appendix: File Mapping (Old → New)

| Old Location | New Location |
|--------------|--------------|
| `noah_thesis_code/features/` | `vep/features/` |
| `noah_thesis_code/tuning/optuna_tuning.py` | `vep/training/hyperopt.py` |
| `noah_thesis_code/cluster/train_single_job.py` | `experiments/noah_thesis/` |
| `src/data_preprocessing.py` | `vep/data/encoders.py` |
| `src/nn_model.py` | `vep/models/neural.py` |
| `experiments/hyperparameter_optimization.py` | `vep/training/hyperopt.py` |
| `data/mutant_data.csv` | `data/raw/mutant_data.csv` |
| `data/wildtype_sequences.json` | `data/raw/wildtype_sequences.json` |
