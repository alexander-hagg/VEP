# VEP-ENaC: Variant Effect Prediction for ENaC Mutations

A machine learning framework for predicting the functional effects of mutations in the Epithelial Sodium Channel (ENaC).

## Overview

This project compares **domain-driven** vs **data-driven** approaches for predicting mutation effects on ENaC ion channels. ENaC mutations cause clinical conditions:
- **Gain-of-function** → Liddle Syndrome (hypertension)
- **Loss-of-function** → Pseudohypoaldosteronism Type 1 (salt wasting)

### Approaches Compared

| Approach | Features | Description |
|----------|----------|-------------|
| **Domain-Driven** | 31-37 | AAIndex properties, BLOSUM62, PDB structural features |
| **Data-Driven** | 4-699 | Ordinal, One-hot, or Full sequence encoding |

### Key Finding

No statistically significant difference between approaches (p=0.80). Best performance: **Random Forest + Noah's structural features** (F1 ≈ 0.53).

## Installation

```bash
# Clone repository
git clone https://github.com/your-org/VEP.git
cd VEP

# Create environment
mamba env create -f environment.yml
mamba activate vep

# Install package
pip install -e .
```

## Quick Start

```python
from vep.data.loader import load_mutation_data, load_wildtype_sequences
from vep.data.encoders import get_encoder
from vep.training.cross_validation import nested_cross_validation

# Load data (322 unique mutations, duplicates removed)
df = load_mutation_data(source='cleaned_nodup')
wt_seqs = load_wildtype_sequences()

# Encode features
encoder = get_encoder('ordinal', scale=False)  # scale=False, scaling done in CV
X = encoder.fit_transform(df, wildtype_sequences=wt_seqs)
y = encoder.get_labels(df)

# Run nested cross-validation
result = nested_cross_validation(
    X, y,
    model_name='random_forest',
    encoding='ordinal',
    n_outer_folds=5,
    n_inner_folds=5,
    n_trials=50,
)
print(f"F1: {result.overall_mean_f1:.4f} ± {result.overall_std_f1:.4f}")
```

## Running Experiments

### Local runs

```bash
# All models × all encodings × default dataset (cleaned_nodup)
python scripts/experiments/run_comparison.py

# Species-transfer experiment (human-only vs mouse-only vs mixed)
python scripts/experiments/run_comparison.py --species-transfer

# Specific models, encodings, and dataset
python scripts/experiments/run_comparison.py \
    --models random_forest lightgbm \
    --encodings ordinal engineered \
    --data-sources cleaned_nodup cleaned_noconflict

# Feature-group ablation study
python scripts/experiments/run_ablation.py --data-source cleaned_nodup
```

### Datasets

| `--data-sources` value | Samples | Description |
|------------------------|---------|-------------|
| `cleaned_nodup` | 322 | **Default** — exact and conflicting duplicates removed (keep-first) |
| `cleaned_noconflict` | 286 | Conflict-free — additionally removes 36 mutations with contradictory labels |
| `noah` | 337 | Noah's thesis dataset (for comparison) |
| `original` | 502 | Raw mutation database |

Before using `cleaned_noconflict`, generate the file once:

```bash
python scripts/data/analyze_duplicates.py
```

### HPC / SLURM

All SLURM scripts live in `scripts/hpc/`. Submit from the **repository root**:

```bash
# Main species-transfer experiment
sbatch scripts/hpc/hpc_species_transfer.sh

# Species-transfer on conflict-free dataset (sensitivity check)
sbatch scripts/hpc/hpc_species_transfer_noconflict.sh

# Feature-group ablation
sbatch scripts/hpc/hpc_ablation.sh

# Feature-group ablation on conflict-free dataset
sbatch scripts/hpc/hpc_ablation_noconflict.sh
```

### Paper assets

```bash
# Regenerate all figures, tables, and LaTeX macros
bash scripts/hpc/regenerate_paper_assets.sh

# Individual scripts (run from repo root)
python scripts/paper/generate_paper_figures.py
python scripts/paper/generate_stats_tables.py
python scripts/paper/generate_ablation_figures.py
python scripts/paper/generate_report.py          # HTML report
python scripts/paper/generate_hp_table.py        # Hyperparameter table
```

## Improvement Experiments

Four standalone experiments exploring ways to push beyond the current F1 ≈ 0.54 ceiling. Each lives in `scripts/experiments/improvement/` and runs **independently** — the baseline pipeline is never modified.

All experiments default to `--data-source curated` and `--encoding combined` with a LightGBM model. Results are saved to `results/improvement/exp*/` as JSON (override with `--output-dir`).

### exp00 — Matched Baseline

Runs the standard nested CV pipeline (`StratifiedKFold`) from the main codebase, matching the exact parameters used in exp01–04. This replaces the old species-transfer baseline which used 10 seeds and a different data split.

```bash
conda activate vep
python scripts/experiments/improvement/exp00_baseline.py

# Match species-transfer seed count
python scripts/experiments/improvement/exp00_baseline.py --n-seeds 10
```

### exp01 — StratifiedGroupKFold (no position leakage)

Uses `StratifiedGroupKFold` grouped by `mutation_position` so the same position never appears across train and test folds. Full nested CV with Optuna HP search.

```bash
conda activate vep
pip install optuna

# Quick test (1 seed, 10 trials)
python scripts/experiments/improvement/exp01_stratified_group_cv.py \
    --n-seeds 1 --n-trials 10

# Full run
python scripts/experiments/improvement/exp01_stratified_group_cv.py \
    --n-seeds 5 --n-trials 50
```

### exp02 — Cost-Sensitive HP Search (LightGBM)

Custom Optuna objective for LightGBM that fixes class 0 (NNE) and class 2 (GOF) weights at 1.0 and searches for the optimal LoF weight in [1.0, 15.0] via `sample_weight`.

```bash
python scripts/experiments/improvement/exp02_cost_sensitive_hp.py \
    --n-trials 50 --lof-weight-max 15.0
```

### exp03 — Post-Hoc Probability Threshold Tuning

Uses `scipy.optimize.minimize` (Nelder-Mead) to learn three probability multipliers [0.1, 5.0] from out-of-fold predictions. Multipliers are applied to test-fold probabilities before argmax. Also reports default-argmax F1 for comparison.

```bash
mamba install scipy
python scripts/experiments/improvement/exp03_threshold_tuning.py \
    --encoding combined --n-trials 50
```

### exp04 — SMOTENC Data Augmentation

Uses `SMOTENC` from `imbalanced-learn` to safely oversample the minority class without corrupting one-hot categorical features. SMOTENC is applied strictly inside CV folds only.

```bash
mamba install imbalanced-learn scipy
python scripts/experiments/improvement/exp04_smotenc_augmentation.py \
    --encoding combined --k-neighbors 3
```

**Categorical feature indices:** The script auto-detects them by encoding type. For `combined`/`engineered` it assumes the last 5 columns are one-hot; for `onehot` it marks all AA columns as categorical. Pass explicit indices if the auto-detection is wrong:

```bash
python scripts/experiments/improvement/exp04_smotenc_augmentation.py \
    --categorical-indices 31 32 33 34 35
```

### EVALUATE all 4 experiments

```bash
python scripts/experiments/improvement/evaluate_improvements.py
```

## Project Structure

```
VEP/
├── vep/                      # Main Python package
│   ├── config.py             # Configuration and constants
│   ├── data/                 # Data loading and encoding
│   │   ├── loader.py         # Mutation data loading
│   │   └── encoders.py       # Ordinal, OneHot, FullSequence encoders
│   ├── features/             # Feature extraction
│   │   ├── engineered.py     # AAIndex, BLOSUM62 features
│   │   └── noah_original.py  # Noah's thesis features (PDB structural)
│   ├── models/               # Model definitions
│   │   └── registry.py       # Model factory and HP spaces
│   └── training/             # Training pipelines
│       ├── cross_validation.py  # Nested CV with Optuna HP tuning
│       ├── evaluation.py     # Metrics and aggregation
│       └── runner.py         # Experiment runner
├── scripts/                  # Execution scripts
│   ├── experiments/          # Runnable experiment scripts
│   │   ├── run_comparison.py # Main comparison (models × encodings × datasets)
│   │   └── run_ablation.py   # Feature-group leave-one-out ablation
│   ├── hpc/                  # SLURM job scripts
│   │   ├── hpc_species_transfer.sh
│   │   ├── hpc_species_transfer_noconflict.sh
│   │   ├── hpc_ablation.sh
│   │   ├── hpc_ablation_noconflict.sh
│   │   └── regenerate_paper_assets.sh
│   ├── paper/                # Figure and table generation
│   │   ├── generate_paper_figures.py
│   │   ├── generate_stats_tables.py
│   │   ├── generate_ablation_figures.py
│   │   ├── generate_report.py
│   │   ├── generate_hp_table.py
│   │   ├── generate_species_comparison_report.py
│   │   └── apply_glossaries.py
│   └── data/                 # Data processing utilities
│       ├── analyze_duplicates.py   # Audit + generate noconflict CSV
│       └── export_combined_feature_inventory.py
├── data/                     # Data files
│   ├── mutant_data.csv       # Raw mutation database (502 entries)
│   ├── wildtype_sequences.json
│   ├── raw/                  # Raw data files
│   │   ├── structure_files/  # PDB 6BQN structure and DSSP
│   │   └── wildtype_fastas/  # UniProt wildtype sequences
│   └── processed/            # Cleaned datasets
│       ├── cleaned_mutations.csv            # Filtered (362 entries)
│       ├── cleaned_mutations_nodup.csv      # No duplicates (322 entries)
│       ├── cleaned_mutations_noconflict.csv # Conflict-free (286 entries)
│       ├── noah_cleaned.csv                 # Noah's dataset (337 entries)
│       ├── duplicate_audit.csv              # Full duplicate audit log
│       ├── conflicting_annotations.csv      # 36 conflict groups
│       └── wildtype_msa.fasta               # MSA for position alignment
├── results/                  # Experiment outputs
│   ├── comparison/           # Result JSON files
│   └── test_report_two_datasets.html
└── notebooks/                # Analysis notebooks
```

## Datasets

| Dataset | Samples | Description |
|---------|---------|-------------|
| `original` | 502 | Raw mutation database |
| `cleaned_nodup` | 322 | **Default** — exact + conflicting dups removed (keep-first) |
| `cleaned_noconflict` | 286 | Conflict-free — 36 irresolvable-label mutations also removed |
| `noah` | 337 | Noah's thesis dataset (for comparison only) |

`cleaned_noconflict` is generated by `scripts/data/analyze_duplicates.py` and is not tracked in git. Run it once after cloning.

## Models

| Model | HP Optimization |
|-------|-----------------|
| `logistic_regression` | C, penalty, l1_ratio |
| `svm_rbf` | C, gamma |
| `svm_linear` | C |
| `random_forest` | n_estimators, max_depth, min_samples_split |
| `lightgbm` | n_estimators, learning_rate, num_leaves |
| `knn` | n_neighbors, weights, metric |

## Encodings

| Encoding | Features | Description |
|----------|----------|-------------|
| `ordinal` | 4 | Position + integer AA codes |
| `onehot` | 45 | One-hot AA + species |
| `fullseq` | 699 | Full mutant sequence |
| `engineered` | 37 | AAIndex + BLOSUM62 + structural |
| `engineered_original` | 31 | Noah's PDB-enhanced features |

## Results Summary

Best configurations on `cleaned_nodup` dataset:

| Model | Encoding | F1 Score |
|-------|----------|----------|
| Random Forest | engineered_original | **0.538** |
| LightGBM | engineered_original | 0.522 |
| Random Forest | ordinal | 0.510 |

See [results/test_report_two_datasets.html](results/test_report_two_datasets.html) for full analysis.

## References

- Noah Plingen, "Machine Learning for Variant Effect Prediction in ENaC", Master Thesis, University of Amsterdam, 2024
- PDB 6BQN: Human ENaC cryo-EM structure
- AAIndex: Amino acid index database

## License

MIT License
