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

## Running Full Comparison

```bash
# Run all models × all encodings × both datasets
python scripts/run_comparison.py

# Generate HTML report
python scripts/generate_report.py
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
│   ├── run_comparison.py     # Run comparison experiments
│   ├── generate_report.py    # Generate HTML report
│   └── hpc_job.sh            # SLURM job script
├── data/                     # Data files
│   ├── mutant_data.csv       # Raw mutation database (502 entries)
│   ├── wildtype_sequences.json
│   ├── raw/                  # Raw data files
│   │   ├── structure_files/  # PDB 6BQN structure and DSSP
│   │   └── wildtype_fastas/  # UniProt wildtype sequences
│   └── processed/            # Cleaned datasets
│       ├── cleaned_mutations.csv       # Filtered (362 entries)
│       ├── cleaned_mutations_nodup.csv # No duplicates (322 entries)
│       ├── noah_cleaned.csv            # Noah's dataset (337 entries)
│       └── wildtype_msa.fasta          # MSA for position alignment
├── results/                  # Experiment outputs
│   ├── comparison/           # Result JSON files
│   └── test_report_two_datasets.html
└── notebooks/                # Analysis notebooks
```

## Datasets

| Dataset | Samples | Duplicates | Use |
|---------|---------|------------|-----|
| `original` | 502 | 32.7% | Raw data |
| `cleaned_nodup` | 322 | 0% | **Recommended** - no data leakage |
| `noah` | 337 | 15.7% | Noah's thesis (for comparison only) |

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
