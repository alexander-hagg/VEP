# VEP-ENaC: Variant Effect Prediction for ENaC Mutations

A machine learning framework for predicting the functional effects of mutations in the Epithelial Sodium Channel (ENaC).

## Overview

This project compares two complementary approaches for predicting mutation effects:

1. **Domain-Driven (Engineered Features)**: 35-40 features derived from:
   - Amino acid physicochemical properties (AAIndex)
   - BLOSUM62 substitution matrices
   - Structural features (RSA, B-factor, DSSP from PDB 6BQN)
   
2. **Data-Driven (Sequence Encoding)**: Up to 699 features from:
   - Full mutant sequence integer encoding
   - One-hot amino acid encoding (~43 features)
   - Ordinal encoding (4 features)

## Installation

```bash
# Clone repository
git clone https://github.com/your-org/VEP.git
cd VEP

# Create environment
mamba env create -f environment.yml
mamba activate vep

# Install package in development mode
pip install -e .
```

## Quick Start

```python
from vep.data import load_mutation_data, load_wildtype_sequences, get_encoder
from vep.training import simple_cross_validation

# Load and encode data
df = load_mutation_data(source='cleaned')
wt_seqs = load_wildtype_sequences()

encoder = get_encoder('fullseq')  # or 'ordinal', 'onehot', 'engineered'
X = encoder.fit_transform(df, wildtype_sequences=wt_seqs)
y = encoder.get_labels(df)

# Quick evaluation
result = simple_cross_validation(X, y, model_name='svm_rbf')
print(f"F1: {result['mean_f1']:.4f} ± {result['std_f1']:.4f}")
```

## Running Experiments

### Local Execution

```bash
# Full comparison (all models × all encodings)
python scripts/run_comparison.py

# Quick test run
python scripts/run_comparison.py --quick

# Specific models/encodings
python scripts/run_comparison.py \
    --models logistic_regression svm_rbf \
    --encodings ordinal fullseq
```

### HPC Execution (SLURM)

```bash
# Submit array job
sbatch scripts/hpc_job.sh

# Aggregate results after completion
./scripts/aggregate_results.sh
```

## Project Structure

```
VEP/
├── vep/                    # Main Python package
│   ├── config.py           # Configuration and constants
│   ├── data/               # Data loading and encoding
│   │   ├── loader.py       # Mutation data loading
│   │   └── encoders.py     # Ordinal, OneHot, FullSequence encoders
│   ├── features/           # Feature extraction
│   │   └── engineered.py   # AAIndex, BLOSUM62, structural features
│   ├── models/             # Model definitions
│   │   └── registry.py     # Model factory and HP spaces
│   └── training/           # Training pipelines
│       ├── cross_validation.py  # Nested CV
│       ├── evaluation.py   # Metrics and aggregation
│       └── runner.py       # Experiment runner
├── scripts/                # Execution scripts
│   ├── run_comparison.py   # Local comparison study
│   ├── hpc_job.sh          # SLURM array job
│   └── aggregate_results.sh
├── data/                   # Data files
│   ├── mutant_data.csv     # Mutation database
│   └── wildtype_sequences.json
├── results/                # Experiment outputs
├── archive/                # Archived legacy code
│   ├── noah_thesis_code/   # Noah Plingen's thesis (2024)
│   ├── src/                # Original postdoc code
│   └── experiments/        # Original experiment scripts
└── notebooks/              # Analysis notebooks
```

## Models

| Model | Description |
|-------|-------------|
| `logistic_regression` | L1/L2 regularized logistic regression |
| `svm_rbf` | Support Vector Machine with RBF kernel |
| `svm_linear` | Linear SVM |
| `random_forest` | Random Forest classifier |
| `lightgbm` | LightGBM gradient boosting |
| `knn` | K-Nearest Neighbors |

## Encodings

| Encoding | Features | Description |
|----------|----------|-------------|
| `ordinal` | 4 | Position + integer AA codes |
| `onehot` | ~43 | One-hot AA encoding |
| `fullseq` | ~700 | Full mutant sequence |
| `engineered` | ~35 | Domain knowledge features |

## Results

See `results/` directory for detailed experiment outputs.

### Summary (Preliminary)

| Approach | Best Model | Best F1 |
|----------|------------|---------|
| Domain-driven | Random Forest | ~0.50 |
| Data-driven | SVM (RBF) | ~0.59 |

## References

- Noah Plingen, "Machine Learning for Variant Effect Prediction in ENaC", Master Thesis, 2024
- PDB 6BQN: Human ENaC structure
- AAIndex: Amino acid physicochemical properties

## License

MIT License