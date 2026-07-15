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

# Load curated data (with use_flag filtering)
df = load_mutation_data(source='curated', use_flag_filter=True)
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

## Datasets

### Primary Dataset (Curated)

The main dataset is now **`data/2026-07-14_VEP_Revised_Data_KL.csv`** — a manually curated ENaC mutation dataset with 307 rows. Each row has a `Use (based on revision 14.07.2026)` column with `Y`/`N` values. When `use_flag_filter=True` is passed to `load_mutation_data()`, only rows with `Y` are kept (296 rows). The 10 rows marked `N` are excluded from experiments.

Older datasets remain in `data/` for reference:

| `--data-sources` value | Samples | Description |
|------------------------|---------|-------------|
| `curated` | 296 (after Y-filter) | **Default for v3** — manually curated, with `use_flag` column |
| `cleaned_nodup` | 322 | Exact and conflicting duplicates removed (keep-first) |
| `cleaned_noconflict` | 286 | Conflict-free — additionally removes 36 mutations with contradictory labels |
| `noah` | 337 | Noah's thesis dataset (for comparison) |
| `original` | 502 | Raw mutation database |

Before using `cleaned_noconflict`, generate the file once:

```bash
python scripts/data/analyze_duplicates.py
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

### HPC / SLURM (v3 Campaign)

All v3 SLURM scripts live in `scripts/hpc/`. Submit from the **repository root**:

#### Quick Start (Recommended)

```bash
# Submit 6 coarse-grained jobs (all PDBs, all models, all encodings)
bash scripts/hpc/submit_all_v3_jobs_with_models.sh
```

This submits 6 SLURM jobs in parallel:
- 3 ablation jobs (one per PDB structure: 6BQN, 6WTH, 6WTH_6BQN)
- 3 species-transfer jobs (one per PDB structure)

Each uses 64 cores / 128 GB RAM. Total wall time: ~6-8 hours.

#### Faster Turnaround

```bash
# Submit 42 fine-grained jobs (runs in ~2 hours if enough cores available)
bash scripts/hpc/submit_all_v3_max_parallel.sh
```

#### Monitor Progress

```bash
# Check job status
squeue -u $USER

# View live output
tail -f logs/vep_ablation_curated_v3_JOB_ID.out
```

#### Check Results After Completion

```bash
ls results/zooimprovement_hpc_v3/ablation/*/*/summary.json
ls results/zooimprovement_hpc_v3/species_transfer/*/*/summary.json
```

#### Optional Overrides

```bash
# Use fewer seeds, different imbalance strategy, skip model saving
V3_SEEDS="42 43 44 45 46" \
V3_IMBALANCE=ros \
V3_SAVE_MODELS=false \
bash scripts/hpc/submit_all_v3_jobs_with_models.sh
```

#### Manual Individual Submission

```bash
# Single PDB ablation
sbatch --export=PDB_ID=6BQN,PSEUDO_RESOLUTION=1 scripts/hpc/hpc_ablation_v3.sh

# Single PDB species transfer
sbatch --export=PDB_ID=6WTH_6BQN,PSEUDO_RESOLUTION=1 scripts/hpc/hpc_species_transfer_v3.sh
```

#### Output Directory Structure

```
results/zooimprovement_hpc_v3/
├── ablation/6BQN/v3_hpc_ablation_featuregroup/
├── ablation/6WTH/v3_hpc_ablation_featuregroup/
├── ablation/6WTH_6BQN/v3_hpc_ablation_featuregroup/
├── species_transfer/6BQN/v3_hpc_species_ssp/
├── species_transfer/6WTH/v3_hpc_species_ssp/
└── species_transfer/6WTH_6BQN/v3_hpc_species_ssp/
```

Each contains `results.csv`, `summary.json`, and optionally `models/` (if model saving is enabled).

### Paper Assets

#### v3 (Current — uses curated dataset with zooimprovement_hpc_v3 results)

All v3 scripts default to **PDB 6BQN** (the primary human ENaC structure). Pass `--pdb 6WTH` or `--pdb 6WTH_6BQN` to use other structures. Results are read from `results/zooimprovement_hpc_v3/` and written to `paper/figures/v3/` and `paper/tables/`.

```bash
# Species-transfer figures (heatmaps, bar charts, Wilcoxon) — default PDB 6BQN
python scripts/paper/generate_v3_paper_figures.py
python scripts/paper/generate_v3_paper_figures.py --pdb 6WTH_6BQN  # other PDB
python scripts/paper/generate_v3_paper_figures.py --encoding combined  # single encoding

# Feature-group ablation figures — default PDB 6BQN
python scripts/paper/generate_v3_ablation_figures.py
python scripts/paper/generate_v3_ablation_figures.py --pdb 6WTH_6BQN

# All LaTeX tables (full_results, top_results, perclass_f1, hp_table,
# ablation, stats, wilcoxon, reduced_features) — default PDB 6BQN
python scripts/paper/generate_v3_stats_tables.py
python scripts/paper/generate_v3_stats_tables.py --pdb 6WTH_6BQN

# Per-class ΔF1 bar chart (KNN, SVM-RBF, XGBoost, combined encoding) — default PDB 6BQN
python scripts/paper/generate_per_class_delta_figure.py
python scripts/paper/generate_per_class_delta_figure.py --pdb 6WTH_6BQN

# Structural coverage figure — SI section, always uses all PDBs
python scripts/paper/generate_structure_coverage_v3.py
```

**Output files produced:**

| Script | Outputs |
|--------|---------|
| `generate_v3_paper_figures.py` | `paper/figures/v3/{delta_f1_heatmap,macro_delta_f1_bar,wilcoxon_heatmap,per_class_f1_*,encoding_comparison,top_models_bar}*.pdf` |
| `generate_v3_ablation_figures.py` | `paper/figures/v3/{ablation_relative_drop,ablation_single_group,ablation_heatmap}*.pdf` |
| `generate_v3_stats_tables.py` | `paper/tables/{full_results,top_results,perclass_f1,hp_table,ablation,stats,wilcoxon,reduced_features}.tex` |
| `generate_per_class_delta_figure.py` | `paper/figures/v3/per_class_delta_bar_<PDB_ID>.pdf` |
| `generate_structure_coverage_v3.py` | `paper/figures/v3/structure_coverage.{pdf,png}` |

## Project Structure

```
VEP/
├── vep/                      # Main Python package
│   ├── config.py             # Configuration and constants
│   ├── data/                 # Data loading and encoding
│   │   ├── loader.py         # Mutation data loading (supports use_flag_filter)
│   │   └── encoders.py       # Ordinal, OneHot, FullSequence encoders
│   ├── features/             # Feature extraction
│   │   ├── engineered.py     # AAIndex, BLOSUM62 features
│   │   └── noah_original.py  # Noah's thesis features (PDB structural)
│   ├── models/               # Model definitions
│   │   └── registry.py       # Model factory and HP spaces
│   └── training/             # Training pipelines
│       ├── cross_validation.py  # Nested CV with Optuna HP tuning
│       ├── evaluation.py     # Metrics and aggregation
│       └── runner.py         # Experiment runner (v3 runners use use_flag_filter=True)
├── scripts/                  # Execution scripts
│   ├── experiments/          # Runnable experiment scripts
│   │   ├── run_comparison.py # Main comparison (models × encodings × datasets)
│   │   ├── run_comparison_v3.py  # v3 species-transfer comparison
│   │   ├── run_ablation.py   # Feature-group leave-one-out ablation
│   │   ├── run_ablation_v3.py    # v3 ablation
│   │   └── improvement/      # Standalone improvement experiments
│   ├── hpc/                  # SLURM job scripts
│   │   ├── submit_all_v3_jobs_with_models.sh  # 6-job submission (recommended)
│   │   ├── submit_all_v3_max_parallel.sh      # 42-job submission (faster)
│   │   ├── hpc_ablation_v3.sh
│   │   ├── hpc_ablation_v3_model.sh
│   │   ├── hpc_species_transfer_v3.sh
│   │   ├── hpc_species_transfer_v3_encoding.sh
│   │   ├── hpc_ablation_noconflict.sh
│   │   ├── hpc_species_transfer_noconflict.sh
│   │   ├── V3_CHANGES.md
│   │   ├── HPC_CHANGES.md
│   │   └── regenerate_paper_assets.sh
│   ├── paper/                # Figure and table generation
│   │   ├── generate_paper_figures.py
│   │   ├── generate_v3_paper_figures.py
│   │   ├── generate_stats_tables.py
│   │   ├── generate_v3_stats_tables.py
│   │   ├── generate_ablation_figures.py
│   │   ├── generate_v3_ablation_figures.py
│   │   ├── generate_report.py
│   │   ├── generate_hp_table.py
│   │   ├── generate_species_comparison_report.py
│   │   └── apply_glossaries.py
│   ├── data/                 # Data processing utilities
│   │   ├── analyze_duplicates.py
│   │   └── export_combined_feature_inventory.py
│   └── zooimprovement/       # Zoo improvement experiments
│       ├── common.py         # Shared utilities (includes filter_curated())
│       ├── exp01_group_cv.py
│       ├── exp02_curated_filter.py
│       ├── exp03_class_imbalance.py
│       ├── exp04_species_transfer.py
│       ├── exp05_scaling.py
│       ├── exp06_modification_type.py
│       ├── exp07_optuna_objective.py
│       ├── exp08_feature_importance.py
│       ├── exp09_perclass_metrics.py
│       ├── exp10_baselines.py
│       └── run_all.sh
├── data/                     # Data files
│   ├── 2026-07-14_VEP_Revised_Data_KL.csv  # Primary curated dataset (307 rows)
│   ├── VEP Revised data 08062026 KL.csv     # Previous version (for reference)
│   ├── mutant_data.csv       # Raw mutation database (502 entries)
│   ├── wildtype_sequences.json
│   ├── raw/                  # Raw data files
│   │   ├── structure_files/  # PDB 6BQN, 6WTH structures and DSSP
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
│   ├── zooimprovement_hpc_v3/  # v3 HPC campaign results
│   │   ├── ablation/
│   │   └── species_transfer/
│   ├── comparison/
│   └── improvement/
├── paper/                    # LaTeX source for the paper
│   ├── paper.tex
│   ├── figures/v3/           # v3 figures
│   └── tables/               # LaTeX table snippets
├── plans/                    # Planning documents
│   ├── v3_class_imbalance.md
│   ├── v3_species_transfer_cv_splitter_review.md
│   ├── v3_table_generation_plan.md
│   └── zoocode_report_update_plan.md
├── noah_thesis_code/         # Original thesis codebase (for reference)
└── report_zoocode_13062026.md  # Latest results report
```

## Models

| Model | HP Optimization |
|-------|-----------------|
| `logistic_regression` | C, penalty, l1_ratio |
| `svm_rbf` | C, gamma |
| `svm_linear` | C |
| `random_forest` | n_estimators, max_depth, min_samples_split |
| `lightgbm` | n_estimators, learning_rate, num_leaves |
| `knn` | n_neighbors, weights, metric |
| `mlp` | hidden_layer_sizes, alpha, learning_rate_init |
| `gaussian_nb` | var_smoothing |
| `xgboost` | n_estimators, learning_rate, max_depth |
| `catboost` | iterations, learning_rate, depth |

## Encodings

| Encoding | Features | Description |
|----------|----------|-------------|
| `ordinal` | 4 | Position + integer AA codes |
| `onehot` | 45 | One-hot AA + species |
| `fullseq` | 699 | Full mutant sequence |
| `combined` | 41 | Ordinal + engineered features (v3 default) |
| `engineered` | 37 | AAIndex + BLOSUM62 + structural |
| `engineered_original` | 31 | Noah's PDB-enhanced features |

## Results Summary

### v3 HPC Campaign (latest)

Best configurations on the curated dataset (296 rows after `use_flag` filtering):

| Model | Encoding | PDB | Mixed-Train F1 |
|-------|----------|-----|-----------------|
| KNN | combined | 6WTH_6BQN | **0.491** |
| SVM-RBF | combined | 6WTH_6BQN | 0.485 |
| Random Forest | combined | 6BQN | 0.478 |

Key finding: KNN and SVM-RBF now outperform gradient-boosted trees. CatBoost showed a performance reversal (−0.032).

### Previous Results (v2, cleaned_nodup)

| Model | Encoding | F1 Score |
|-------|----------|----------|
| Random Forest | engineered_original | **0.538** |
| LightGBM | engineered_original | 0.522 |
| Random Forest | ordinal | 0.510 |

See [report_zoocode_13062026.md](report_zoocode_13062026.md) for the full latest results report.

## Key Changes

- **Dataset updated** to `data/2026-07-14_VEP_Revised_Data_KL.csv` with `use_flag` filtering (10 rows excluded, 296 used)
- **`use_flag_filter` parameter** added to `load_mutation_data()` in [`vep/data/loader.py`](vep/data/loader.py) — defaults to `False` for backward compatibility
- **v3 HPC scripts** updated to reference the new CSV and pass `use_flag_filter=True`
- **Column mapping** handles both old (`08.06.2026`) and new (`14.07.2026`) column names

## References

- Noah Plingen, "Machine Learning for Variant Effect Prediction in ENaC", Master Thesis, University of Amsterdam, 2024
- PDB 6BQN: Human ENaC cryo-EM structure
- PDB 6WTH: Human ENaC beta subunit
- AAIndex: Amino acid index database

## License

MIT License
