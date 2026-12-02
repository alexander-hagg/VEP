# Cross-species augmentation for ENaC variant effect prediction

Code, data and manuscript for

> **The Potential for Cross-Species Augmentation to Improve Class-Specific Variant
> Effect Prediction for Human Epithelial Sodium Channels**
> Alexander Hagg, Noah Plingen, Karen Lizet Luján López, Mike Althaus, Karl N. Kirschner

This repository is the single entry point for the study: the curated dataset, the
feature extraction, the model comparison, the exact commands that produced every
number in the paper, and the LaTeX source of the manuscript.

**[`paper/paper.pdf`](paper/paper.pdf)** — compiled manuscript.

---

## What the study does

ENaC (epithelial sodium channel) missense variants are classified into three
functional classes — gain-of-function (GoF), loss-of-function (LoF) and
no-net-effect (NnE). Discriminating GoF from LoF matters clinically: they cause
Liddle syndrome and pseudohypoaldosteronism type 1, which require opposite
treatments.

Human ENaC data is thin (71 variants), mouse data is plentiful (225). The study
asks whether pooling mouse data helps *human* prediction, and answers it with a
paired design: ten classifiers × five feature sets × three cryo-EM templates,
evaluated in nested cross-validation where the **same human test folds** are shared
across the human-only, mouse-only and mixed training conditions — so a difference
between conditions cannot come from fold noise.

Headline result: no systematic improvement in macro-$F_1$ (mean $\Delta$ = +0.016
over 50 configurations), but a strong class-specific effect — the sparsest class
(LoF) gains most, and the best mixed model (RF on the NoPhysChem feature set)
reaches $F_1 = 0.545 \pm 0.122$ against $0.510 \pm 0.125$ for human-only. The paper
argues this is a masking effect: averaging over configurations hides the best
models, averaging over classes hides the rescued ones. Performance overall stays
below the level required for clinical use.

---

## Install

```bash
git clone https://github.com/alexander-hagg/VEP.git
cd VEP

mamba env create -f environment.yml     # or: conda env create -f environment.yml
mamba activate vep
pip install -e .
```

Python ≥ 3.10. The environment pins scikit-learn 1.9.0, PyTorch, LightGBM,
XGBoost, CatBoost, Optuna, imbalanced-learn and biopython. `environment.yml` is
the only supported specification.

## Check that the data is intact

```bash
python scripts/verify_data.py --features
```

This is the gate for the data claims in the paper: it re-derives the dataset counts
from the CSV, checks the provenance chain (502 raw → 362 cleaned → 296 used), and
builds all five feature matrices, checking shapes and that nothing is NaN. It exits
non-zero on any mismatch.

---

## Train your own model

### As a library

```python
from vep.data.loader import load_mutation_data
from vep.training.v3 import run_species_transfer_comparison_v3

# 296 curated variants (71 human / 225 mouse), use_flag_filter=True by default
df = load_mutation_data(source="curated")

results = run_species_transfer_comparison_v3(
    models=["random_forest"],
    encodings=["combined"],          # ordinal | onehot | fullseq | combined
    n_outer_folds=5,
    n_inner_folds=3,
    n_trials=30,                     # Optuna trials per inner fold
    seeds=[42],
    imbalance="cost_sensitive",      # v3 per-model class-imbalance strategy
    cv_splitter="position_ssp",      # group folds by (species, subunit, position)
    output_dir="results/my_run",
)
print(results.head())
```

For a single nested-CV run on your own feature matrix, use
`vep.training.v3.nested_cv_v3(X, y, groups, outer_cv, model_name=...)`.

### As a command

```bash
# Small end-to-end check (~minutes, no files written unless you pass --output-dir)
python scripts/experiments/run_comparison_v3.py --quick --seeds 42

# One model across all four encodings, three seeds
python scripts/experiments/run_comparison_v3.py \
    --models random_forest --encodings ordinal onehot fullseq combined \
    --seeds 42 43 44 --n-trials 50 --output-dir results/my_run
```

`--help` lists every option. `scripts/experiments/run_ablation_v3.py` runs the
feature-group ablation (physicochemical / structural / sequential-evolutionary);
`scripts/experiments/run_species_transfer_no_physchem.py` runs the NoPhysChem
condition.

---

## Reproduce the paper

### 1. Full experiment grid

The paper's results come from 250 runs per configuration: 10 models × 5 feature
sets × 3 templates × 5 outer folds × 50 seeds, with 250 Optuna trials per inner
fold. On an HPC cluster with SLURM, submit from the repository root:

```bash
bash scripts/hpc/submit_all_v3_max_parallel.sh    # 42 jobs, ~2 h, 8-16 cores each
bash scripts/hpc/submit_no_physchem_all.sh        # NoPhysChem condition
```

Three parallelisation tiers exist (6 / 42 / 180 jobs) — see the table in
[`scripts/hpc/`](scripts/hpc/) and the comments at the top of each submit script.
Every job is independent; results land in `results/zooimprovement_hpc_v3/`.

Locally, the same grid is reproducible (slowly) by looping the driver over
`--models` and `--encodings`; a 10-seed subset takes on the order of a day on a
16-core laptop.

`results/` is not part of the repository: the result tree is 78 GB of per-run
CSVs and 3 300 joblib models per configuration, and it lives on a separate
volume (the working copy has it as a symlink). Steps 2 and 3 need it. Either
run step 1, or restore the archived tree into `results/zooimprovement_hpc_v3/`
with the same layout — `ablation/`, `species_transfer/` and `seed_reports/`,
one directory per template (`6BQN`, `6WTH`, `6WTH_6BQN`).

### 2. Figures and tables

```bash
bash scripts/make_paper_assets.sh
```

Regenerates every figure and every LaTeX table/macro used by the paper from
`results/`, writing into `paper/figures/`, `paper/figures/v3/` and `paper/tables/`.
Each output file names the script that produced it in its header comment; they are
derived artifacts and must not be edited by hand.

Two caveats when comparing the output with what is committed:

- The numbers reproduce exactly, but some captions and significance marks do not.
  The tables in `paper/tables/` were generated by an earlier revision of
  `generate_v3_stats_tables.py` and then edited for the manuscript; the current
  script, for example, marks Wilcoxon-significant cells with dashes and italics
  and words the captions differently. Regenerating replaces those edits.
- Figures are regenerated with the current styling, so PDF bytes and some axis
  limits differ from the committed PDFs even though the plotted values agree.

Run `git status` after step 2 and decide per file whether to keep the regenerated
version.

### 3. The manuscript

The manuscript source is not kept in this repository; it ships with the
publication bundle. What this repository produces for it is the figure and table
set that `scripts/make_paper_assets.sh` writes:

```
paper/figures/         figures included by the manuscript
paper/figures/v3/      per-template figures
paper/tables/          LaTeX tables and the macros stats.tex
```

Dropping that output next to the manuscript's `paper.tex` and compiling it there
needs a TeX Live installation with the ACS `achemso` class
(`texlive-publishers`) and `mhchem`.

### Checkpoints

| Stage | Command | Expected |
|---|---|---|
| data | `python scripts/verify_data.py --features` | `all checks passed` |
| unit tests | `pytest` | 96 passed |
| driver smoke test | `run_comparison_v3.py --quick` | one summary row per condition |
| assets | `bash scripts/make_paper_assets.sh` | all figures/tables rewritten |

---

## Data

`data/2026-07-14_VEP_Revised_Data_KL.csv` — 306 curated rows, of which the 296
marked `Use (based on revision 14.07.2026) = Y` form the analysis set
(71 human, 225 mouse; 45 LoF / 138 NnE / 113 GoF; α 141, β 53, γ 102).
The four provenance files that back the paper's cleaning counts are in
`data/provenance/`; the structures and wildtype sequences are in `data/raw/`.

Full inventory, including which script reads which file:
**[`data/README.md`](data/README.md)**. Dataset deposited at Zenodo — the DOI is
given in the paper's Data and Code Availability section.

## Repository map

```
vep/                    Python package
├── config.py           paths, seeds, label mapping, PDB selection
├── data/               curated loader + ordinal/one-hot/full-sequence encoders
├── features/           engineered (50-feature) and structural feature extraction
├── models/registry.py  v2 model factory (kept for the baseline)
└── training/
    ├── cross_validation.py, runner.py, evaluation.py   v2 path
    └── v3/               the protocol the paper uses (per-model imbalance, grouped CV)
scripts/
├── experiments/        drivers: run_comparison_v3, run_ablation_v3, no_physchem
├── hpc/                SLURM submission scripts and per-job wrappers
├── paper/              figure and table generation (one script per artifact)
├── analysis/           hypothesis tests and per-class precision/recall figure
├── data/               duplicate audit
├── zooimprovement/     experiments that established the v3 protocol (+ unit tests)
└── verify_data.py      data gate
data/                   dataset, provenance chain, structures, wildtype sequences
paper/                  LaTeX source and tables (the manuscript itself is not kept here)
```

## Design documents

The v3 design notes (class-imbalance strategy, CV-splitter review) are working
documents kept outside the repository, under `plans/`. The code refers to them by
that path; they are not shipped here.

## Tests

```bash
pytest            # 96 tests: v3 model registry invariants, inner-CV behaviour,
                  # no-double-balancing, and the zooimprovement helpers
```

The suite takes about four minutes, most of it in one end-to-end nested-CV test.
If it stalls there instead of finishing, the machine is oversubscribed: XGBoost
defaults to one thread per core, and on a loaded host that thread pool can spin
without progressing. Cap it:

```bash
OMP_NUM_THREADS=4 pytest
```

## Licence and citation

MIT — see [`LICENSE`](LICENSE). Citation metadata in [`CITATION.cff`](CITATION.cff).
If you use the dataset, please cite the paper and the Zenodo deposit.
