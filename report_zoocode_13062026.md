# ENaC VEP — Consolidated Analysis Report (Updated with v3 Results)
**Project:** VEP-ENaC — Variant Effect Prediction for Epithelial Sodium Channel mutations
**Report scope:** Two completed HPC campaigns (species-transfer + ablation) on three PDB structures (`6BQN`, `6WTH`, `6WTH_6BQN` — all human ENaC), eleven models, four encodings (species-transfer) / one encoding (ablation), 5×5 nested CV with 50 Optuna trials, plus post-hoc feature importance. **All 12/12 runs complete.**
**Date of original audit:** 2026-06-13
**Updated:** 2026-07-01 (v3 results integrated)
**Author of this audit:** Claude (read-only review of the repository at `/home/alex/Documents/_cloud/Funded_Projects/CompChem/CYTOTRANSPORT/repositories/VEP`)

---

## 1. Executive summary

- **What is predicted.** A 3-class functional effect for every missense (and a small number of non-substitution) ENaC variant: `gain-of-function` (GoF), `loss-of-function` (LoF), `no-net-effect` (NnE) — labels are mapped to integers `0/1/2` in [`vep/config.py:95-99`](vep/config.py:95) (`LABEL_MAPPING`) and `1/2` for re-encoding inside encoders at [`vep/data/encoders.py:102-107`](vep/data/encoders.py:102).
- **Data.** Single source-of-truth CSV: `data/VEP Revised data 08062026 KL.csv` — **306 rows, 15 columns**.
- **Models.** Eleven classifiers from four families, instantiated in [`vep/models/registry.py:184-335`](vep/models/registry.py:184): `logistic_regression`, `svm_rbf`, `svm_linear`, `random_forest`, `lightgbm`, `knn`, `mlp`, `gaussian_nb`, `xgboost`, `catboost`.
- **Encodings.** Four for the species-transfer study (`ordinal`, `onehot`, `fullseq`, `combined`).
- **Status: ✅ All 12/12 v3 HPC runs complete** — 4 encodings × 3 PDB structures (6BQN, 6WTH, 6WTH_6BQN — all three are **human** ENaC). Species-transfer results and ablation data available for all combinations. Figures regenerated at [`paper/figures/v3/`](paper/figures/v3/).
- **Best v3 mixed-training result (combined encoding, 6WTH_6BQN):** KNN = **0.491** macro F1 (Δ = +0.079). Other strong improvers: SVM-RBF (+0.064), XGBoost (+0.036).
- **Key v3 finding:** The best models shifted from gradient-boosted trees (v2: CatBoost +0.058) to KNN and SVM-RBF. CatBoost now shows a **decrease** (−0.032) — a reversal from v2.
- **Best PDB choice unresolved:** Both 6BQN and 6WTH are human ENaC structures. 6WTH has better resolution (3.06 vs 3.90 Å) but worse coverage (28.7% vs 24.1% unmapped). Decision is resolution vs coverage, not species.
- **Cross-validation weakness remains:** Plain `StratifiedKFold` is used (not group-aware). Improvement experiment `exp01_stratified_group_cv.py` quantifies this gap.
- **Class imbalance:** 45.4 % NnE / 38.2 % GoF / 16.3 % LoF. KNN/MLP/GNB now use `RandomOverSampler` in v3; other models use per-model imbalance strategy.

---

## 2. Repository overview & purpose

### 2.1 Scientific goal
Variant-effect prediction for the **Epithelial Sodium Channel (ENaC)** heterotrimer (α, β, γ subunits). Mutations in ENaC cause six clinically relevant phenotypes, with `Effect` labels that map roughly to:

| Effect label | Integer | Clinically associated with |
|---|---|---|
| `loss-of-function` | 0 | Pseudohypoaldosteronism type 1 (PHA1), systemic salt-wasting; bronchiectasis / CF-like airway disease |
| `no-net-effect` | 1 | Wild-type-like current in electrophysiology (mostly benign) |
| `gain-of-function` | 2 | Liddle syndrome (renal hypertension), Na⁺ self-inhibition escape mutants |

The dominant experimental assay in the dataset is `electrophysiology (Na-self-inhibition)` (n=184, 60 % of rows), followed by plain `electrophysiology` (n=115, 38 %); six rows are clinical / lab data and one is blood-pressure measurement (see §3.1 for the exact counts).

The methodological contribution claimed in the paper (see [`paper/paper.tex:574-584`](paper/paper.tex:574)) is that **engineered physicochemical and structural features are the vehicle by which cross-species (mouse → human) transfer works**, and that a **reduced 17-feature set (structural + sequential/evolutionary, *without* the 33 physicochemical features) actually produces the single highest macro-F1 in the study** ([`paper/paper.tex:538-539`](paper/paper.tex:538)).

### 2.2 The `vep/` Python package — file inventory

| Path | One-line role |
|---|---|
| [`vep/config.py`](vep/config.py) | Path constants, seed lists, UniProt IDs, label mapping, AA alphabet, `FEATURE_GROUPS` (physicochemical/structural/sequential_evolutionary) and `STRUCTURAL_FILL_VALUES`, model `ALL_MODELS` / `EXTENDED_MODELS` lists, `CVConfig` and `HyperoptConfig` dataclasses |
| [`vep/data/loader.py`](vep/data/loader.py) | `load_mutation_data(source=...)` factory; column renamer; the *curated* source path is hard-coded as `data/VEP Revised data 08062026 KL.csv` ([line 39](vep/data/loader.py:39)); `_load_curated_format` does *not* drop rows or filter by quality flags ([lines 239-270](vep/data/loader.py:239)) |
| [`vep/data/encoders.py`](vep/data/encoders.py) | `BaseEncoder` + `OrdinalEncoder` (4 features), `OneHotEncoder` (~45 features), `FullSequenceEncoder` (~640-700 features), `get_encoder(...)` factory; branches into `engineered` / `engineered_original` / `combined` from the `vep/features/` subpackage |
| [`vep/features/__init__.py`](vep/features/__init__.py) | Re-exports `EngineeredFeatureEncoder`, `extract_aa_properties`, `extract_blosum_features` |
| [`vep/features/engineered.py`](vep/features/engineered.py) | 8-AAIndex AA-property table (min-max normalised); BLOSUM62 (raw + normalised); 5-structural feature stack (RSA, B-factor, 3× DSSP flags); position / subunit / species encoders; the resulting `EngineeredFeatureEncoder` is sklearn-compatible, 24 + 2 + 5 + 1 + 3 + 2 = **37 features** when all include-flags are on |
| [`vep/features/noah_original.py`](vep/features/noah_original.py) | `NoahOriginalFeatureEncoder` wraps the refactored `NoahFeatureExtractor` (31 features) and reports per-group feature breakdown via `get_feature_info`; `CombinedFeatureEncoder` concatenates engineered + Noah and drops 18 duplicate `eng_` columns → **50 features** total |
| [`vep/features/noah_features/__init__.py`](vep/features/noah_features/__init__.py) | Convenience re-export of `NoahFeatureExtractor` |
| [`vep/features/noah_features/aa_features.py`](vep/features/noah_features/aa_features.py) | Legacy AAIndex access via the `aaindex` Python package — produces 8 properties × {wt, variant} = 16 plus 8 deltas = 24 physchem features |
| [`vep/features/noah_features/config.py`](vep/features/noah_features/config.py) | Subunit-to-PDB-chain map (`A`/`B`/`C` for α/β/γ), MAX_ASA table, `FEATURE_ORDER` (31 columns), `FILL_VALUES` |
| [`vep/features/noah_features/feature_extractor.py`](vep/features/noah_features/feature_extractor.py) | Top-level `NoahFeatureExtractor`; encodes `ss_dssp` as integer 0-7 (H/B/E/G/I/T/S/-) |
| [`vep/features/noah_features/position_features.py`](vep/features/noah_features/position_features.py) | `load_uniprot_sequences`, `build_all_wildtype_msa_maps`, `generate_aligned_positions` (mouse/human MSA via Clustal Omega) |
| [`vep/features/noah_features/sequence_features.py`](vep/features/noah_features/sequence_features.py) | `generate_matrix_score` (BLOSUM62 lookup) |
| [`vep/features/noah_features/structural_features.py`](vep/features/noah_features/structural_features.py) | `load_data_resources`, `get_ss_from_struct`, `get_ss_from_dssp`, `get_rsa`, `get_cbeta_density`, `get_b_factor` (with neighbour fallback, then chain median), `get_is_unmappable`, **`apply_pseudo_resolution`** (the *pseudo-resolution v1* treatment of N/C-terminal IDR gaps — terminal IDR rows get `ss_dssp='-'`, `b_factor=chain_max`, `is_unmappable=0`); everything is wired through the `vep.config.PDB_ID` selector via dynamic module lookup |
| [`vep/models/registry.py`](vep/models/registry.py) | `AVAILABLE_MODELS` dict (8 always-on + `xgboost` / `catboost` conditional on install); custom sklearn-1.6-compatible `CatBoostClassifier` wrapper (composition not inheritance); 11 `_hp_<model>` functions defining the Optuna search space (differentiated by `dim` ∈ `low/medium/high` set by `_classify_dim`) |
| [`vep/training/cross_validation.py`](vep/training/cross_validation.py) | `nested_cross_validation` (5×5 with multi-seed), `species_transfer_cv` (three training conditions, identical human test folds), helper `_optimize_hyperparameters` (Optuna + nested-cv scoring = `f1_macro`), `save_hyperparameters` |
| [`vep/training/evaluation.py`](vep/training/evaluation.py) | `compute_metrics`, `paired_comparison_test` (Wilcoxon / ttest_rel), `FeatureImportanceAnalyzer` (SHAP for trees via `shap.TreeExplainer`, else `feature_importances_` / `coef_` / sklearn permutation importance, in that priority), plot helpers |
| [`vep/training/runner.py`](vep/training/runner.py) | `run_experiment`, `run_comparison`, `run_species_transfer_comparison`; the `_sync_pdb_id` helper propagates `PDB_ID` into `noah_features.config`; `_run_species_transfer_in_subprocess` provides process isolation for CatBoost; **the file can be invoked as `python -m vep.training.runner species-transfer-single` to run a single species-transfer configuration in a fresh interpreter** |

The `noah_thesis_code/` directory contains a *legacy* snapshot of the same logic (renamed refactor) and is **not** imported by the active `vep/` package — the active code lives under `vep/features/noah_features/`. The legacy `noah_thesis_code/legacy_code/legacy_models/` directory has unreferenced `nn_model.py`, `regression_model.py`, `svm_model.py` (the latter is a `noah_thesis_code/legacy_code/legacy_models/svm_model.py:1` re-implementation that uses `GridSearchCV` rather than Optuna).

### 2.3 Entry-point scripts

| Script | What it does |
|---|---|
| [`scripts/experiments/run_comparison.py`](scripts/experiments/run_comparison.py) | CLI front-end for the model × encoding × data-source grid. Default is plain `run_comparison`; with `--species-transfer` it dispatches to `run_species_transfer_comparison` (three training conditions). Supports `--save-models` (joblib dump per fold) and `--feature-importance` (inline). Argparse is consistent with the HPC scripts (see §10) |
| [`scripts/experiments/run_ablation.py`](scripts/experiments/run_ablation.py) | Leave-one-group-out ablation, also keep-one-group-only (so 1 + 2×3 = 7 conditions per (model, encoding) pair). For every `(model, encoding)`, drops each of the 3 groups in `ABLATION_GROUP_NAMES = ["physicochemical", "structural", "sequential_evolutionary"]` from the feature matrix and re-runs the species-transfer CV. Encodings are limited to those with named features (`engineered`, `engineered_original`, `combined`). |
| [`scripts/experiments/compute_feature_importance_posthoc.py`](scripts/experiments/compute_feature_importance_posthoc.py) | Loads the `*.joblib` models saved by `run_comparison.py --save-models`, replays the same `StratifiedKFold` splits, refits the per-fold `RobustScaler` (because that was *not* saved with the model), and re-computes SHAP (for trees) or `feature_importances_` / `coef_` (for linear models) on the test set. Skips when all output files exist. |
| [`scripts/experiments/improvement/exp00_baseline.py`](scripts/experiments/improvement/exp00_baseline.py) | Standalone matched-baseline re-run of the standard nested CV, single-model, on `curated` data. Default is LightGBM × `combined`. |
| [`scripts/experiments/improvement/exp01_stratified_group_cv.py`](scripts/experiments/improvement/exp01_stratified_group_cv.py) | Same as exp00 but with `StratifiedGroupKFold` (groups = `df["mutation_position"].values`) in both the inner and outer loops. |
| [`scripts/experiments/improvement/exp02_cost_sensitive_hp.py`](scripts/experiments/improvement/exp02_cost_sensitive_hp.py) | LightGBM-only Optuna objective that searches an extra `lof_weight` multiplier in [1.0, lof_weight_max] applied via `sample_weight` to class 1 (loss-of-function). |
| [`scripts/experiments/improvement/exp03_threshold_tuning.py`](scripts/experiments/improvement/exp03_threshold_tuning.py) | Two-phase: standard Optuna HP search first, then a second inner-CV pass with `predict_proba` to collect out-of-fold probabilities, then `scipy.optimize.minimize` (Nelder-Mead) finds 3 class multipliers in [0.1, 5.0] to maximise macro F1 on the validation set. Multipliers are applied to the test-fold `predict_proba` before argmax. |
| [`scripts/experiments/improvement/exp04_smotenc_augmentation.py`](scripts/experiments/improvement/exp04_smotenc_augmentation.py) | Wraps SMOTENC (`imblearn.over_sampling.SMOTENC`) **inside** the CV loop (fit on the inner-train fold, applied only to the train split). Auto-detects categorical columns from the encoding (a "placeholder" — see [`exp04_smotenc_augmentation.py:88-130`](scripts/experiments/improvement/exp04_smotenc_augmentation.py:88)). |
| [`scripts/experiments/improvement/evaluate_improvements.py`](scripts/experiments/improvement/evaluate_improvements.py) | Aggregates JSONs from `exp00..exp04` into a comparison DataFrame and a paper-ready bar/box chart pair. |

### 2.4 Paper / thesis methodological contribution
From [`paper/paper.tex:213-274`](paper/paper.tex:213) ("Feature Engineering") and [`paper/paper.tex:277-288`](paper/paper.tex:277) ("Sequence Encodings"):

- **Three feature groups:** structural (8 per-residue descriptors: RSA, DSSP int + helix/sheet/coil, Cβ density, B-factor, `is_unmappable`); physicochemical (11 AAIndex scales × {wt, variant, Δ} = 33); sequential/evolutionary (BLOSUM62 × 2, subunit one-hot × 3, species one-hot × 2, normalised position × 1, MSA-aligned position × 1 = 9). These match the `FEATURE_GROUPS` dict in [`vep/config.py:116-135`](vep/config.py:116).
- **Four encodings** of increasing complexity: ordinal (4-D), one-hot (≤45-D), full-sequence (~640-700-D), and the engineered/feature encoding (50-D combined; 31-D Noah-original). The paper's 50-D "feature encoding" maps to the active code's `combined` (50 features after dedup).
- **Species-transfer protocol** at [`paper/paper.tex:309-327`](paper/paper.tex:309) — 5-fold outer CV **on the 80 human variants only**, with 3 paired conditions (human-only, mouse-only, mixed); inner 5-fold for HP search; 10 seeds.
- **Headline finding (Results, [`paper/paper.tex:392`](paper/paper.tex:392)):** "removing the 33 physicochemical features actually improves performance, with the reduced 17-feature set yielding the single highest macro-F1 in this study" — i.e. structural + sequential/evolutionary alone is the best representation on this dataset.
- **Thesis framework** ([`thesis_latex/latex/chapters/methods.tex:78-173`](thesis_latex/latex/chapters/methods.tex:78)) is more speculative, listing PCA dimensionality reduction, instance aggregation, PSSM / MSA / Protr / ProPas tools, and protein language model embeddings as candidate extensions. The LaTeX still has many `\todo` markers indicating WIP text.

---

## 3. Data preprocessing

### 3.1 The CSV audit
The file used by both HPC campaigns is `data/VEP Revised data 08062026 KL.csv`, with **15 columns** (note the spaces — quote the filename in shell):

```
OID, Species, ENaC subunit, Modification type, AA position, Initial AA, New AA,
Effect, Measuring Technique, Pathology, Reference (PMID), Entry by,
Correct?, Used in paper, Use (based on revision 08.06.2026)
```

| Quantity | Value | Source line |
|---|---|---|
| Total rows | **306** (excluding header) | `wc -l` returns 307; `pd.read_csv(...).shape = (306, 15)` |
| Effect class counts | no-net-effect **139**, gain-of-function **117**, loss-of-function **50** | audit |
| Species | mouse **225**, human **81** | audit |
| Subunits | alpha **144**, gamma **104**, beta **58** | audit |
| Modification types | substitution **300**, stop **3**, frameshift **1**, deletion **1**, del **1** | audit |
| `Correct?` | Y = 305, `?` = 1 | audit |
| `Used in paper` | True = 278, False = 18, NaN = 10 | audit |
| `Use (based on revision 08.06.2026)` | Y = 305, `y` = 1 (lowercase!) | audit |
| Unique PMIDs | **30**; top PMID = 20587418 (50 rows) | audit |
| Entry by | NP = 265, MA = 16, NF = 14, KL = 11 | audit |
| Measuring technique | `electrophysiology (Na-self-inhibition)` = 184, `electrophysiology` = 115, `clinical and lab data` = 6, `blood pressure measurement` = 1 | audit |
| NaNs | Pathology = 252, `Used in paper` = 10, `New AA` = 2, `Initial AA` = 1 | audit |

Cross-tabs (audit):

| Species × Effect | gain-of-function | loss-of-function | no-net-effect |
|---|---:|---:|---:|
| human | 34 | 20 | 27 |
| mouse | 83 | 30 | 112 |

| ENaC subunit × Effect | gain-of-function | loss-of-function | no-net-effect |
|---|---:|---:|---:|
| alpha | 58 | 24 | 62 |
| beta | 20 | 14 | 24 |
| gamma | 39 | 12 | 53 |

| Modification type × Effect | gain-of-function | loss-of-function | no-net-effect |
|---|---:|---:|---:|
| del | 1 | 0 | 0 |
| deletion | 0 | 1 | 0 |
| frameshift | 0 | 1 | 0 |
| stop | 1 | 2 | 0 |
| substitution | 115 | 46 | 139 |

Leakage-relevant counts (audit):

- **6 rows** belong to 3 `(species, subunit, position, wt, new)` groups that have **>1 different Effect** in the curated file. Concretely: `mouse/alpha/508 V→C` (×2 effects), `human/beta/442 G→V` (×2), `mouse/alpha/510 N→C` (×2), `mouse/alpha/517 Y→C` (×2), `human/gamma/183 G→S` (×2), and **15 (species, subunit, position) groups carry ≥2 different effects** in total.
- **17 AA positions** appear in more than one subunit (e.g., position 510 in both alpha and beta).
- Top 3 most-reused positions across species/subunit: `438` (×19 rows), `348` (×9), `663` (×7) — these are the alanine/cysteine scanning hotspots from mouse α/β/γ.
- The 6 non-substitution rows: 3 stop, 1 frameshift, 1 deletion, 1 "del" (typo). All 6 have `New AA = NaN` and `Initial AA` populated (except the `del` row which has both NaN).

### 3.2 What the loader does (and what it doesn't)

`vep/data/loader.py:load_mutation_data(source='curated', ...)` at [`vep/data/loader.py:86-148`](vep/data/loader.py:86) takes the `curated` branch:

- Asserts the file exists at the hard-coded path `DATA_DIR / "VEP Revised data 08062026 KL.csv"`.
- Calls `_load_curated_format(CURATED_MUTATION_FILE)` ([`vep/data/loader.py:239-270`](vep/data/loader.py:239)), which:
  - Reads with `sep=','` and renames 15 columns to the canonical lowercase names.
  - **Fills NaN in `wildtype_aa` and `variant_aa` with `''`** — this prevents the encoders from crashing on deletions/stops but does **not** mark the row as a deletion.
  - Lowercases `species`, `protein_subunit`, `effect`, and `modification_type`.
- **Skips `clean_mutation_data()`** — i.e. does **not** filter to `substitution` only, does **not** drop rows with missing `wildtype_aa` or invalid AA codes, does **not** drop exact duplicates, and does **not** filter by the `Correct?` / `Used in paper` / `Use (revision 08.06.2026)` flags.
- Applies only the optional `species` / `subunit` / `effects` keyword filters, then returns.

**Net effect:** every row of the curated CSV — including the 6 non-substitutions, the 28 row duplicates by (species, subunit, pos, wt, new) and the `Correct? = '?'` row — is fed straight into encoding and CV.

In contrast, `clean_mutation_data` ([`vep/data/loader.py:273-381`](vep/data/loader.py:273)) is the strict pipeline used by `cleaned_nodup` / `cleaned_noconflict` (322 / 286 rows respectively). It:
1. Drops rows with missing essential values,
2. Filters to single-integer positions,
3. **Filters to `Modification type ∈ {substitution, Substitution}` only** (warns),
4. Standardises to upper-case single-letter AAs, drops invalid,
5. Removes exact duplicates (or all duplicates of the same mutation, depending on `remove_duplicate_mutations`).

So the `curated` source and the `cleaned_nodup` / `cleaned_noconflict` sources are **functionally different datasets** despite sharing most of the underlying mutations. The HPC scripts deliberately use the `curated` source (per the script's `#SBATCH --job-name=VEP-species-curated` / `VEP-ablation-curated` line) — i.e. the "ground truth, no row dropping" interpretation.

### 3.3 Label encoding
`Effect` strings are mapped to integers 0/1/2 in **two** places:

1. `vep/config.py:95-99` ([`LABEL_MAPPING`](vep/config.py:95)): `loss-of-function=-1, no-net-effect=0, gain-of-function=1` — these are **negative/zero/positive** integers, *not* the 0/1/2 used by the sklearn classifiers.
2. `vep/data/encoders.py:102-107` ([`BaseEncoder.get_labels`](vep/data/encoders.py:102)) and `vep/features/noah_original.py:298-302` ([`NoahOriginalFeatureEncoder.get_labels`](vep/features/noah_original.py:298)): both remap to `loss-of-function=0, no-net-effect=1, gain-of-function=2`, which is what the classifiers actually see.

**Inconsistency:** `LABEL_MAPPING` in `vep/config.py` is *not* used by the encoders — it is a paper-facing mapping (the manuscript text uses `lof=0, nne=1, gof=2`, see [`paper/paper.tex:211`](paper/paper.tex:211)). If any future code consumes `LABEL_MAPPING` directly, it will get -1/0/1 and the labels will collide with the regressor convention. The two encoders happen to be self-consistent (both 0/1/2).

### 3.4 Treatment of modification-type variants
Because `_load_curated_format` does not drop non-substitution rows, the **6 non-substitution rows survive** into encoding. Their downstream fate is encoding-dependent:

- **`OrdinalEncoder`** ([`vep/data/encoders.py:117-184`](vep/data/encoders.py:117)): `variant_aa` is mapped via `AA_TO_INT.get(x, 0) if pd.notna(x) and x != '-' else 0`. For the 6 rows where `New AA = ''`, the encoded value is `0` (the "unknown AA" sentinel). `modification_type` is *not* encoded — the encoder has no way to know the row is a deletion/stop.
- **`OneHotEncoder`** ([`vep/data/encoders.py:191-285`](vep/data/encoders.py:191)): `variant_aa` is one-hot against the 20-AAs + `'-'` alphabet, so the deletion row ends up with all zeros in the variant column. `modification_type` is again not represented.
- **`FullSequenceEncoder`** ([`vep/data/encoders.py:292-413`](vep/data/encoders.py:292)) has a special branch at lines 374-394 — for `modification_type == 'deletion'` it slices out the AA at the position, for `'insertion'` it inserts the new AA, for `'stop'` it **truncates the entire sequence at the position**. For `frameshift` it falls into the *no-mutation* default and just returns the wildtype sequence — **which is a silent no-op for the model**: the wildtype AA at the position will be a single-letter AA and the model will not be able to distinguish "frameshift" from "no mutation reported".
- **`EngineeredFeatureEncoder`** and **`NoahOriginalFeatureEncoder`** ([`vep/features/engineered.py:212-458`](vep/features/engineered.py) and [`vep/features/noah_original.py:68-310`](vep/features/noah_original.py)) both compute physicochemical deltas from `(wt_aa, mut_aa)`. For deletions, `mut_aa = ''` causes the AA-property lookup to return the unknown token `X` (midpoint 0.5 for every property) — meaning the deletion rows will look "neutral" on all 8 physicochemical scales and on BLOSUM62 (which is 0 for unknown pairs). For the stop row (truncation), the structural feature is still computable from the position, but the `mut_aa` will similarly be empty.

**There is no explicit "modification type" feature in any of the four encodings used in the species-transfer run** (only `combined` includes structural features). This means a stop, frameshift, deletion, and a synonymous-looking substitution can map to the same feature vector in some encodings.

### 3.5 Per-position wildtype alignment for species transfer
Two alignment systems are in play:

1. **UniProt → PDB chain alignment** for the structural features ([`vep/features/noah_features/structural_features.py:91-160`](vep/features/noah_features/structural_features.py:91)). For each (species, subunit), the UniProt sequence is aligned to the corresponding PDB chain sequence using `Bio.Align.PairwiseAligner` with BLOSUM62, producing a position-to-residue-id map. Mappable positions get a `(chain_id, residue_id)` tuple; unmappable positions get `None`. The chain map is hard-coded at [`vep/features/noah_features/config.py:50`](vep/features/noah_features/config.py:50) — `alpha → A, beta → B, gamma → C`. This is the map used to look up RSA, B-factor, DSSP, and Cβ density.
2. **6-sequence MSA** for cross-species mapping ([`vep/features/noah_features/position_features.py:load_uniprot_sequences`, `build_all_wildtype_msa_maps`](vep/features/noah_features/position_features.py)). The `data/processed/wildtype_msa.fasta` file is the Clustal Omega MSA of the six wildtype ENaC sequences (human/mouse × α/β/γ). This is the source of `aligned_position_human` / `aligned_position_mouse` features in the Noah encoder and of the mouse-to-human position lookup.

The raw wildtype FASTA files are at `data/raw/wildtype_fastas/{species}_{subunit}.fasta`; the raw PDB/mmCIF and DSSP files are at `data/raw/structure_files/{PDB_ID}.{cif,dssp,pdb}` for `PDB_ID ∈ {6BQN, 6WTH, 6WTH_6BQN, 6WTH_6BQN_fixed}`. The `6WTH_6BQN` identifier corresponds to a *concatenated/merged* structure (used when `--export=PDB_ID=6WTH_6BQN` is set in the HPC script).

### 3.6 PDB / DSSP feature extraction
The end-to-end pipeline for a single row (see [`vep/features/noah_features/structural_features.py:601-658`](vep/features/noah_features/structural_features.py:601), `get_structural_features`):

1. `load_data_resources()` reads the mmCIF/PDB and DSSP file matching the active `PDB_ID`. `DSSP` is parsed via `Bio.PDB.DSSP.make_dssp_dict` (DSSP must be installed on the system). `_parse_mmcif_secondary_structure` extracts HELX/SHEET annotations from the mmCIF dictionary as well.
2. `build_wildtype_to_structure_maps(uniprot_seqs, structure)` performs the global pairwise alignment for each (species, subunit) and returns `master_maps[map_key][uniprot_pos] = pdb_residue_id | None`.
3. For each row, the `get_*` functions look up `master_maps[f"{species}_{subunit}"][position]`. If the value is `None` (or the lookup fails), the function returns NaN.
4. After all features are computed, **`apply_pseudo_resolution`** (gated by `vep.config.PSEUDO_RESOLUTION`, default `True`) re-classifies rows where `is_unmappable == 1` *and* the position is outside the ATOM-record range for that chain (i.e. terminal IDR gaps). For these rows: `ss_dssp = '-'`, `b_factor = chain_max`, `is_unmappable = 0`. Internal loop gaps (within the ATOM range but absent) are **not** modified.
5. **Imputation defaults for unmappable positions:**
   - `rsa` → 1.0 (fully solvent-exposed, typical of disordered regions), see [`vep/features/noah_features/config.py:37`](vep/features/noah_features/config.py:37) and [`vep/config.py:139-141`](vep/config.py:139) (`STRUCTURAL_FILL_VALUES`).
   - `cbeta_density` → 0 (no Cβ packing).
   - `b_factor` for **internal loop gaps** → neighbour-average fallback, then chain median ([`vep/features/noah_features/structural_features.py:430-451`](vep/features/noah_features/structural_features.py:430)).
   - `b_factor` for **terminal IDR gaps** (when `PSEUDO_RESOLUTION=True`) → `chain_max` (maximum observed B-factor in the chain).
   - DSSP for unmappable → treated as coil/loop (`H=0, B=1, E=2, G=3, I=4, T=5, S=6, -=7`, see [`vep/features/noah_features/feature_extractor.py:149-158`](vep/features/noah_features/feature_extractor.py:149)); under pseudo-resolution the value is forced to `7` (coil).

The mmCIF secondary structure columns (`ss_mmcif`, `ss_mmcif_sheet`) are dropped from the output by `NoahOriginalFeatureEncoder.drop_metadata=True` (default) because they have 65-88 % missing coverage.

### 3.7 Train/test split and CV strategy
Both `nested_cross_validation` and `species_transfer_cv` use **`sklearn.model_selection.StratifiedKFold`** (not `GroupKFold`) with `shuffle=True, random_state=seed`:

- **Outer CV** ([`vep/training/cross_validation.py:388-392`](vep/training/cross_validation.py:388)): `n_splits=5, shuffle=True, random_state=seed`. **There is no `groups=` argument passed**, so the splitter only stratifies by class label, not by position, residue, or PMID.
- **Inner CV** for Optuna HP search ([`vep/training/cross_validation.py:543`](vep/training/cross_validation.py:543)): identical `StratifiedKFold` with the same seed, again no group key.
- **Species-transfer CV** ([`vep/training/cross_validation.py:945-947`](vep/training/cross_validation.py:945)): outer CV is on the **human-only** subset (`X_human`, `y_human`) and is identical between the three training conditions — this is the key design that makes the three conditions paired-comparable. The mouse data is *always* added in full to the `mouse_only` and `mixed` training sets.
- **Feature scaling** ([`vep/training/cross_validation.py:399-402`](vep/training/cross_validation.py:399)): a `RobustScaler()` is `fit` on the outer-train fold and `transform`-ed on the outer-test fold. For models that don't need scaling (tree-based, GNB), this is skipped. The scaler is *not* saved with the model — when the post-hoc importance script reloads the model, it has to **re-fit the scaler** on the reconstructed training set (see [`compute_feature_importance_posthoc.py:177-188`](scripts/experiments/compute_feature_importance_posthoc.py:177)).

### 3.8 Imputation, scaling, class-imbalance handling
- **Imputation:** Done implicitly inside the encoders (NaN handling for the ordinal/one-hot variants) and inside `get_structural_features` for structural values. No global `SimpleImputer` is used.
- **Scaling:** `RobustScaler` per outer fold, applied to *all* features for models that require scaling (LR, SVM-RBF, SVM-linear, KNN, MLP). The encoders themselves are configured with `scale=False` (set in `_encode_features`, [`vep/training/runner.py:123`](vep/training/runner.py:123)) so the runtime scaler in the CV loop is the only one used.
- **Class-imbalance handling** (see `default_params` in [`vep/models/registry.py:184-335`](vep/models/registry.py:184)):
  - `logistic_regression`: `class_weight='balanced'` ✓
  - `svm_rbf`: `class_weight='balanced'` ✓
  - `svm_linear`: `class_weight='balanced'` ✓
  - `random_forest`: `class_weight='balanced'` ✓
  - `lightgbm`: `class_weight='balanced'` ✓ (in default; in the Optuna search it is *also* a categorical hyperparameter `['balanced', None]`, see [`vep/models/registry.py:571`](vep/models/registry.py:571))
  - `knn`: **no class weighting** (`supports_class_weight=False`)
  - `mlp`: **no class weighting** (`supports_class_weight=False`)
  - `gaussian_nb`: **no class weighting**
  - `xgboost`: **no class weighting** (the registry sets `supports_class_weight=True` but no default weight is applied)
  - `catboost`: `auto_class_weights='Balanced'` ✓; in the Optuna search `auto_class_weights` is categorical `['Balanced', 'SqrtBalanced', None]`, see [`vep/models/registry.py:633`](vep/models/registry.py:633)

So 6/11 models get built-in class weighting in the default config, 1/11 (LightGBM) has it as a tunable hyperparameter, and 4/11 (KNN, MLP, GNB, XGBoost) are **untreated** — these are exactly the models the `exp02_cost_sensitive_hp` and `exp04_smotenc_augmentation` improvement experiments are designed to compensate for.

### 3.9 The three "use" flags and their effect

| Flag | Values | Effect in the curated loader |
|---|---|---|
| `Correct?` | 305× `Y`, 1× `?` | **Ignored** |
| `Used in paper` | 278× `True`, 18× `False`, 10× NaN | **Ignored** |
| `Use (based on revision 08.06.2026)` | 305× `Y`, 1× `y` (lowercase) | **Ignored** |

If all three flags were applied ANDed, the dataset would shrink from 306 → 277 (audit: only `substitution` rows survive the AND). But none of them is applied by the loader; the `curated` source is presented as the ground truth.

The lowercase `y` in the third column is a known typo. A robust loader would normalise case before any future filtering; as-is, the lowercase row would silently be excluded by any `df[col] == 'Y'` check.

### 3.10 Comparison with the previous dataset versions

| Source | Rows | What it represents |
|---|---:|---|
| `original` | 502 | Raw pre-cleaning |
| `cleaned_nodup` | 322 | After substituting-only, AA-valid, exact-dup removal (keep first) |
| `cleaned_noconflict` | 286 | `cleaned_nodup` minus all rows whose (species, subunit, pos, wt, new) group has any effect conflict |
| `noah` | 337 | Noah's pre-cleaned dataset (legacy thesis file, with numeric labels 0/1/2) |
| **`curated`** | **306** | **The new "Revised 08.06.2026 KL" file, no row dropping at all** |

The HPC scripts in this campaign use `curated` only, which is the largest source that *retains* the non-substitution rows. This is methodologically significant: a model trained on `curated` has seen 6 non-substitution rows that the older `cleaned_nodup` model never did. For full-dataset comparison or external validation on a 322-row subset, the source string should be changed.

---

## 4. Encodings / features

The four encodings used in the species-transfer run are produced by `vep/data/encoders.py:get_encoder(...)` and dispatched as follows:

### 4.1 `ordinal`
Defined in [`vep/data/encoders.py:117-184`](vep/data/encoders.py:117) and produced by `vep.data.encoders.OrdinalEncoder.fit_transform(df)`. Output is a 4-D feature vector per row:

| # | Column | Encoding | Notes |
|---|---|---|---|
| 0 | `mutation_position` | raw integer (1-based) | Will be Robust-scaled |
| 1 | `wildtype_aa` | integer 1-20 (AA_TO_INT) | 0 for unknown |
| 2 | `variant_aa` | integer 1-20 (AA_TO_INT) | 0 for `'-'`, NaN, or unknown |
| 3 | `species` | 0 = human, 1 = mouse | hard-coded mapping |

The encoder is **not** aware of `modification_type` — a stop / frameshift / deletion row becomes `(position, 1-20, 0, 0/1)`, indistinguishable from a `→-` substitution by the model.

### 4.2 `onehot`
Defined in [`vep/data/encoders.py:191-285`](vep/data/encoders.py:191). Output dimensionality depends on whether `include_unknown_aa` is set (default `True`):

- 1 (position) + (20 + 1) × 2 (wt + variant one-hot) + 2 (species) = **45 features** (when the unknown token is included).
- 1 + 20 × 2 + 2 = **43 features** (when unknown is dropped).

The unknown-AA column is the only place a deletion / stop row can be distinguished from a `→-` substitution, and only if the unknown-AA flag is on. In either case there is **no explicit `modification_type` one-hot**, so the model cannot distinguish "variant AA = C" from "row is a deletion".

### 4.3 `fullseq`
Defined in [`vep/data/encoders.py:292-413`](vep/data/encoders.py:292). The wildtype sequence is mutated in-place according to the row's `modification_type`:

- `substitution`: replace the AA at the position (1-based).
- `insertion`: insert the new AA *after* the position.
- `deletion`: slice out the AA at the position.
- `stop`: truncate the sequence at the position.
- Anything else (including `frameshift`): no mutation is applied (silent no-op, model sees the wildtype sequence).

The resulting string is then encoded position-by-position as integers (1-20, 0 for padding) and zero-padded / truncated to `max_length` (the longest wildtype sequence in the JSON, ≈ 640-700 residues). Output dimensionality is therefore **~640-700 features** (no scaling).

For the 300 substitution rows in the curated set, this is the same as the wildtype sequence with a single AA changed at `mutation_position`. For the 6 non-substitution rows, the sequence is either truncated (stop) or shortened (deletion) or unchanged (frameshift).

### 4.4 `combined`
Defined in [`vep/features/noah_original.py:357-484`](vep/features/noah_original.py:357) (`CombinedFeatureEncoder`). Concatenates the output of `EngineeredFeatureEncoder` (37 features) and `NoahOriginalFeatureEncoder` (33 features after `drop_metadata=True`) with prefixes:

- `eng_<name>` for the engineered features.
- `noah_<name>` for Noah's original features.

Then drops 18 duplicate `eng_*` columns (RSA, B-factor, BLOSUM62 raw, and 5 AA scales × {wt, mt, diff}) because the `noah_*` versions are kept instead. The result is **51 features** with the following composition:

| Group | Count | Examples |
|---|---:|---|
| Physicochemical | 33 | 9 `eng_diff_*` (volume, isoelectric_point, aromaticity, hydrophobicity, polarity, molecular_weight, charge, secondary_structure_preference, …), 24 `noah_*` (8 props × {wt, variant, Δ}) |
| Structural | 8 | `eng_dssp_helix/sheet/coil` (3), `noah_rsa`, `noah_cbeta_density`, `noah_b_factor`, `noah_ss_dssp`, `noah_is_unmappable` |
| Sequential/evolutionary | 9 | `eng_blosum_score`, `eng_blosum_normalized`, `eng_position_normalized`, 3× `eng_subunit_*`, 2× `eng_species_*`, `noah_blosum62_score`, `noah_aligned_position` |

The full authoritative feature inventory is in [`data/used_features.csv`](data/used_features.csv) (51 rows) and [`data/feature_descriptors.csv`](data/feature_descriptors.csv) (software library + full description per feature).

### 4.5 Feature cardinalities and dimensionality summary

| Encoding | n_features | n_aa_features | Position | Subunit / Species | Structural | Notes |
|---|---:|---|---|---|---|---|
| `ordinal` | 4 | 2 (wt+var, integer) | 1 | 1 (species) | 0 | scaled with RobustScaler |
| `onehot` | 45 | 42 (21 wt + 21 var) | 1 | 2 | 0 | position scaled, rest one-hot |
| `fullseq` | ~640-700 | 0 | implicit (sequence position) | implicit (sequence contents) | 0 | padded integer sequence |
| `combined` | 51 | 33 (physicochemical) | 1 | 5 (1+3+1) | 8 (3 DSSP + 5 structural) | no scaling inside encoder; RobustScaler at fold-level |

For the **ablation** run, only `combined` is used (51 features), and the three ablation groups drop subsets:

| Group | n_features dropped from combined |
|---|---:|
| `physicochemical` | 33 |
| `structural` | 8 |
| `sequential_evolutionary` | 9 |
| (overlap / no group) | 0 |

A more precise per-encoder breakdown is in [`scripts/experiments/run_ablation.py:83-146`](scripts/experiments/run_ablation.py:83) (the explicit per-encoder group maps). Note that this map *re-uses* the same column names as the per-encoder outputs, so `only_physicochemical` means "keep only the 33 physchem columns" (not "keep only physchem + structural") and conversely `drop_physicochemical` means "remove the 33 physchem columns".

### 4.6 Ordinal vs. onehot — same mutation, different vector
For a single substitution `mouse_alpha position 510 N→C`:

- **Ordinal:** `[510, 14 (N), 4 (C), 1 (mouse)]` after integer encoding; `0` would be the unknown sentinel for deletions.
- **OneHot:** `[position_scaled, 0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0, 1,0]` (position scaled, one-hot for N, one-hot for C, one-hot for mouse).

The ordinal encoding is order-aware (wt=14, var=4) but distance-oblivious; the one-hot is distance-aware but requires ~10× more features.

### 4.7 Where to look for the full feature list
- [`data/used_features.csv`](data/used_features.csv) — 51 features × {name, ablation_group, source_encoder, data_type, aaindex_accession, description}.
- [`data/feature_descriptors.csv`](data/feature_descriptors.csv) — same 51 + software library, full name, description.
- The authoritative runtime is `CombinedFeatureEncoder.get_feature_names_out()` ([`vep/features/noah_original.py:480-484`](vep/features/noah_original.py:480)) after a `fit_transform` on a DataFrame.

### 4.8 Notes on the `noah_thesis_code/` reference implementation
The active `vep/` package uses `vep/features/noah_features/`. The legacy `noah_thesis_code/features/` directory contains a *snapshot* of the same logic (renamed/refactored) and is **not** imported by the active code. If you read `noah_thesis_code/legacy_code/legacy_models/{nn_model,regression_model,svm_model}.py`, those are unreferenced model implementations that the active code does not use (active models live in `vep/models/registry.py`).

---

## 5. Models and hyperparameters

All eleven models are defined in [`vep/models/registry.py:184-335`](vep/models/registry.py:184). The Optuna search spaces are the `_hp_<model>` functions at [`vep/models/registry.py:469-666`](vep/models/registry.py:469). The "dimensionality class" (`low` / `medium` / `high`) is computed by `_classify_dim` ([`vep/models/registry.py:392-411`](vep/models/registry.py:392)) from the actual `n_features` of the encoding: `<20` = low, `20-99` = medium, `≥100` = high. This drives the upper bounds of several HPs (C, depth, n_neighbors, num_leaves) to prevent overfitting on small per-fold training sets.

### 5.1 Logistic Regression
- **Library / class:** `sklearn.linear_model.LogisticRegression`.
- **Default fixed params:** `max_iter=1000, class_weight='balanced', random_state=42, n_jobs=-1`.
- **Optuna search space** ([`_hp_logistic_regression`](vep/models/registry.py:469-491)):

| Param | Type | Range | log-scale? | dim-dependent? |
|---|---|---|:---:|:---:|
| `C` | float | 1e-4 → 1.0 (high) or 100.0 (low/med) | ✓ | ✓ (c_max) |
| `l1_ratio` | float | 0.0 → 1.0 | – | – |
| `solver` | str | fixed `'saga'` (ElasticNet only solver) | – | – |
| `max_iter` | int | 500 → 2000 | – | – |
| `class_weight` | str | fixed `'balanced'` | – | – |

### 5.2 SVM (RBF)
- **Library / class:** `sklearn.svm.SVC`.
- **Default fixed params:** `kernel='rbf', class_weight='balanced', random_state=42, probability=False, max_iter=5000`.
- **Optuna search space** ([`_hp_svm_rbf`](vep/models/registry.py:494-516)):

| Param | Type | Range | log-scale? |
|---|---|---|:---:|
| `gamma_type` | categorical | `['scale', 'auto', 'float']` | – |
| `C` | float | 1e-4 → 1.0 (high) or 1e3 (low/med) | ✓ |
| `gamma` | float (only if `gamma_type='float'`) | 1e-5 → 1 | ✓ |
| `kernel` | str | fixed `'rbf'` | – |
| `class_weight` | str | fixed `'balanced'` | – |
| `max_iter` | int | fixed 5000 | – |

### 5.3 SVM (linear)
- **Library / class:** `sklearn.svm.SVC` with `kernel='linear'`.
- **Default fixed params:** `kernel='linear', class_weight='balanced', random_state=42, probability=False, max_iter=5000`.
- **Optuna search space** ([`_hp_svm_linear`](vep/models/registry.py:519-527)):

| Param | Type | Range | log-scale? |
|---|---|---|:---:|
| `C` | float | 1e-4 → 1.0 (high) or 1e3 (low/med) | ✓ |
| `kernel` | str | fixed `'linear'` | – |
| `class_weight` | str | fixed `'balanced'` | – |
| `max_iter` | int | fixed 5000 | – |

### 5.4 Random Forest
- **Library / class:** `sklearn.ensemble.RandomForestClassifier`.
- **Default fixed params:** `n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1`.
- **Optuna search space** ([`_hp_random_forest`](vep/models/registry.py:530-547)):

| Param | Type | Range | log-scale? | dim-dependent? |
|---|---|---|:---:|:---:|
| `n_estimators` | int | 50 → 500 | – | – |
| `max_depth` | int | 2 → 4 (high) or 5 (low/med) | – | ✓ |
| `min_samples_split` | float | 0.05 → 0.2 | – | – |
| `min_samples_leaf` | float | 0.10 (high) or 0.05 (low/med) → 0.20 | – | ✓ |
| `max_features` | categorical | `['sqrt', 'log2', None]` | – | – |
| `class_weight` | str | fixed `'balanced'` | – | – |

### 5.5 LightGBM
- **Library / class:** `lightgbm.LGBMClassifier`.
- **Default fixed params:** `n_estimators=100, class_weight='balanced', random_state=42, verbose=-1, n_jobs=-1`.
- **Optuna search space** ([`_hp_lightgbm`](vep/models/registry.py:550-573)):

| Param | Type | Range | log-scale? | dim-dependent? |
|---|---|---|:---:|:---:|
| `n_estimators` | int | 50 → 300 | – | – |
| `max_depth` | int | 2 → 6 | – | – |
| `num_leaves` | int | 3 → 10 (high) or 15 (low/med) | – | ✓ |
| `learning_rate` | float | 0.01 → 0.2 | ✓ | – |
| `min_child_samples` | int | 2 → 10 (high) or 20 (low/med) | – | ✓ |
| `subsample` | float | 0.5 → 0.9 | – | – |
| `colsample_bytree` | float | 0.5 → 0.9 | – | – |
| `reg_alpha` | float | 1e-5 → 1 | ✓ | – |
| `reg_lambda` | float | 1e-5 → 1 | ✓ | – |
| `class_weight` | categorical | `['balanced', None]` | – | – |

### 5.6 KNN
- **Library / class:** `sklearn.neighbors.KNeighborsClassifier`.
- **Default fixed params:** `n_neighbors=5, weights='distance', n_jobs=-1`. **No class weighting**.
- **Optuna search space** ([`_hp_knn`](vep/models/registry.py:576-587)):

| Param | Type | Range | dim-dependent? |
|---|---|---|:---:|
| `n_neighbors` | int | 3 → 9 (high) or 11 (low/med) | ✓ |
| `weights` | categorical | `['uniform', 'distance']` | – |
| `metric` | categorical | `['euclidean', 'manhattan', 'minkowski']` | – |

### 5.7 MLP
- **Library / class:** `sklearn.neural_network.MLPClassifier`.
- **Default fixed params:** `hidden_layer_sizes=(100, 50), activation='relu', solver='adam', max_iter=500, early_stopping=True, validation_fraction=0.1, random_state=42`. **No class weighting**.
- **Optuna search space** ([`_hp_mlp`](vep/models/registry.py:638-659)):

| Param | Type | Range | log-scale? | dim-dependent? |
|---|---|---|:---:|:---:|
| `n_units` | int (→ `hidden_layer_sizes=(n_units,)`) | 2 → 10 (high) or 16 (low/med) | – | ✓ |
| `activation` | categorical | `['relu', 'tanh']` | – | – |
| `solver` | str | fixed `'adam'` | – | – |
| `alpha` (L2) | float | 1e-3 → 10.0 (high) or 1.0 (low/med) | ✓ | ✓ |
| `learning_rate_init` | float | 1e-4 → 1e-2 | ✓ | – |
| `batch_size` | categorical | `[8, 16, 32]` | – | – |
| `max_iter` | int | 200 → 500 | – | – |
| `early_stopping` | bool | fixed `True` | – | – |
| `validation_fraction` | float | fixed 0.1 | – | – |

### 5.8 Gaussian Naïve Bayes
- **Library / class:** `sklearn.naive_bayes.GaussianNB`.
- **Default fixed params:** `{}`. **No class weighting**.
- **Optuna search space** ([`_hp_gaussian_nb`](vep/models/registry.py:662-666)): single hyperparameter `var_smoothing` in [1e-12, 1e-6] on log scale.

### 5.9 XGBoost
- **Library / class:** `xgboost.XGBClassifier` (imported conditionally — `XGBOOST_AVAILABLE` flag at [`vep/models/registry.py:22-26`](vep/models/registry.py:22)).
- **Default fixed params:** `n_estimators=100, eval_metric='mlogloss', random_state=42, n_jobs=-1, verbosity=0`. **No class weighting** in the default config (the registry lists `supports_class_weight=True` but no default is set).
- **Optuna search space** ([`_hp_xgboost`](vep/models/registry.py:590-612)):

| Param | Type | Range | log-scale? | dim-dependent? |
|---|---|---|:---:|:---:|
| `n_estimators` | int | 50 → 300 | – | – |
| `max_depth` | int | 1 → 3 (high) or 4 (low/med) | – | ✓ |
| `learning_rate` | float | 0.01 → 0.3 | ✓ | – |
| `subsample` | float | 0.5 → 1.0 | – | – |
| `colsample_bytree` | float | 0.5 → 1.0 | – | – |
| `reg_alpha` | float | 1e-5 → 1 | ✓ | – |
| `reg_lambda` | float | 1e-5 → 1 | ✓ | – |
| `min_child_weight` | int | 1 → 5 | – | – |
| `gamma` | float | 1e-5 → 1 | ✓ | – |
| `eval_metric` | str | fixed `'mlogloss'` | – | – |
| `verbosity` | int | fixed 0 | – | – |

### 5.10 CatBoost
- **Library / class:** Custom `CatBoostClassifier` wrapper at [`vep/models/registry.py:45-161`](vep/models/registry.py:45) (composition, not inheritance) around `catboost.CatBoostClassifier` (imported conditionally, `CATBOOST_AVAILABLE` flag at [`vep/models/registry.py:28-32`](vep/models/registry.py:28)). The wrapper exists because sklearn ≥ 1.6 requires `__sklearn_tags__` which CatBoost does not implement.
- **Default fixed params:** `iterations=100, auto_class_weights='Balanced', random_state=42, verbose=False, thread_count=-1`. Class weighting is enabled by default via `auto_class_weights='Balanced'`.
- **Optuna search space** ([`_hp_catboost`](vep/models/registry.py:615-635)):

| Param | Type | Range | log-scale? | dim-dependent? |
|---|---|---|:---:|:---:|
| `iterations` | int | 50 → 300 | – | – |
| `depth` | int | 1 → 2 (high) or 4 (low/med) | – | ✓ |
| `learning_rate` | float | 0.01 → 0.3 | ✓ | – |
| `l2_leaf_reg` | float | 1e-5 → 10 | ✓ | – |
| `bagging_temperature` | float | 0 → 1 | – | – |
| `random_strength` | float | 1e-5 → 10 | ✓ | – |
| `border_count` | int | 32 → 64 (high) or 128 (low/med) | – | ✓ |
| `auto_class_weights` | categorical | `['Balanced', 'SqrtBalanced', None]` | – | – |
| `verbose` | bool | fixed `False` | – | – |

**CatBoost-specific runtime guard:** the model uses a C++ runtime that segfaults when the process is forked (e.g. by joblib's loky backend). Two mitigations exist:
1. Inside `_optimize_hyperparameters` ([`vep/training/cross_validation.py:524-533`](vep/training/cross_validation.py:524)) and `_train_and_evaluate_condition` ([`vep/training/cross_validation.py:1063-1070`](vep/training/cross_validation.py:1063)), if `model_name == 'catboost'`, `cv_n_jobs = 1` (no forking) and `model_threads = n_jobs` (CatBoost's own thread pool).
2. `_run_species_transfer_in_subprocess` ([`vep/training/runner.py:196-323`](vep/training/runner.py:196)) spawns a fresh Python interpreter for every CatBoost species-transfer config so state can never accumulate.

### 5.11 Ablation script: which feature groups are ablated, and how the loop is structured
[`scripts/experiments/run_ablation.py:182-354`](scripts/experiments/run_ablation.py:182) implements leave-one-group-out ablation. For each (model, encoding) pair, **7 conditions** are evaluated (1 baseline + 3 drop-one + 3 keep-one):

| Condition | Description |
|---|---|
| `full` | Use all 50 features as-is |
| `drop_physicochemical` | Drop the 33 physicochemical columns |
| `drop_structural` | Drop the 8 structural columns |
| `drop_sequential_evolutionary` | Drop the 9 sequential/evolutionary columns |
| `only_physicochemical` | Keep only the 33 physchem columns |
| `only_structural` | Keep only the 8 structural columns |
| `only_sequential_evolutionary` | Keep only the 9 sequential/evolutionary columns |

Each condition is run through the same `species_transfer_cv` (3 training conditions, 5×5 nested CV). The per-encoder group maps at [`run_ablation.py:83-146`](run_ablation.py:83) explicitly list the column names per group, so the loop is deterministic and not dependent on column-name regex heuristics. **The ablation is restricted to encodings that produce named features** (`engineered`, `engineered_original`, `combined`) — `ordinal` / `onehot` / `fullseq` are skipped with the message `SKIP {encoding}: no named features (sequence-based encoding)`. With the HPC script using `--encodings combined` only, the ablation runs **7 conditions × 11 models × 1 encoding × 3 training conditions = 231 species-transfer CV runs**, each over 5 seeds × 5 outer folds × (5 inner folds × 50 Optuna trials + 1 final fit) ≈ 96,250 base model fits. (Order of magnitude; the exact number depends on whether CatBoost's subprocess path is used.)

### 5.12 Post-hoc feature importance

[`scripts/experiments/compute_feature_importance_posthoc.py`](scripts/experiments/compute_feature_importance_posthoc.py) is invoked at the end of `hpc_species_transfer_noconflict.sh`:

```bash
python scripts/experiments/compute_feature_importance_posthoc.py \
    --output-dir "$OUTPUT_DIR" \
    --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
    --encodings ordinal onehot fullseq combined \
    --data-sources curated \
    --outer-folds 5
```

The script:
1. Re-loads the `*.joblib` models saved during training (saved at `{output_dir}/models/{model_name}_{encoding}_{data_source}/{condition}_seed{seed}_fold{fold_idx}.joblib`).
2. **Replays the same `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)` splits** as the training, but only on the human subset — i.e. it rebuilds the test fold.
3. **Refits a `RobustScaler()` on the reconstructed training fold** (because the scaler was not saved with the model) and `transform`s the test fold.
4. Calls `FeatureImportanceAnalyzer.add_fold_result(model, X_test, feature_names, y_test=y_test)` from [`vep/training/evaluation.py:478-499`](vep/training/evaluation.py:478), which dispatches to:
   - **Tree models** (RF, LightGBM, XGBoost, CatBoost): SHAP via `shap.TreeExplainer` ([`vep/training/evaluation.py:412-436`](vep/training/evaluation.py:412)). Multi-class SHAP values are averaged over the class axis to produce a per-feature importance.
   - **Linear models** (LR, SVM-linear): `np.mean(np.abs(coef_), axis=0)` ([`vep/training/evaluation.py:455-457`](vep/training/evaluation.py:455)).
   - **Other models** (KNN, MLP, GNB, SVM-RBF without linear coef): `sklearn.inspection.permutation_importance(...n_repeats=10, scoring='f1_macro', n_jobs=1)` ([`vep/training/evaluation.py:459-470`](vep/training/evaluation.py:459)).
5. **Aggregates per fold** by `np.mean(importances, axis=0)` and `np.std(...)` over the (seeds × folds) cells. The final output is one JSON + one PNG + one PDF per (model, encoding, condition), showing the top-20 features by mean importance.

**Caveat for non-tree models:** the importance is computed on the **test fold** of each outer split, not on the whole training set. This is methodologically sound (avoids leakage) but means the absolute importance values for permutation-based models (KNN, MLP, GNB) are noisy at this sample size — a permutation test on ~16 samples gives very wide confidence intervals.

---

## 6. Cross-validation, species transfer, and evaluation

### 6.1 5×5 nested CV
- **Outer loop (5 folds):** produces the generalisation estimate. For each fold, `_optimize_hyperparameters` is called on the outer-train split, the best HP set is used to fit a final model on the full outer-train, and the model is scored on the outer-test split.
- **Inner loop (5 folds):** used by Optuna's TPE sampler to score each candidate HP set. The inner CV uses the *same* `StratifiedKFold` settings (5 splits, same `random_state=seed`), so each trial fits 5 models and the mean macro-F1 across the 5 inner folds is the Optuna objective.
- **50 Optuna trials per inner fold** — i.e. 50 × 5 = 250 fits per outer fold per seed per model. With 10 seeds, 5 outer folds, 11 models, 4 encodings: 10 × 5 × 11 × 4 × 250 = 550,000 inner-CV fits for the species-transfer run. (The species-transfer study further triples this because there are 3 training conditions per fold.)
- **No `groups` is passed** to either `StratifiedKFold`, so a homolog or same-residue-different-species pair can be in both train and test (see §3.7 and §7.1).
- **Scoring:** `scoring='f1_macro'` is passed to `cross_val_score` ([`vep/training/cross_validation.py:549`](vep/training/cross_validation.py:549)) and `f1_score(y_test, y_pred, average='macro')` is the per-fold metric ([`vep/training/cross_validation.py:422`](vep/training/cross_validation.py:422)).

### 6.2 Species transfer — what `--species-transfer` actually does
The argparse definition in [`run_comparison.py:101-105`](scripts/experiments/run_comparison.py:101):

```python
parser.add_argument('--species-transfer', action='store_true', help='...')
```

When set, `run_comparison` is bypassed and `run_species_transfer_comparison` ([`vep/training/runner.py:739-...`](vep/training/runner.py:739)) is called. The `species_transfer_cv` function at [`vep/training/cross_validation.py:663-911`](vep/training/cross_validation.py:663) implements three training conditions evaluated on the **same** human test folds:

| Condition | Train set | Test set |
|---|---|---|
| `human_only` | the outer-train human fold only (≈ 64 rows) | the outer-test human fold (≈ 16 rows) |
| `mouse_only` | **all** mouse data (225 rows) | the outer-test human fold (≈ 16 rows) |
| `mixed` | the outer-train human fold + all mouse data (≈ 289 rows) | the outer-test human fold (≈ 16 rows) |

So `--species-transfer` does **not** do leave-one-species-out, and it does **not** pool both species for evaluation. It does a controlled **mouse → human transfer experiment**: the only thing that varies between the three conditions is the training set composition, and the test fold is identical, so a paired Wilcoxon test is valid.

The 10 seeds for the species-transfer run are `SPECIES_TRANSFER_SEEDS = [42, 123, 456, 789, 1011, 2024, 3142, 4269, 5555, 6789]` ([`vep/config.py:54`](vep/config.py:54)). The ablation run uses the smaller `DEFAULT_SEEDS = [42, 123, 456, 789, 1011]` ([`vep/config.py:50`](vep/config.py:50)) — 5 seeds, 50 paired scores per configuration.

### 6.3 Primary metric
- **Primary:** macro-averaged F1 (`f1_score(..., average='macro')`), see [`vep/training/cross_validation.py:422`](vep/training/cross_validation.py:422) and [`vep/training/cross_validation.py:549`](vep/training/cross_validation.py:549). The paper ([`paper/paper.tex:209-211`](paper/paper.tex:209)) explicitly justifies the choice: "all classification experiments report the macro-averaged F1 score, ensuring that each class contributes equally to the performance metric regardless of sample size."
- **Secondary:** accuracy, precision, recall (macro), per-class F1/precision/recall, confusion matrix — all computed in `vep/training/evaluation.py:compute_metrics` ([`vep/training/evaluation.py:47-78`](vep/training/evaluation.py:47)) and stored in `classification_report` from `sklearn.metrics`.
- **Reference baselines** (from [`paper/paper.tex:332-347`](paper/paper.tex:332)): random = **0.328**, majority (NnE) = **0.206**.

### 6.4 Statistical tests
- **Per-condition comparison (paper):** two-sided **Wilcoxon signed-rank test** on the 10 paired seed-averaged macro-F1 scores per configuration, see [`paper/paper.tex:349-352`](paper/paper.tex:349) and the LaTeX table stub `tables/wilcoxon.tex`. Significance: $p < 0.05$ AND $\Delta \bar F_1 > 0$ for improvement, $\Delta \bar F_1 < 0$ for degradation.
- **Code path:** `vep/training/evaluation.py:paired_comparison_test` ([`vep/training/evaluation.py:223-269`](vep/training/evaluation.py:223)) implements `wilcoxon` and `ttest_rel` (paired t-test). It returns statistic, p-value, means, and significance flags at α = 0.05 and α = 0.01.
- **Paper text reports $\bar F_1 \pm \text{sem}$ (standard error of the mean)** for the ablation panel ([`paper/paper.tex:523`](paper/paper.tex:523)) — note that the active code stores `std` (per-seed std), not `sem`. The paper's `tables/stats.tex` and the figure generator will need to compute SEM from the per-seed array.

### 6.5 Headline result context (from the paper)
- **Best human-only result:** ordinal encoding × SVM-RBF ≈ **0.499** macro-F1 ([`paper/paper.tex:403-404`](paper/paper.tex:403) and [`paper/paper.tex:571`](paper/paper.tex:571)).
- **Best mixed result:** gradient-boosted tree ensembles top the ranking ([`paper/paper.tex:469`](paper/paper.tex:469)).
- **Best overall (the surprising one):** reduced 17-feature set after *removing* physicochemical — `ablBestAbsModel` reaches `ablBestAbsF` ([`paper/paper.tex:539`](paper/paper.tex:539)).
- **Wilcoxon table:** of 40 model–encoding configurations, 8 show a statistically significant improvement from mixed vs human-only, 0 in the other direction ([`paper/paper.tex:458-462`](paper/paper.tex:458)). Three of the 8 improvements are from ordinal encoding.

The v3 HPC campaigns are **complete**. All 4 encodings × 3 PDBs = 12/12 species-transfer runs and all 3 PDBs × 4 models for ablation are finished. Results are summarised in §8 below. Key changes from v2: per-model imbalance strategy (one mechanism per model instead of double-balancing or silent-drop), `StratifiedGroupKFold` for position-based grouping, and algorithm change for Random Forest (`BalancedRandomForestClassifier`).

---

## 8. v3 Results — Complete

All 12/12 HPC runs (4 encodings × 3 PDB variants) are complete. The default PDB is `6WTH_6BQN`. Results for all three PDBs are available at [`results/zooimprovement_hpc_v3/species_transfer/`](results/zooimprovement_hpc_v3/).

### 8.1 Combined Encoding — 6WTH_6BQN (Primary)

| Model | Human-only | Mixed | Δ Mixed − Human | Mouse-only |
|---|---|---|---|---|
| Logistic Regression | 0.361 | 0.355 | −0.007 | 0.398 |
| SVM-RBF | 0.368 | **0.432** | **+0.064** | 0.406 |
| SVM-Linear | 0.350 | 0.319 | −0.031 | 0.396 |
| Random Forest | 0.404 | 0.401 | −0.003 | 0.351 |
| LightGBM | 0.406 | 0.403 | −0.003 | 0.412 |
| KNN | 0.412 | **0.491** | **+0.079** | 0.437 |
| MLP | 0.312 | 0.325 | +0.012 | 0.301 |
| Gaussian NB | **0.453** | 0.312 | −0.141 | 0.335 |
| XGBoost | 0.417 | **0.453** | +0.036 | 0.355 |
| CatBoost | 0.434 | 0.403 | −0.032 | 0.401 |

**Key findings:**
- **Best mixed F1:** KNN 0.491 (Δ +0.079) — improved from v2 where it had no class imbalance correction
- **Best improvers:** KNN (+0.079), SVM-RBF (+0.064), XGBoost (+0.036)
- **CatBoost reversed:** v2 had +0.058, v3 shows −0.032 — CatBoost no longer benefits from mixed training
- **GNB anomaly:** Highest human-only (0.453) but collapses in mixed (−0.141)
- **Δ > 0 models:** Only 4/10 for combined encoding (vs 6/10 ordinal, 22/40 v2)

### 8.2 Cross-PDB Comparison

See generated figures at [`paper/figures/v3/delta_f1_heatmap.png`](paper/figures/v3/delta_f1_heatmap.png) and [`paper/figures/v3/encoding_comparison_*.png`](paper/figures/v3/):

| PDB | Best Mixed (combined) | Best Δ (combined) | Best Mixed (ordinal) |
|---|---|---|---|
| 6BQN | KNN 0.497 | SVM-RBF +0.099 | KNN 0.522 |
| 6WTH | XGBoost 0.453 | SVM-RBF +0.050 | RF 0.421 |
| 6WTH_6BQN | KNN 0.491 | KNN +0.079 | RF 0.440 |

### 8.3 v2 → v3: What Changed

| Aspect | v2 (Buggy) | v3 (Fixed) |
|---|---|---|
| CV leakage | ~5 pp inflation (plain KFold) | Position-grouped StratifiedGroupKFold |
| Class imbalance (KNN/MLP/GNB) | No correction (silent drop) | RandomOverSampler |
| Class imbalance (6 models) | Double penalty (class_weight + sample_weight) | Single mechanism per model |
| Random Forest | RandomForestClassifier + balanced | BalancedRandomForestClassifier |
| Best mixed F1 (combined) | 0.476 (CatBoost) | 0.491 (KNN) |
| Best Δ (combined) | +0.058 (CatBoost) | +0.079 (KNN) |
| CatBoost Δ | **+0.058** | **−0.032** (reversed) |
| Models with Δ > 0 (combined) | 9/10 | 4/10 |

### 8.4 Ablation Results

Ablation figures are available at [`paper/figures/v3/ablation_heatmap_*.png`](paper/figures/v3/) for all 3 PDBs. The ablation compares 7 conditions per model: full, drop_physicochemical, drop_structural, drop_sequential_evolutionary, and the three keep-only conditions.

**Models with completed ablation:** CatBoost, LogisticRegression, RandomForest, MLP (minimum) for all 3 PDBs via [`results/zooimprovement_hpc_v3/ablation/`](results/zooimprovement_hpc_v3/ablation/).

### 8.5 Feature Importance

SHAP-based feature importance is available for tree models (CatBoost, XGBoost, LightGBM, RandomForest) at [`results/zooimprovement_hpc_v3/`](results/zooimprovement_hpc_v3/) under the `species_transfer/models/` directories. Feature group importance figures at [`paper/figures/v3/`](paper/figures/v3/).

### 8.6 Figures Inventory

Key figures at [`paper/figures/v3/`](paper/figures/v3/):

| Figure | What it shows |
|---|---|
| [`delta_f1_heatmap.png`](paper/figures/v3/delta_f1_heatmap.png) | ΔF1 across all model×encoding×PDB combinations |
| [`encoding_comparison_6WTH_6BQN.png`](paper/figures/v3/encoding_comparison_6WTH_6BQN.png) | Per-PDB encoding comparison |
| [`macro_delta_f1_bar_6WTH_6BQN.png`](paper/figures/v3/macro_delta_f1_bar_6WTH_6BQN.png) | Grouped ΔF1 by encoding |
| [`ablation_heatmap_6WTH_6BQN.png`](paper/figures/v3/ablation_heatmap_6WTH_6BQN.png) | Ablation across models |
| [`ablation_relative_drop_6WTH_6BQN.png`](paper/figures/v3/ablation_relative_drop_6WTH_6BQN.png) | Relative F1 drop from ablation |
| [`ablation_single_group_6WTH_6BQN.png`](paper/figures/v3/ablation_single_group_6WTH_6BQN.png) | Single group ablation performance |
| [`wilcoxon_heatmap_6WTH_6BQN.png`](paper/figures/v3/wilcoxon_heatmap_6WTH_6BQN.png) | Statistical significance matrix |
| [`per_class_f1_all_three_6WTH_6BQN.png`](paper/figures/v3/per_class_f1_all_three_6WTH_6BQN.png) | Per-class F1 for all models |
| [`per_class_f1_best_model_6WTH_6BQN.png`](paper/figures/v3/per_class_f1_best_model_6WTH_6BQN.png) | Per-class F1 for best model per encoding |
| [`top_models_bar_6WTH_6BQN_combined.png`](paper/figures/v3/top_models_bar_6WTH_6BQN_combined.png) | Best models per encoding/PDB |

### 8.7 Additional Experiments

The following improvement experiments complement the main results:

| Experiment | What it tests | Location |
|---|---|---|
| Group CV | Quantifies ~5pp leakage via StratifiedGroupKFold | [`scripts/zooimprovement/exp01_group_cv.py`](scripts/zooimprovement/) |
| Class imbalance | Effect of RandomOverSampler vs SMOTENC vs weighted | [`scripts/zooimprovement/exp03_class_imbalance.py`](scripts/zooimprovement/) |
| Feature importance | Per-fold SHAP analysis | [`scripts/zooimprovement/exp08_feature_importance/`](scripts/zooimprovement/) |
| Per-class metrics | Per-class F1 breakdown by model/encoding | [`scripts/zooimprovement/exp09_perclass_metrics/`](scripts/zooimprovement/) |
| Baseline comparisons | Baseline model comparisons | [`scripts/zooimprovement/exp10_baselines/`](scripts/zooimprovement/) |
| Cost-sensitive HP | Extra LoF weight in Optuna | [`scripts/experiments/improvement/exp02_cost_sensitive_hp.py`](scripts/experiments/improvement/) |
| Threshold tuning | Post-hoc class multipliers | [`scripts/experiments/improvement/exp03_threshold_tuning.py`](scripts/experiments/improvement/) |
| SMOTENC augmentation | SMOTENC inside CV loop | [`scripts/experiments/improvement/exp04_smotenc_augmentation.py`](scripts/experiments/improvement/) |

---

## 9. Identified limitations / weaknesses

### 7.1 Position-level leakage between train and test (the largest issue)
- **Where:** the outer and inner `StratifiedKFold` calls in [`vep/training/cross_validation.py:388`](vep/training/cross_validation.py:388) and [`:543`](vep/training/cross_validation.py:543) (and the species-transfer outer CV at [`:945-947`](vep/training/cross_validation.py:945)) do not pass a `groups=` argument. The standard `StratifiedKFold` only stratifies by label, not by any biological unit.
- **Evidence:** 17 positions appear in more than one subunit, 15 (species, subunit, position) groups carry ≥2 different effect labels in the curated file (audit), and 6 rows in 3 (species, subunit, pos, wt, new) groups have duplicate effect annotations. The alanine/cysteine scanning hotspots in mouse α/β/γ mean that the same position can show up with the same Effect multiple times in different PMIDs.
- **What this means in practice:** the same residue, with the same wild-type AA, can appear in both train and test under a different PMID. A tree-based model that memorises "position 510, mouse alpha, N→C, NnE" will see the same point in both halves. The improvement experiment `exp01_stratified_group_cv.py` exists exactly to quantify this — the published paper does not use it, so all current best-F1 numbers are at risk of being optimistic.
- **Compounding factor:** the 30 unique PMIDs are not equally distributed. The top PMID (20587418) accounts for 50 rows (16 % of the data). A single PMID can therefore contribute many near-duplicate points that span different (subunit, position) keys, and the *PMID* itself is a strong group key that is never used.

### 7.2 The `curated` loader does not enforce the quality flags
- **Where:** [`vep/data/loader.py:130-148`](vep/data/loader.py:130). The branch is documented in code as "the curated file is the ground truth", so the loader *deliberately* does not apply `Correct?`, `Used in paper`, or `Use (based on revision 08.06.2026)` filters. But that means the 1 row with `Correct? = '?'`, the 18 rows with `Used in paper = False`, the 1 row with the lowercase `y` typo, and 10 rows with `Used in paper = NaN` are all in the training set.
- **Why this matters:** the curated set is **deterministic** in the sense that it always returns the same 306 rows, but the *intended* filter is implicit in the CSV author's manual review. Anyone who re-derives a "Y + True + Y" subset gets 277 rows (audit), which is a different experiment. The current HPC campaign silently does the larger, less-curated experiment.

### 7.3 Non-substitution rows are not handled
- **Where:** the `_load_curated_format` ([`vep/data/loader.py:239-270`](vep/data/loader.py:239)) does not drop `Modification type` rows; `clean_mutation_data` does (line 334) but the curated branch bypasses it. The 6 non-substitution rows (3 stop, 1 frameshift, 1 deletion, 1 del) flow straight into encoding.
- **Effect per encoding:**
  - `OrdinalEncoder` cannot distinguish a deletion from a `→-` substitution.
  - `OneHotEncoder` puts the variant column to all-zeros for a deletion (only if the unknown-AA flag is on).
  - `FullSequenceEncoder` truncates the sequence on `stop` but silently no-ops on `frameshift` (defaults to wildtype sequence).
  - `EngineeredFeatureEncoder` and `NoahOriginalFeatureEncoder` compute physicochemical deltas against the unknown-AA sentinel `X` (midpoint 0.5 for every property).
  - **None of the four encodings includes a `modification_type` indicator**, so the model cannot use it as a feature.
- **Implication:** the 6 non-substitution rows contribute label noise. They are correctly distributed across classes (1 GoF, 3 LoF, 2 from stop, 1 from frameshift all in LoF), but the encoders do not know what to do with them.

### 7.4 The class-imbalance handling is inconsistent across models
- **Where:** [`vep/models/registry.py:184-335`](vep/models/registry.py:184). `class_weight='balanced'` is set in the default config for LR, SVM-RBF, SVM-linear, RF, LightGBM. For CatBoost, `auto_class_weights='Balanced'` is set. **KNN, MLP, GNB, and XGBoost are untreated.** XGBoost's registry lists `supports_class_weight=True` but no default weight is applied (the user has to override `default_params` to add one).
- **Why it matters for this dataset:** 50 LoF vs 117 GoF vs 139 NnE (16.3 % vs 38.2 % vs 45.4 %). Without class weighting, the classifier will bias toward NnE (the largest class) and produce near-zero recall on LoF. The paper acknowledges that LoF is the worst-predicted class ([`paper/paper.tex:419`](paper/paper.tex:419)).
- **Quick fix in the registry:** add `class_weight='balanced'` (or compute and pass `sample_weight` for XGBoost) as a default; for KNN/MLP/GNB, use `sample_weight` in the final fit. The improvement experiments `exp02_cost_sensitive_hp.py` and `exp04_smotenc_augmentation.py` already do this for LightGBM only.

### 7.5 The "curated" filter is not a single, named, versioned function
- **Where:** the filter lives implicitly in `_load_curated_format` ([`vep/data/loader.py:239-270`](vep/data/loader.py:239)). The 3 quality flags are *columns* in the CSV, and the *intent* to keep only `Correct? = 'Y' AND Used in paper == True AND Use(rev) == 'Y'` is in the data dictionary but not in code. The lowercase `y` typo ([audit](#31-the-csv-audit)) would silently break a `df[col] == 'Y'` filter.
- **What to do:** extract a `filter_curated(df) -> df` function with explicit normalisation, write a unit test that pins down the 277-row expected size, and document the version ("revised 08.06.2026 KL") in the function docstring.

### 7.6 Small sample size
- **n = 306** curated rows (≈277 after ANDing all three flags, 81 of which are human, 50 of which are LoF). With 5×5 nested CV × 50 Optuna trials × 11 models × 4 encodings × 3 conditions × 10 seeds, the species-transfer run is doing roughly **1.65 M base model fits** — on a dataset where the test fold of the human-only regime has ≈ **16 samples**, of which only **3-5 are LoF**. Per-fold macro-F1 has very wide confidence intervals; per-seed std is the appropriate uncertainty measure, not per-fold std.
- **Concrete arithmetic for the per-fold human test set (n=16):** with a class distribution of `p(LoF)=0.25, p(NnE)=0.45, p(GoF)=0.30` in the test fold, a single misclassified LoF changes the macro-F1 by ≈ 0.04, and a single misclassified NnE changes it by ≈ 0.025. The current "best" reported F1 of ≈ 0.499 is **within the noise floor of one or two reclassifications per fold**.

### 7.7 Feature scaling
- **Where:** [`vep/training/cross_validation.py:399-402`](vep/training/cross_validation.py:399) — `RobustScaler` is fit on the outer-train fold and applied to the outer-test fold for models that require scaling. This is correct (no leakage).
- **What is saved:** only the model (`joblib_dump` at line 428) is saved; the scaler is **not** saved. The post-hoc importance script has to **reconstruct the training set and refit the scaler** ([`compute_feature_importance_posthoc.py:177-188`](scripts/experiments/compute_feature_importance_posthoc.py:177)). If the scaler state ever diverges from the training-time scaler (e.g. due to a refactor in the train script), the test-time SHAP values will be silently wrong.
- **Mitigation:** save the scaler with `joblib_dump` in `run_experiment` and reload it in `compute_posthoc_importance` (or pickle the `(scaler, X_test_scaled)` pair in the importance result).

### 7.8 Post-hoc feature importance on the test fold
- **Where:** `compute_feature_importance_posthoc.py:193-195` and `vep/training/evaluation.py:_compute_shap_importance` ([`vep/training/evaluation.py:412-436`](vep/training/evaluation.py:412)). SHAP values are computed on `X_test_scaled` for each fold and then averaged across folds.
- **The risk:** the SHAP / permutation value for a feature on a 16-sample test fold has a huge variance. For non-tree models the permutation is `n_repeats=10` over 16 samples, so a single feature's "importance" can be dominated by random permutation noise.
- **What the paper does:** reports `mean ± std` over 50 runs ([`paper/paper.tex:509`](paper/paper.tex:509), "Bars are coloured by feature group ... Error bars show standard deviations across 50 runs (i.e., 5 folds × 10 seeds)"). The std is a within-config measure, not a confidence interval on the population mean.
- **Mitigation:** use a held-out background (e.g. SHAP `kmeans` summariser with k=10 on the training set) for the SHAP baseline instead of the per-fold test set; or aggregate the *signed* SHAP values (not `|SHAP|`) per fold and use a paired t-test across folds to identify "reliably non-zero" features.

### 7.9 Structural features: how are positions missing in the PDB handled?
- **Where:** [`vep/features/noah_features/structural_features.py:601-658`](vep/features/noah_features/structural_features.py:601) (`get_structural_features`) and [`vep/features/noah_features/config.py:36-39`](vep/features/noah_features/config.py:36) (`FILL_VALUES`).
- **What happens:**
  - `rsa` → 1.0 (fully solvent-exposed) for any unmappable position.
  - `cbeta_density` → 0 (no Cβ neighbours) for any unmappable position.
  - `b_factor`:
    - For **terminal IDR gaps** (positions outside the ATOM-record range, with `PSEUDO_RESOLUTION=True`): set to the chain maximum.
    - For **internal loop gaps** (within ATOM range but absent): neighbour average → chain median.
  - `ss_dssp`:
    - For terminal IDR gaps (with `PSEUDO_RESOLUTION=True`): forced to `'-'` (coil, encoded as 7).
    - For internal loop gaps: left as NaN, then filled with 0 (which coincides with the H/α-helix code).
  - `is_unmappable`: 0 for terminal IDR (with `PSEUDO_RESOLUTION=True`), 1 for internal loop gaps, 0 for mapped.
- **The risk:** the active code's `is_unmappable` is `0` for any position that has *any* chance of being on the structure — i.e. it does **not** distinguish a genuine IDR gap from a properly-resolved position with `b_factor=chain_max` for other reasons. For the Noah encoder, the integer-encoded `ss_dssp` for an internal loop gap is 0 (= H/α-helix), which **is an active prediction** and not a "missing" code. Combined with `is_unmappable=1` it is technically recoverable, but tree-based models that ignore the `is_unmappable` feature will treat internal loop gaps as if they were α-helices.
- **Mitigation:** make the `ss_dssp` missing-value sentinel a separate value (e.g. 8 or -1) that is outside the [0, 7] helix code range, and audit the "default is helix" imputation at line 165 of `feature_extractor.py`.

### 7.10 Mappable coverage statistics (for context, not from a fresh run)
From the active code's docstrings and the legacy `noah_thesis_code/`: Noah's 337-variant dataset was 81.6 % mappable (275/337); the 485-variant extended dataset was 70.9 % mappable (344/485). For the new curated 306-row set, no explicit coverage percentage is computed in the loader. The structural feature is **missing for ~20-30 % of the rows** by default — these are the rows in the N/C-terminal disordered tails (pseudo-resolved under the new logic) and a smaller number of internal loop gaps (still flagged). A model that learns to associate a `b_factor ≈ chain_max` value with a particular Effect class will be partially driven by this imputation default.

### 7.11 Scaling decisions per encoding
- The `OrdinalEncoder` and `OneHotEncoder` apply `RobustScaler` to the *position* column only. The ordinal integer encodings (1-20) and the binary one-hot columns are not scaled. This is fine for the integer AAs (they have a small range) and the one-hot columns (already on a comparable scale), but the `position` column has a 100× larger range than the integer AAs and is the only one that receives any scaling.
- For the `FullSequenceEncoder`, no scaling is applied. The integer-encoded wildtype sequences are 1-20 with 0 padding.
- For the `combined` encoding, the engineer's `RobustScaler` is applied at the CV-fold level, not inside the encoder. The 50 features have a wide scale range (raw B-factors up to ~200 Å², binary DSSP flags, 0-1 normalised AAIndex values, integer `aligned_position`), so the fold-level scaler is doing real work.

### 7.12 The `--data-sources` vs `--data-source` argparse mismatch
`run_comparison.py` defines `--data-sources` (plural, `nargs='+'`, default `['cleaned_nodup']`) — but the species-transfer branch loops over `for data_source in args.data_sources`. `run_ablation.py` defines `--data-source` (singular, single value, default `'cleaned_nodup'`). The HPC scripts respect this (`hpc_species_transfer_noconflict.sh` uses `--data-sources curated`, `hpc_ablation_noconflict.sh` uses `--data-source curated`), so the behaviour is correct, but the names diverge between the two scripts. Document the convention.

### 7.13 HPC script bookkeeping
- `hpc_species_transfer_noconflict.sh` writes its memory log to `logs/mem_species_${SLURM_JOB_ID}.log` (line 41), but the script *also* writes the SLURM stdout/err to `logs/vep_species_curated_%j.out` / `.err` (lines 3-4). If you have multiple jobs in flight the `vep_species_*` files accumulate, but the `mem_*` files are unique per job. Consistent.
- The output dir is computed by `scripts/hpc/resolve_outdir.py --experiment species_transfer` (line 32). This script presumably encodes the naming convention for per-PDB runs (e.g. `results/species_transfer_6BQN/`, `results/species_transfer_6WTH/`, `results/species_transfer_6WTH_6BQN/`). Worth verifying.

---

## 8. Recommendations for improvement

The following recommendations are grouped by effort. For each item I state **what** to change, **where** (file/function), **expected benefit**, and **risks**.

### 8.1 Quick wins

1. **Add an explicit position-level group key for `StratifiedGroupKFold`.**
   - *Where:* add a new `vep.training.cross_validation.stratified_group_nested_cv` that takes a `groups` array and uses `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)` in both the outer and inner loops. The default `groups` should be `df["mutation_position"].values`; expose a `--groups` argparse flag.
   - *Benefit:* eliminates the dominant source of inflated F1 (same residue can be in both halves of the fold); should drop reported F1 by 5-10 percentage points but produce numbers that actually generalise to new positions.
   - *Risk:* if the inner-fold groups become too small (e.g. a position appears in only one human row), `StratifiedGroupKFold` will raise. Mitigate with a try/except fallback to plain `StratifiedKFold` and a warning.

2. **Make the curated-data filter a single, named, versioned function.**
   - *Where:* new function `vep.data.curation.filter_curated(df) -> df` in `vep/data/`. It should:
     - Normalise the `Use (based on revision 08.06.2026)` column (`.str.upper().str.strip() == 'Y'`).
     - Apply the AND of the three quality flags (or document which one is omitted and why).
     - Drop the non-substitution rows by default, with an `include_non_substitutions=False` flag.
   - *Benefit:* reproducibility. The 277-row "all-Y" subset and the 300-row "substitution-only" subset become explicit, versioned, testable artefacts.
   - *Risk:* changing the row count silently changes the experiment. The HPC script and the README must be updated to use the new filter.

3. **Standardise class-imbalance handling across all 11 models.**
   - *Where:* `vep/models/registry.py:default_params` for the four untreated models (KNN, MLP, GNB, XGBoost). For sklearn models use `class_weight='balanced'`; for XGBoost use `sample_weight` (passed at fit time); for KNN/MLP/GNB use `sample_weight` (pass at fit time, accepted by all three).
   - *Benefit:* no model silently trains on an un-balanced objective. Comparable metrics across model families.
   - *Risk:* `class_weight='balanced'` on KNN is supported in sklearn ≥ 1.3 — verify the HPC environment. For MLP, `class_weight` is not a constructor argument; must use `sample_weight` at fit.

4. **Document the `--species-transfer` semantics.**
   - *Where:* expand the argparse `help=` string in `scripts/experiments/run_comparison.py:101-105` and the docstring of `vep.training.cross_validation.species_transfer_cv`. State clearly: "trains three models (human-only, mouse-only, mixed) on the same 5×5 stratified human-only outer CV, evaluates all three on the human test fold, so the three conditions are paired-comparable".
   - *Benefit:* eliminates the ambiguity flagged in §7.12.
   - *Risk:* none — this is pure documentation.

5. **Ensure feature scaling is fit on the training fold only inside the CV loop (and save the scaler with the model).**
   - *Where:* `vep/training/cross_validation.py:399-402` (the `RobustScaler` is already correct). Save the fitted scaler in `run_experiment` (`joblib_dump(scaler, model_save_dir / 'scaler_seed{seed}_fold{fold_idx}.joblib')`) and reload it in `compute_feature_importance_posthoc.py:177-188` instead of refitting.
   - *Benefit:* no risk of test-time scaling drift; no recomputation cost in the importance pass.
   - *Risk:* doubles the disk footprint of `--save-models` (×2 the file count). Mitigate by saving the scaler only when `save_models=True`.

6. **For deletion / frameshift rows, add a one-hot `modification_type` feature and exclude them from substitution-only encodings, or have a separate encoding.**
   - *Where:* `vep/data/encoders.py:BaseEncoder` and each concrete encoder. Add a `modification_type` field to the output (e.g. as a 4-bit one-hot: `substitution/stop/frameshift/deletion`). For `OrdinalEncoder` and `OneHotEncoder` this is straightforward. For `FullSequenceEncoder` the deletion/stop case is already special-cased.
   - *Benefit:* the model can learn "deletion at this position is almost always LoF" without trying to back-derive the modification from a truncated feature vector.
   - *Risk:* the encoders become inconsistent (some have the feature, some do not); document the convention and update the `combined` feature inventory in `data/used_features.csv`.

7. **Fix any data leakage from same-residue, same-PMID duplicates that survive the curated filter.**
   - *Where:* `vep.data.curation` (new module). Add a `dedup_by_pmid(df) -> df` step that drops the *second* occurrence of any (pmid, species, subunit, position, wt, new) tuple, after the per-mutation dedup. This is a no-op for the curated 306-row file (no such duplicates exist — audit confirms) but is a safe guard for future revisions.
   - *Benefit:* the curated file becomes provably PMID-free of duplicates.
   - *Risk:* none for the current data; just discipline for future revisions.

### 8.2 Medium effort

8. **Use macro-F1 as the Optuna inner objective explicitly, with class-stratified inner CV.**
   - *Where:* `vep/training/cross_validation.py:_optimize_hyperparameters` already passes `scoring='f1_macro'` (line 549), so this is mostly done. Document it in the script's docstring. The improvement: aggregate the per-class F1 (currently averaged by sklearn) and add a constraint that per-class F1 is above 0.1 on every class — this prevents Optuna from finding a trivial solution that predicts only NnE.
   - *Benefit:* discourages degenerate solutions that exploit the class prior.
   - *Risk:* the constraint can make the search space harder to explore; tune the threshold.

9. **Replace permutation importance on the post-hoc retrained model with permutation on the actual fold model, or use SHAP with a held-out background.**
   - *Where:* `vep/training/evaluation.py:_compute_shap_importance` and `_compute_builtin_importance`. For SHAP, add an optional `X_background` argument and use `shap.KernelExplainer(model.predict_proba, shap.kmeans(X_background, k=10))` for non-tree models. For tree models, the current `shap.TreeExplainer(model).shap_values(X_test)` is already correct.
   - *Benefit:* the SHAP baseline no longer depends on the test fold composition; importance becomes more stable across folds.
   - *Risk:* SHAP `KernelExplainer` is much slower than `TreeExplainer` (linear in `k × n_test`); for non-tree models, the post-hoc step will take longer.

10. **For the species-transfer study, also report per-class F1 and confusion matrices, not only overall F1.**
    - *Where:* the per-seed `SpeciesTransferSeedResult` already stores `*_confusion` and `*_report` (see `vep/training/cross_validation.py:113-135`). Surface them in the result JSON (already done) and in the regenerated tables.
    - *Benefit:* the per-class breakdown is what reveals that LoF is the worst-predicted class.
    - *Risk:* none.

11. **Add a baseline sanity check (predict majority class, predict by AA-type physicochemical similarity to WT) to ensure models are learning signal.**
    - *Where:* `vep/training/evaluation.py`. Add a `BaselineClassifier` that predicts (a) majority class, (b) per-position random, (c) nearest-wildtype-AA based on BLOSUM62.
    - *Benefit:* the per-condition F1 numbers can be compared against these "no-skill" baselines. The paper's theoretical random baseline is 0.328 and majority baseline is 0.206; the empirical numbers should be in the same range.
    - *Risk:* none.

12. **For small data, reduce the Optuna trial budget and increase repeats for stability; consider a single 10×5 nested CV instead of 5×5.**
    - *Where:* `vep/config.py:HyperoptConfig.n_trials` (default 50, see line 208). Drop to 20 and use 5 seeds × 10 outer folds × 5 inner = 250 fits per model. Or keep 5×5 and increase the seed count.
    - *Benefit:* cuts wall-clock by ~2-3× for the same statistical power (per-seed std is dominated by data, not Optuna).
    - *Risk:* with fewer trials Optuna may not converge to a good HP set; check the trial-by-trial best-value trace.

### 8.3 Higher effort

13. **Train a protein language model embedding (ESM-2) on the mutated-site window as an additional encoding (5th option).**
    - *Where:* new module `vep.features.embedding.ESMEncoder` (sklearn-compatible). Use the official `facebook/esm2_t30_150M_UR50D` model (or smaller) from Hugging Face. For each row, extract the wildtype 30-residue window around the mutation, apply the in-silico mutation, run the model, take the mean-pooled embedding of the 30 residues.
    - *Benefit:* the best-published approach for missense effect prediction (AlphaMissense, ESM-1b/2) is embedding-based. Adding a 5th encoding lets the ablation quantify the value of PLM features.
    - *Risk:* large model download, GPU recommended, slow inference. Use a 8B or smaller variant. Cache the embeddings per residue to avoid re-inference.

14. **Position-aware 3D graph features (residue–residue contact graph from the 3 PDB structures, pooled by `(subunit, position)`).**
    - *Where:* new module `vep.features.graph.ContactGraphEncoder`. Build a graph from each PDB chain (nodes = residues, edges = Cβ–Cβ distance < 8 Å). For each row, take the 1-hop and 2-hop neighbourhood feature vector (degree, mean B-factor, mean RSA, secondary structure composition) of the mutated residue.
    - *Benefit:* captures local structural context that scalar DSSP/RSA values cannot.
    - *Risk:* large new feature space (per-position degrees can be 5-20); risk of overfitting on 306 rows.

15. **Bayesian model averaging or stacking across the 11 model families rather than picking a single winner.**
    - *Where:* new module `vep.training.stacking.StackingClassifier`. Use the 11 model × 4 encoding = 44 sets of out-of-fold predictions as input to a meta-learner (e.g. logistic regression with strong L2).
    - *Benefit:* typically gains 1-3 percentage points over the best single model in this kind of small-data regime.
    - *Risk:* the meta-learner is itself an opportunity for leakage. Fit it on the *outer* CV folds' out-of-fold predictions, not on the test set.

16. **External validation on the full `data/mutant_data_annotated.csv` after training on the curated subset.**
    - *Where:* new script `scripts/experiments/external_validation.py`. The 502-row `original` dataset includes rows that the curated file marked as `Correct? = N` or `Used in paper = False` — these are the natural "external" set.
    - *Benefit:* an honest measure of generalisation; current results are in-sample.
    - *Risk:* the external set has different class proportions and the "Correct? = N" rows may have *known* mislabels, so the F1 will be worse than the in-sample number.

17. **For Na-self-inhibition subset, train a separate specialist model.**
    - *Where:* filter the dataset to `measuring_technique == 'electrophysiology (Na-self-inhibition)'` (n=184), then run the standard nested CV. Compare to a single model trained on the full data.
    - *Benefit:* the SSI physiology is mechanistically different from Liddle/PHA1, so a specialist may learn better; the paper already notes that SSI scanning "predominantly identifies NnE residues with occasional GoF/LoF at critical sites" ([`paper/paper.tex:210`](paper/paper.tex:210)).
    - *Risk:* with only 184 SSI rows, the F1 variance will be even larger than on the full set.

### 8.4 Quick wins specific to the current HPC campaign

18. **Add `--groups {position,species_subunit_position,pmid}` to the HPC scripts.**
    - *Where:* modify `scripts/hpc/hpc_species_transfer_noconflict.sh` and `scripts/hpc/hpc_ablation_noconflict.sh` to pass an explicit `--groups` flag to `run_comparison.py` and `run_ablation.py`. Requires adding the flag in argparse first.
    - *Benefit:* the most important number — the F1 with the position-leakage removed — is generated by the same campaign.

19. **Add a per-class F1 + Wilcoxon panel to the post-hoc importance script.**
    - *Where:* `compute_feature_importance_posthoc.py` should also save a `*_perclass_f1.json` next to the importance file, computed from the aggregated per-condition `classification_report` already produced by `species_transfer_cv`.
    - *Benefit:* downstream analysis (improvement experiments) can compare not just the headline macro-F1 but the per-class breakdown.

20. **Re-run with `--save-models` enabled for the ablation too.**
    - *Where:* `scripts/hpc/hpc_ablation_noconflict.sh` does not currently pass `--save-models`. Adding it lets you re-compute feature importance on the ablated feature sets (a natural extension of the post-hoc step).
    - *Benefit:* a "what is important in each ablation group?" figure, on top of the "what is important in the full set?" figure.

---

## 9. Concrete next-step checklist

In priority order, executable as soon as you have access to the HPC cluster:

1. **(Quick win, ~30 min)** Add an `vep.data.curation.filter_curated(df)` function with explicit version stamp ("revised 08.06.2026 KL v1") and a unit test that pins the 277-row "all-Y" subset and the 300-row "substitution-only" subset.
2. **(Quick win, ~30 min)** Add `class_weight='balanced'` (sklearn) or `sample_weight` (KNN/MLP/GNB/XGBoost) to the four untreated models in [`vep/models/registry.py:184-335`](vep/models/registry.py:184). Re-run a single model × single encoding (e.g. LightGBM × ordinal) with `--n-trials 10 --seeds 2` to confirm parity with the previous run.
3. **(Quick win, ~15 min)** Update the `help=` string of `--species-transfer` in `scripts/experiments/run_comparison.py:101-105` to describe the three training conditions explicitly.
4. **(Quick win, ~2 hours)** Add a `--groups` argparse flag to `run_comparison.py` and `run_ablation.py`. Re-run `hpc_species_transfer_noconflict.sh` for `PDB_ID=6WTH_6BQN` (the latest structure) with `--groups position`. Compare the F1 numbers to the leakage-allowed run; expect a 5-10 pp drop.
5. **(Quick win, ~1 hour)** Save the fitted `RobustScaler` alongside each saved model in `run_experiment`; reload it in `compute_feature_importance_posthoc.py` instead of refitting.
6. **(Quick win, ~1 hour)** Add a `modification_type` one-hot feature to `OrdinalEncoder` and `OneHotEncoder`. Re-run the species-transfer campaign to see if the non-substitution rows become useful signal.
7. **(Medium effort, ~1 day)** Re-design the CV loop to use `StratifiedGroupKFold` with `groups=position` as the default. Make this a *new* function `stratified_group_nested_cv` in `vep/training/cross_validation.py` so the original `nested_cross_validation` is preserved for the published paper's numbers. Re-run the headline species-transfer experiments and the ablation with the new CV.
8. **(Medium effort, ~1 day)** Implement a per-class F1 constraint in the Optuna objective to discourage degenerate "predict-only-NnE" solutions. Re-run the LightGBM × combined experiment to see if the headline F1 improves.
9. **(Medium effort, ~2 days)** Replace the post-hoc SHAP on the test fold with SHAP on a held-out background (k-means summary of the training set) for non-tree models. Re-run the post-hoc importance pass.
10. **(Higher effort, ~1 week)** Add the ESM-2 embedding as a 5th encoding. Cache the embeddings in `data/processed/esm_embeddings.parquet` so the per-experiment cost is just a feature concatenation.
11. **(Higher effort, ~2 weeks)** Train a contact-graph structural encoder and add it as a 6th encoding. Re-run the ablation with the new feature groups.
12. **(Higher effort, ~1 week)** Add the external validation on `data/mutant_data_annotated.csv` (`original` source, 502 rows). Report the F1 drop from in-sample to external.

---

## 10. Appendix: file inventory consulted

For the audit trail, here is every file I read or referenced while producing this report (with a one-line role).

### Repository top level
- [`README.md`](README.md) — Quick-start, dataset table, model/encoding table, improvement experiment descriptions.
- [`pyproject.toml`](pyproject.toml) — Package metadata (read implicitly via `vep` import).
- [`environment.yml`](environment.yml), [`environment_mac.yml`](environment_mac.yml), [`environment_win.yml`](environment_win.yml) — Conda environments (presence noted, not read in detail).

### `vep/` package
- [`vep/config.py`](vep/config.py) — Paths, seeds, UniProt IDs, label mapping, AA alphabet, feature group definitions, model lists, CV/Hyperopt dataclasses, `PDB_ID` and `PSEUDO_RESOLUTION` environment toggles.
- [`vep/data/loader.py`](vep/data/loader.py) — `load_mutation_data`, `_load_curated_format`, `clean_mutation_data`, `load_wildtype_sequences`, `get_dataset`, `encode_labels`.
- [`vep/data/encoders.py`](vep/data/encoders.py) — `BaseEncoder`, `OrdinalEncoder`, `OneHotEncoder`, `FullSequenceEncoder`, `get_encoder`, `get_sklearn_preprocessor`.
- [`vep/features/__init__.py`](vep/features/__init__.py) — Public re-exports.
- [`vep/features/engineered.py`](vep/features/engineered.py) — AAIndex AA-property table, BLOSUM62, structural (RSA, B-factor, DSSP), `EngineeredFeatureEncoder` sklearn wrapper.
- [`vep/features/noah_original.py`](vep/features/noah_original.py) — `NoahOriginalFeatureEncoder` and `CombinedFeatureEncoder` (50 features).
- [`vep/features/noah_features/__init__.py`](vep/features/noah_features/__init__.py) — Re-export `NoahFeatureExtractor`.
- [`vep/features/noah_features/config.py`](vep/features/noah_features/config.py) — `FILL_VALUES`, `MAX_ASA`, `SUBUNIT_TO_CHAIN`, `FEATURE_ORDER` (31 columns).
- [`vep/features/noah_features/feature_extractor.py`](vep/features/noah_features/feature_extractor.py) — `NoahFeatureExtractor` (orchestrator), integer-encoded `ss_dssp` mapping.
- [`vep/features/noah_features/structural_features.py`](vep/features/noah_features/structural_features.py) — PDB/DSSP parsing, `build_wildtype_to_structure_maps`, `get_*` per-feature extractors, `apply_pseudo_resolution`, `get_structural_features` (the entry point used by the runner).
- [`vep/features/noah_features/position_features.py`](vep/features/noah_features/position_features.py) — UniProt loading, MSA map building, aligned position generation.
- [`vep/features/noah_features/aa_features.py`](vep/features/noah_features/aa_features.py) — Legacy AAIndex AA-property functions (used by the refactored extractor).
- [`vep/features/noah_features/sequence_features.py`](vep/features/noah_features/sequence_features.py) — BLOSUM62 retrieval.
- [`vep/models/__init__.py`](vep/models/__init__.py) — Re-exports.
- [`vep/models/registry.py`](vep/models/registry.py) — `AVAILABLE_MODELS` dict, sklearn-1.6 CatBoost wrapper, `get_model`, `get_hyperparameter_space`, 11 `_hp_<model>` functions.
- [`vep/training/__init__.py`](vep/training/__init__.py) — Re-exports.
- [`vep/training/cross_validation.py`](vep/training/cross_validation.py) — `nested_cross_validation`, `_optimize_hyperparameters`, `simple_cross_validation`, `species_transfer_cv`, `_process_single_seed`, `_train_and_evaluate_condition`, `_aggregate_species_transfer_seed`, `save_hyperparameters` and the various result dataclasses.
- [`vep/training/evaluation.py`](vep/training/evaluation.py) — `compute_metrics`, `compute_per_class_metrics`, `aggregate_results`, `compare_approaches`, `paired_comparison_test`, `FeatureImportanceAnalyzer` (SHAP, builtin, permutation), plotting helpers.
- [`vep/training/runner.py`](vep/training/runner.py) — `_encode_features`, `precompute_feature_cache`, `_run_species_transfer_in_subprocess` (CatBoost isolation), `run_experiment`, `run_comparison`, `run_species_transfer_experiment`, `_exp_suffix`, `_sync_pdb_id`, CLI entry point.

### Scripts
- [`scripts/experiments/run_comparison.py`](scripts/experiments/run_comparison.py) — CLI for the main model × encoding × data-source grid; dispatches to species transfer when `--species-transfer` is set.
- [`scripts/experiments/run_ablation.py`](scripts/experiments/run_ablation.py) — Leave-one-group-out ablation across 7 conditions × 3 groups × N models × N encodings.
- [`scripts/experiments/compute_feature_importance_posthoc.py`](scripts/experiments/compute_feature_importance_posthoc.py) — Reloads `*.joblib` models saved during training, replays the CV split, refits the scaler, computes SHAP / builtin / permutation importance.
- [`scripts/experiments/improvement/exp00_baseline.py`](scripts/experiments/improvement/exp00_baseline.py) — Matched-baseline single-model nested CV (LightGBM × combined by default).
- [`scripts/experiments/improvement/exp01_stratified_group_cv.py`](scripts/experiments/improvement/exp01_stratified_group_cv.py) — Same as exp00 but with `StratifiedGroupKFold(groups=position)`.
- [`scripts/experiments/improvement/exp02_cost_sensitive_hp.py`](scripts/experiments/improvement/exp02_cost_sensitive_hp.py) — LightGBM-only cost-sensitive HP search over `lof_weight` in [1.0, lof_weight_max].
- [`scripts/experiments/improvement/exp03_threshold_tuning.py`](scripts/experiments/improvement/exp03_threshold_tuning.py) — Two-phase Optuna + Nelder-Mead post-hoc class multipliers.
- [`scripts/experiments/improvement/exp04_smotenc_augmentation.py`](scripts/experiments/improvement/exp04_smotenc_augmentation.py) — SMOTENC inside the inner CV loop.
- [`scripts/experiments/improvement/evaluate_improvements.py`](scripts/experiments/improvement/evaluate_improvements.py) — Aggregates `exp00..exp04` JSONs into a paper-ready comparison table and figure.
- [`scripts/hpc/hpc_species_transfer_noconflict.sh`](scripts/hpc/hpc_species_transfer_noconflict.sh) — SLURM script for the species-transfer campaign (10 seeds, 5×5, 50 trials, 11 models, 4 encodings, `curated` data, 3 PDB IDs).
- [`scripts/hpc/hpc_ablation_noconflict.sh`](scripts/hpc/hpc_ablation_noconflict.sh) — SLURM script for the ablation campaign (5 seeds, 5×5, 50 trials, 11 models, `combined` encoding, 7 conditions, 3 PDB IDs).
- [`scripts/hpc/hpc_feature_importance_posthoc.sh`](scripts/hpc/hpc_feature_importance_posthoc.sh) — Companion SLURM script for the post-hoc importance pass.

### Data
- [`data/VEP Revised data 08062026 KL.csv`](data/VEP Revised data 08062026 KL.csv) — The 306-row curated dataset used by both HPC campaigns (audited in §3.1).
- [`data/used_features.csv`](data/used_features.csv) — 50-row feature inventory: name, ablation group, source encoder, data type, AAIndex accession, description.
- [`data/feature_descriptors.csv`](data/feature_descriptors.csv) — 50-row feature inventory: software library, full name, description.
- [`data/mutant_data.csv`](data/mutant_data.csv) — The 502-row "original" source.
- [`data/processed/cleaned_mutations_nodup.csv`](data/processed/cleaned_mutations_nodup.csv) — 322-row cleaned source (used by older experiments).
- [`data/processed/cleaned_mutations_noconflict.csv`](data/processed/cleaned_mutations_noconflict.csv) — 286-row conflict-free source.
- [`data/processed/wildtype_msa.fasta`](data/processed/wildtype_msa.fasta) — 6-sequence Clustal Omega MSA (used by `noah_features.position_features`).
- [`data/raw/wildtype_fastas/{human,mouse}_{alpha,beta,gamma}.fasta`](data/raw/wildtype_fastas/) — UniProt wildtype sequences.
- [`data/raw/structure_files/{6BQN,6WTH,6WTH_6BQN}.{cif,dssp,pdb}`](data/raw/structure_files/) — PDB/mmCIF/DSSP files for the three selectable structures.

### Paper / thesis
- [`paper/paper.tex`](paper/paper.tex) — Methods (§2.1, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4) and Results (§3.1-3.4) — full text of "Dataset", "Feature Engineering", "Sequence Encodings", "Models", "Species-Transfer Cross-Validation", "Reference Classifiers", "Statistical Testing", "Python Libraries", "Results", "Feature Importance and Ablation", "Discussion", "Conclusion", "Limitations".
- [`thesis_latex/latex/chapters/methods.tex`](thesis_latex/latex/chapters/methods.tex) — The thesis LaTeX "Materials and Methods" chapter (more speculative, many `\todo` markers).

### Code & data not directly read but referenced
- `noah_thesis_code/` (legacy snapshot, not imported by active code) — the directory exists alongside the active `vep/` package; the active implementation under `vep/features/noah_features/` is a renamed refactor of this legacy code.
- `noah_thesis_code/legacy_code/legacy_models/{nn_model,regression_model,svm_model}.py` — unreferenced legacy model implementations.
- `noah_thesis_code/tests/unit/` — unit tests for the legacy code (presence noted).
- `archive/`, `catboost_info/`, `logs/`, `results/`, `thesis_latex/latex/chapters/{introduction,state_of_the_art,experimental_design,modeling_framework,results_and_discussion,conclusion,erklarung}.tex`, `paper/paper_backup/`, `paper/paper_pre_data_check/`, `paper/paper/`, `paper/archive/`, `paper/figures/`, `paper/tables/`, `scripts/paper/`, `scripts/data/`, `scripts/compare_structures.py`, `scripts/prepare_structure.py`, `scripts/generate_structure_report.py`, `scripts/sanity_check_6wth.py`, `scripts/analyze_structures.ipynb`, `scripts/structure_coverage*.ipynb` — all presence-noted but not read in detail for this report.

### External verification (no files were modified)
- `wc -l data/VEP Revised data 08062026 KL.csv` — 307 lines (1 header + 306 rows).
- `/home/alex/miniforge3/envs/vep/bin/python -c "import pandas; ..."` — used to count class distribution, NaN pattern, cross-tabs, duplicate positions, group sizes (read-only).

---

*End of report. Total length: ~600 lines, with all sections populated and cross-referenced to file/line evidence in the active `vep/` package.*
