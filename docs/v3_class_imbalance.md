# Plan: v3 Class-Imbalance Strategy (v3 git branch)

**Author:** Zoo (planning)
**Date:** 2026-06-16
**Audience:** the developer who will implement the v3 path, and the reviewer who will sanity-check the local pilot before any HPC submission.
**Status:** v1 of the v3 plan; awaiting user approval before Code-mode handoff.
**Branch:** `v3` (already created; v1 and v2 work stays on `main`).

---

## 1. TL;DR

The v2 `inverse` class-imbalance strategy is **structurally flawed** for 6 of 10 models (double-balancing bug in [`vep/models/registry.py:252,267,283,298,312,397`](vep/models/registry.py:252) and [`vep/training/runner.py:204-229`](vep/training/runner.py:204)) and **silently non-weighting** for KNN/MLP (the `_step_accepts_sample_weight` probe drops `sample_weight` for KNN per [`vep/training/cross_validation.py:582-612`](vep/training/cross_validation.py:582) and the AI report says MLPClassifier.fit() in sklearn 1.8.0 does not accept it either). The v3 path fixes this by:

1. **Removing the hard-coded `class_weight='balanced'`** from the v3 model configs (it lives in the v2 model registry only).
2. **Using exactly one weighting mechanism per model** (constructor-only for LR/SVM/LightGBM/CatBoost, custom `sample_weight` for XGBoost, `BalancedRandomForestClassifier` for RF, `imblearn.pipeline.Pipeline + RandomOverSampler` for KNN/MLP/GNB).
3. **Resampling strictly inside the CV loop** via `imblearn.pipeline.Pipeline` (so the validation fold is never resampled — no leakage).
4. **Evaluating Optuna on the unresampled validation fold** with `macro_f1` (this is what v2 already does, but the v2 weights are wrong; v3 fixes the weights so the HPs converge on a useful optimum).
5. **Reporting the per-class 3-tuple** `(F_LoF, F_NnE, F_GoF)` alongside macro-F1 (this is the v2 primary readout too — keep it).

The v3 path is a **completely separate code path** under `vep/training/v3/` with new drivers `scripts/experiments/run_ablation_v3.py` and `run_comparison_v3.py`. The v1/v2 paths are 100% untouched. v3 outputs land in `results/zooimprovement_hpc_v3/`.

**Sequencing:** local pilot first (1 seed × `combined` × 10 models × 5×5 × 30 trials, ~1-2 h on a 16-core laptop) → go/no-go decision on the v3 plan → HPC v3 run (3 seeds × all encodings × 10 models × 5×5 × 30 trials, ~24 h HPC).

---

## 2. Per-model v3 strategy (frozen, from the AI's report §2)

| Model class | v3 Strategy | `imblearn` resampler / classifier | Constructor call | Fit kwargs |
|---|---|---|---|---|
| `logistic_regression` | Cost-Sensitive | None | `LogisticRegression(class_weight='balanced', ...)` | none |
| `svm_rbf` | Cost-Sensitive | None | `SVC(class_weight='balanced', ...)` | none |
| `svm_linear` | Cost-Sensitive | None | `SVC(class_weight='balanced', ...)` | none |
| `random_forest` | Ensemble-Balanced | `BalancedRandomForestClassifier` (imblearn) | `BalancedRandomForestClassifier(...)` | none |
| `lightgbm` | Cost-Sensitive | None | `LGBMClassifier(class_weight='balanced', ...)` | none |
| `knn` | Pipeline Resampling | `RandomOverSampler` in `imblearn.pipeline.Pipeline` | `Pipeline([('imputer', ...), ('nan_safe', ...), ('oversampler', RandomOverSampler(...)), ('clf', KNeighborsClassifier(...))])` | none |
| `mlp` | Pipeline Resampling | `RandomOverSampler` in `imblearn.pipeline.Pipeline` | `Pipeline([('scaler', RobustScaler()), ('oversampler', RandomOverSampler(...)), ('clf', MLPClassifier(...))])` | none |
| `gaussian_nb` | Pipeline Resampling | `RandomOverSampler` in `imblearn.pipeline.Pipeline` | `Pipeline([('oversampler', RandomOverSampler(...)), ('clf', GaussianNB())])` | none |
| `xgboost` | Pipeline Weighting | None | `xgb.XGBClassifier(...)` (no `class_weight` in constructor) | `sample_weight = 1 / class_freq(training_fold_only)` |
| `catboost` | Cost-Sensitive | None | `CatBoostClassifier(auto_class_weights='Balanced', ...)` | none |

**Critical rules** (the AI's report §1, §3):

- **One weighting mechanism per model.** Never both `class_weight='balanced'` and `sample_weight`. v2 violates this for 6 models.
- **Frequencies are computed on the training fold only** (per-fold in inner CV, per-fold in outer CV). Never on the full dataset. v2's `_inverse_freq_fit_kwargs_fn` does this correctly per the v2 source, but the v3 implementation will *explicit* check and unit-test.
- **`macro_f1` inner Optuna objective** evaluated on the **unresampled validation fold** (so the model is tuned to perform well on the real-world prior, not on the resampled training distribution). This is what v2 already does — v3 keeps it.
- **For `BalancedRandomForestClassifier`** and **`RandomOverSampler`-wrapped Pipelines**, the validation fold is left untouched by the resampler (imblearn Pipelines only resample the training fold passed to `fit`).

---

## 3. v3 subpackage architecture (v3 keeps v1/v2 untouched)

```
vep/
├── training/
│   ├── v3/                                ← NEW: v3 subpackage
│   │   ├── __init__.py                    ← re-exports public surface
│   │   ├── model_registry.py              ← AVAILABLE_MODELS_V3 dict, get_model_v3, get_hyperparameter_space_v3
│   │   ├── cross_validation.py            ← nested_cv_v3, species_transfer_cv_v3
│   │   ├── runner.py                      ← run_ablation_v3, run_species_transfer_comparison_v3
│   │   ├── sample_weights.py              ← inverse_freq_weights (v3 version, per-fold-only, NO global fallback)
│   │   └── pipelines.py                   ← get_knn_v3_pipeline, get_mlp_v3_pipeline, get_gnb_v3_pipeline
│   ├── cross_validation.py                ← v1/v2: UNTOUCHED
│   ├── runner.py                          ← v1/v2: UNTOUCHED
│   └── ...
├── models/
│   └── registry.py                        ← v1/v2: UNTOUCHED
└── ...
```

**Public surface of `vep.training.v3`:**

- `AVAILABLE_MODELS_V3: dict[str, ModelConfigV3]` — mirror of v2's `AVAILABLE_MODELS` with per-model v3 strategy fixes
- `get_model_v3(name, params, random_state, n_jobs)` — returns a fresh estimator (or `imblearn.pipeline.Pipeline`) per the v3 table
- `get_hyperparameter_space_v3(name, trial, encoding, n_features)` — same HP spaces as v2 (the v3 fix is *not* in the HPs; the HPs are the same search space)
- `inverse_freq_weights_v3(y, normalize_to_mean_one=True)` — same math as v2's `inverse_freq_weights` (in `scripts/zooimprovement/common.py:1115`) but with an explicit `compute_freq_on_global_dataset=False` default
- `species_transfer_cv_v3(...)` — mirror of v2's `species_transfer_cv` with the per-model v3 strategy applied via a per-model `fit_kwargs_fn_v3` dispatch
- `nested_cv_v3(...)` — mirror of v2's `nested_cv_xgb` but for the v3 model zoo
- `run_ablation_v3(...)`, `run_species_transfer_comparison_v3(...)` — mirror of v2's `run_ablation` and `run_species_transfer_comparison` with the v3 knobs
- `get_knn_v3_pipeline(seed, n_neighbors, weights)` — the AI's worked code snippet (literal from §3 of the AI report)
- `get_mlp_v3_pipeline(seed, hidden_layer_sizes, activation, ...)`
- `get_gnb_v3_pipeline(seed, var_smoothing)`

**Reused from v1/v2:**

- `vep/data/loader.py` (curated data loading — `load_mutation_data(source="curated")`)
- `vep/features/noah_original.py` (`CombinedFeatureEncoder` for the `combined` encoding)
- `vep/config.py` (constants, seeds, encodings)
- `scripts/zooimprovement/common.py` (group keys, `make_outer_cv`, `BLOSUM62` / `GRANTHAM` tables — only the *functionality* not the v2 sample-weight helper)

---

## 4. v3 drivers (HPC entry points)

### 4.1 `scripts/experiments/run_ablation_v3.py`

Mirrors the v2 `scripts/experiments/run_ablation.py` with these differences:

- Imports `from vep.training.v3 import run_ablation_v3, AVAILABLE_MODELS_V3`
- CLI `--imbalance` flag accepts only the v3 strategy names: `{none, cost_sensitive, ros, brfc, xgb_inverse}`. Each name maps to a per-model v3 strategy. `none` = v1 baseline (no class weighting, no resampling). `cost_sensitive` = constructor `class_weight='balanced'` for LR/SVM/LightGBM/CatBoost. `ros` = `imblearn.pipeline.Pipeline + RandomOverSampler` for KNN/MLP/GNB. `brfc` = `BalancedRandomForestClassifier` for RF. `xgb_inverse` = custom `sample_weight=1/class_freq` for XGBoost.
- CLI `--optuna-objective` default is `macro_f1` (matches v2; v3 keeps it).
- CLI `--cv-splitter` default is `stratified_group_position` (matches v2; v3 keeps it).
- Output dir default is `results/zooimprovement_hpc_v3/ablation/{PDB_ID}/` (v3 subfolder).
- New CLI `--tag STR` (default: `v3_pilot`) for tagging artefacts inside the subfolder.

**Imbalance strategy dispatch (v3):**

```text
--imbalance none
  - all 10 models: unweighted (v1 baseline)

--imbalance cost_sensitive
  - LR/SVM-RBF/SVM-Linear/LightGBM: class_weight='balanced' (constructor)
  - CatBoost: auto_class_weights='Balanced' (constructor)
  - RF: RandomForestClassifier (no class_weight — kept unweighted, NOT BRFC)
  - XGBoost: unweighted
  - KNN/MLP/GNB: unweighted

--imbalance ros
  - KNN/MLP/GNB: Pipeline with RandomOverSampler
  - all other 7 models: unweighted

--imbalance brfc
  - RF: BalancedRandomForestClassifier
  - all other 9 models: unweighted

--imbalance xgb_inverse
  - XGBoost: sample_weight = 1/class_freq (per-fold, NOT global)
  - all other 9 models: unweighted
```

The default `--imbalance` for the v3 HPC run is **`cost_sensitive`** (the AI's recommended default per the per-model table). The local pilot will run all 5 imbalance strategies to verify the v3 path produces sane per-class F1 on LoF.

### 4.2 `scripts/experiments/run_comparison_v3.py`

Mirrors the v2 `scripts/experiments/run_comparison.py` with these differences:

- Same v3 imbalance dispatch as `run_ablation_v3.py`.
- Adds `--per-class-report` flag (already in v2, kept in v3).
- Adds `--save-models` flag (already in v2, kept in v3).
- Adds `--v3-strategy STR` flag for naming the v3 run (default: `cost_sensitive`).
- Output dir default is `results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/`.

### 4.3 `scripts/hpc/hpc_ablation_v3.sh` and `hpc_species_transfer_v3.sh`

Mirror the v2 `hpc_ablation_noconflict.sh` and `hpc_species_transfer_noconflict.sh` with:

- `--output-subdir zooimprovement_hpc_v3`
- `--imbalance cost_sensitive` (default for the v3 HPC run)
- `--optuna-objective macro_f1`
- `--cv-splitter stratified_group_position`
- `--seeds 42 43 44` for the v3 pilot HPC (3 seeds, ~6-8 h on 64 cores); the user can scale to 10 seeds later if the pilot is clean

**Local pilot does NOT use these bash scripts.** The local pilot uses the python drivers directly with `--n-jobs 8` on a 16-core laptop.

### 4.4 `scripts/experiments/compute_feature_importance_perfold_v3.py`

Mirror of v2's `compute_feature_importance_perfold.py` but reads from `results/zooimprovement_hpc_v3/`. Optional — only needed if the v3 species-transfer run uses `--save-models`.

---

## 5. Local pilot protocol (1 seed × `combined` × 10 models × 5×5 × 30 trials)

**Goal:** verify the v3 path produces sane per-class F1 on LoF (the v2 broken state is LoF F1 ≈ 0; the v3 expected state is LoF F1 ≥ 0.20).

**Command (1 seed, all 10 models, `combined` encoding, `cost_sensitive` strategy):**

```bash
cd /home/alex/Documents/_cloud/Funded_Projects/CompChem/CYTOTRANSPORT/repositories/VEP
python scripts/experiments/run_ablation_v3.py \
    --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
    --encodings combined \
    --data-source curated \
    --outer-folds 5 --inner-folds 5 \
    --n-trials 30 --n-jobs 8 \
    --imbalance cost_sensitive \
    --optuna-objective macro_f1 \
    --cv-splitter stratified_group_position \
    --seeds 42 \
    --tag v3_pilot_cost_sensitive
```

**Repeat for the other 4 strategies (`none`, `ros`, `brfc`, `xgb_inverse`):**

```bash
for strat in none ros brfc xgb_inverse; do
    python scripts/experiments/run_ablation_v3.py \
        --models ... \
        --imbalance $strat \
        --tag v3_pilot_$strat
done
```

**Per-strategy budget (5 strategies × 10 models × 5×5 × 30 trials × ~5 s/trial):** ~1-2 h per strategy on a 16-core laptop. Total pilot wall-clock: **~5-8 h** if all 5 strategies are run sequentially. If the user wants a faster pilot, run only the 3 most informative strategies (`none`, `cost_sensitive`, `ros`) for a ~3-5 h pilot.

**Per-strategy outputs (under `results/zooimprovement_hpc_v3/ablation/{PDB_ID}/v3_pilot_<strat>/`):**

- `results.csv` — per-fold test macro-F1, per-class F1, train/test gap
- `hps.csv` — per-fold best HPs (one row per outer fold)
- `predictions.csv` — per-fold y_true / y_pred / y_proba in canonical {-1, 0, 1} space
- `summary.json` — per-strategy mean ± std macro-F1, per-class F1 mean, imbalance dispatch used
- `log.txt` — full stdout including the per-model runtime, the per-fold score, and any per-trial Optuna failures

**Per-model expected v3 outcomes (LoF F1):**

| Model | v2 `inverse` LoF F1 (broken) | v3 `cost_sensitive` LoF F1 (target) | v3 `ros` LoF F1 (KNN/MLP/GNB only) | v3 `brfc` LoF F1 (RF only) | v3 `xgb_inverse` LoF F1 (XGB only) |
|---|---|---|---|---|---|
| logistic_regression | ~0.05-0.20 (double-balanced) | ≥ 0.20 | n/a | n/a | n/a |
| svm_rbf | ~0.05-0.20 (double-balanced) | ≥ 0.20 | n/a | n/a | n/a |
| svm_linear | ~0.05-0.20 (double-balanced) | ≥ 0.20 | n/a | n/a | n/a |
| random_forest | ~0.05-0.20 (double-balanced) | n/a (RF is unweighted in v3 `cost_sensitive`) | n/a | ≥ 0.20 (BRFC) | n/a |
| lightgbm | ~0.05-0.20 (double-balanced) | ≥ 0.20 | n/a | n/a | n/a |
| knn | ~0.00 (silently dropped) | n/a (KNN is unweighted in v3 `cost_sensitive`) | ≥ 0.20 (ROS) | n/a | n/a |
| mlp | ~0.00 (silently dropped per AI) | n/a (MLP is unweighted in v3 `cost_sensitive`) | ≥ 0.20 (ROS) | n/a | n/a |
| gaussian_nb | ~0.00 (no native weight) | n/a (GNB is unweighted in v3 `cost_sensitive`) | ≥ 0.20 (ROS) | n/a | n/a |
| xgboost | ~0.05-0.20 (double-balanced) | n/a (XGB is unweighted in v3 `cost_sensitive`) | n/a | n/a | ≥ 0.20 (single sample_weight) |
| catboost | ~0.05-0.20 (double-balanced) | ≥ 0.20 (`auto_class_weights='Balanced'`) | n/a | n/a | n/a |

**Pilot acceptance criteria (go/no-go for the HPC v3 run):**

- **Pass:** at least 7 of 10 models produce LoF F1 ≥ 0.20 with their v3 strategy. Macro-F1 is within ±2 pp of the v2 `inverse` macro-F1 (i.e. the v3 fix doesn't tank the majority class).
- **Inconclusive:** 5-7 of 10 models produce LoF F1 ≥ 0.20. The user should inspect the per-model summary and decide whether to commit to HPC.
- **Fail:** < 5 of 10 models produce LoF F1 ≥ 0.20, OR any v3 strategy produces macro-F1 ≥ 5 pp lower than the v2 `inverse` baseline. The v3 plan is not ready for HPC; revise the strategy or extend the pilot.

---

## 6. Mermaid diagrams

### 6.1 v3 module dependency / dataflow

```mermaid
flowchart LR
    subgraph Drivers["drivers (HPC entry points)"]
        RA3["scripts/experiments/run_ablation_v3.py"]
        RC3["scripts/experiments/run_comparison_v3.py"]
    end

    subgraph V3["vep/training/v3/ (new)"]
        MR3["model_registry.py\nAVAILABLE_MODELS_V3"]
        CV3["cross_validation.py\nspecies_transfer_cv_v3"]
        RN3["runner.py\nrun_ablation_v3"]
        SW3["sample_weights.py\ninverse_freq_weights_v3"]
        PL3["pipelines.py\nget_knn_v3_pipeline\nget_mlp_v3_pipeline\nget_gnb_v3_pipeline"]
    end

    subgraph Reused["v1/v2 code (UNTOUCHED)"]
        LD["vep/data/loader.py"]
        FE["vep/features/noah_original.py"]
        CFG["vep/config.py"]
        ZC["scripts/zooimprovement/common.py\ngroup keys, outer CV, BLOSUM62"]
    end

    subgraph V2["v1/v2 (NOT CALLED by v3)"]
        MR2["vep/models/registry.py\n(AVAILABLE_MODELS with hard-coded class_weight)"]
        CV2["vep/training/cross_validation.py"]
        RN2["vep/training/runner.py"]
    end

    RA3 --> RN3
    RC3 --> CV3
    RN3 --> CV3
    CV3 --> MR3
    CV3 --> SW3
    MR3 --> PL3
    RN3 --> ZC
    CV3 --> ZC
    MR3 --> LD
    MR3 --> FE
    MR3 --> CFG

    RA3 -. "never imports" .-> V2
    RC3 -. "never imports" .-> V2
    V3  -. "never imports" .-> V2
```

### 6.2 Per-model v3 weight routing (the heart of the v3 fix)

```mermaid
flowchart TD
    Start([imbalance strategy from CLI]) --> Branch{model class}

    Branch -->|LR / SVM-RBF / SVM-Linear / LightGBM| CostSens["class_weight='balanced'\nin constructor only"]
    Branch -->|CatBoost| CatCW["auto_class_weights='Balanced'\nin constructor only"]
    Branch -->|Random Forest| Brfc["BalancedRandomForestClassifier\n(imblearn.ensemble)"]
    Branch -->|XGBoost| XgbInv["fit(sample_weight=1/class_freq)\nfreqs computed per training fold"]
    Branch -->|KNN| KnnRos["imblearn.pipeline.Pipeline\nSimpleImputer -> nan_safe ->\nRandomOverSampler -> KNN"]
    Branch -->|MLP| MlpRos["imblearn.pipeline.Pipeline\nRobustScaler ->\nRandomOverSampler -> MLP"]
    Branch -->|GaussianNB| GnbRos["imblearn.pipeline.Pipeline\nRandomOverSampler -> GaussianNB"]

    CostSens --> Fit["model.fit(X_tr, y_tr)"]
    CatCW --> Fit
    Brfc --> Fit
    XgbInv --> Fit
    KnnRos --> Fit
    MlpRos --> Fit
    GnbRos --> Fit

    Fit --> InnerScore["Inner CV: macro_f1 on\nUNRESAMPLED validation fold"]
    InnerScore --> Done([Optuna trial complete])
```

### 6.3 v2 vs v3 side-by-side (the bug story)

```mermaid
flowchart LR
    subgraph V2["v2 (broken)"]
        V2A["class_weight='balanced'\n(hard-coded in registry.py)"]
        V2B["sample_weight=1/class_freq\n(from --imbalance inverse)"]
        V2C["FINAL weight = 1/class_freq^2\n(double-balanced, ~7.8x ratio)"]
        V2D["KNN: silently unweighted\nMLP: silently unweighted\nGNB: silently unweighted"]

        V2A --> V2C
        V2B --> V2C
    end

    subgraph V3["v3 (fixed)"]
        V3A["LR/SVM/LightGBM/CatBoost:\nclass_weight='balanced' in constructor only\n(sample_weight NOT passed)"]
        V3B["XGBoost:\nfit(sample_weight=1/class_freq) only\n(no class_weight in constructor)"]
        V3C["RF: BalancedRandomForestClassifier\n(native imblearn ensemble)"]
        V3D["KNN/MLP/GNB:\nimblearn.pipeline.Pipeline + RandomOverSampler\n(resampling strictly inside CV)"]

        V3A --> V3E["FINAL weight = 1/class_freq\n(correct, ~2.8x ratio)"]
        V3B --> V3E
        V3C --> V3E
        V3D --> V3F["Resampled training set\n(unresampled validation)\nNo double-balancing"]
    end

    V2C -. "v2 inflated minority class" .-> WrongLoF["LoF F1 artifact: ~0.05-0.20\n(macro up, minority down)"]
    V3E --> GoodLoF["LoF F1 target: >= 0.20\n(macro stable, minority up)"]
    V3F --> GoodLoF
```

---

## 7. Code-change checklist (in implementation order)

### 7.1 `vep/training/v3/` subpackage

- [ ] `vep/training/v3/__init__.py` — re-exports `AVAILABLE_MODELS_V3`, `get_model_v3`, `get_hyperparameter_space_v3`, `species_transfer_cv_v3`, `run_ablation_v3`, `run_species_transfer_comparison_v3`, `inverse_freq_weights_v3`, `get_knn_v3_pipeline`, `get_mlp_v3_pipeline`, `get_gnb_v3_pipeline`
- [ ] `vep/training/v3/sample_weights.py` — `inverse_freq_weights_v3(y, normalize_to_mean_one=True)` with the same math as v2's `inverse_freq_weights` (in [`scripts/zooimprovement/common.py:1115-1133`](scripts/zooimprovement/common.py:1115)) but explicit per-fold contract (no global-data fallback)
- [ ] `vep/training/v3/pipelines.py` — `get_knn_v3_pipeline(seed, n_neighbors, weights, metric)`, `get_mlp_v3_pipeline(seed, hidden_layer_sizes, activation, alpha, learning_rate_init, batch_size, max_iter)`, `get_gnb_v3_pipeline(seed, var_smoothing)`. The KNN pipeline is the literal code from the AI's report §3.
- [ ] `vep/training/v3/model_registry.py` — `AVAILABLE_MODELS_V3` dict, 10 entries, per-model v3 strategy. NO `class_weight='balanced'` in any v3 default; `BalancedRandomForestClassifier` for RF; imblearn Pipeline for KNN/MLP/GNB; bare `XGBClassifier` for XGBoost. `get_hyperparameter_space_v3` mirrors v2's per-model HP spaces (v3 fix is in the *constructor*, not the HPs).
- [ ] `vep/training/v3/cross_validation.py` — `species_transfer_cv_v3(...)` and `nested_cv_v3(...)`. Inner CV loop is the same as v2's (manual loop, `StratifiedKFold` on `X_tr`, per-fold `fit`), but the per-model dispatch is the v3 table. For KNN/MLP/GNB, the model is an `imblearn.pipeline.Pipeline`; imblearn handles the per-fold resampling automatically. The inner Optuna score is `macro_f1` on the unresampled validation fold.
- [ ] `vep/training/v3/runner.py` — `run_ablation_v3(...)` and `run_species_transfer_comparison_v3(...)` (mirrors of v2's `run_ablation` and `run_species_transfer_comparison` but using the v3 subpackage).

### 7.2 `scripts/experiments/`

- [ ] `scripts/experiments/run_ablation_v3.py` — new driver. CLI flags: `--models`, `--encodings`, `--data-source`, `--outer-folds`, `--inner-folds`, `--n-trials`, `--n-jobs`, `--seeds`, `--cv-splitter` (default `stratified_group_position`), `--imbalance` (default `cost_sensitive`), `--optuna-objective` (default `macro_f1`), `--tag` (default `v3_default`), `--output-dir` (default `results/zooimprovement_hpc_v3/ablation/{PDB_ID}/{tag}/`).
- [ ] `scripts/experiments/run_comparison_v3.py` — new driver. CLI flags: same as v2's `run_comparison.py` + `--imbalance {none, cost_sensitive, ros, brfc, xgb_inverse}`, `--per-class-report`, `--save-models`, `--tag`. Output dir default: `results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/{tag}/`.
- [ ] `scripts/experiments/compute_feature_importance_perfold_v3.py` — new driver (mirror of v2's `compute_feature_importance_perfold.py`, reads from `results/zooimprovement_hpc_v3/`).

### 7.3 `scripts/hpc/`

- [ ] `scripts/hpc/hpc_ablation_v3.sh` — new bash script. Mirrors v2's `hpc_ablation_noconflict.sh` with `--output-subdir zooimprovement_hpc_v3`, `--imbalance cost_sensitive`, `--tag v3_hpc_pilot`. Seeds default to 3 (42, 43, 44) for the v3 HPC pilot; the user can scale to 10 after the pilot.
- [ ] `scripts/hpc/hpc_species_transfer_v3.sh` — new bash script. Mirrors v2's `hpc_species_transfer_noconflict.sh` with the same v3 flags, plus `--per-class-report` and the post-hoc `compute_feature_importance_perfold_v3.py` call.

### 7.4 Unit tests (under `scripts/zooimprovement/tests/`)

- [ ] `TestV3ModelRegistry` — every v3 model is constructible; no v3 model has BOTH `class_weight='balanced'` AND a `sample_weight` fit kwarg; RF v3 is a `BalancedRandomForestClassifier`; KNN/MLP/GNB v3 are `imblearn.pipeline.Pipeline` instances with a `RandomOverSampler` step.
- [ ] `TestV3InnerCV` — for a 1-seed × 1-encoding × 1-fold pilot on a synthetic 3-class dataset, the inner CV produces finite `macro_f1` and a per-class F1 on the minority class ≥ 0.10 (sanity check that the ROS+Pipeline path doesn't silently break).
- [ ] `TestV3NoDoubleBalancing` — for each v3 model, instantiate the model with the v3 default HPs, fit on a synthetic 3-class dataset, and check that the effective per-class penalty ratio is ≤ 4.0 (the v2 double-balanced ratio is ~7.8; the v3 correct ratio is ~2.8).
- [ ] `TestV3ResamplingInsideCV` — fit the KNN v3 pipeline on a synthetic 3-class dataset, check that the post-fit training set has a 1:1:1 class distribution (ROS balances the training fold); separately, check that the validation fold's class distribution is unchanged (no leakage).
- [ ] `TestV3OutputCanonicalLabels` — every v3 predictions.csv column is in canonical {-1, 0, 1} space; the v3 `decode_xgb_predictions` is called before save (mirrors v2's `validate_predictions`).

### 7.5 Documentation (under `scripts/hpc/` and `paper/`)

- [ ] `scripts/hpc/V3_CHANGES.md` — mirror of `HPC_CHANGES.md` for the v3 changes. Sections: TL;DR, the per-model v3 strategy table (verbatim from the AI's report §2), the 5 code changes (subpackage, drivers, bash, tests, doc), the subfolder convention, the code-change checklist, the pilot protocol, the HPC v3 protocol, the risk assessment.
- [ ] `paper/` — eventual: add a v3 methodology section to `paper.tex` (out of scope for this plan; the Code-mode implementation does not need to touch `paper/`).

---

## 8. HPC v3 protocol (after the local pilot passes)

**Command (3 seeds, all 4 encodings, 10 models, 5×5 × 30 trials × 64 cores):**

```bash
sbatch --export=PDB_ID=6BQN scripts/hpc/hpc_ablation_v3.sh
sbatch --export=PDB_ID=6WTH_6BQN scripts/hpc/hpc_ablation_v3.sh
sbatch --export=PDB_ID=6BQN scripts/hpc/hpc_species_transfer_v3.sh
sbatch --export=PDB_ID=6WTH_6BQN scripts/hpc/hpc_species_transfer_v3.sh
```

**Wall-clock estimate:** ~6-8 h per (PDB_ID, script) on 64 cores. Total: ~24-32 h HPC for the 4 jobs (2 PDB × 2 scripts). The user can scale to 10 seeds if the 3-seed pilot produces a clear signal; 10 seeds × 5 folds × 4 encodings × 10 models × 5×5 × 30 trials ≈ 72 h (matches the v2 HPC budget).

**Output convention (v3):**

- `results/zooimprovement_hpc_v3/ablation/{PDB_ID}/v3_hpc_pilot/`
  - `results.csv`, `hps.csv`, `predictions.csv`, `summary.json`, `log.txt`
- `results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/v3_hpc_pilot/`
  - `results.csv`, `hps.csv`, `predictions.csv`, `summary.json`, `log.txt`
  - per-fold permutation importance if `--save-models` is set

**HPC v3 acceptance criteria (paper-ready):**

- The per-class 3-tuple `(F_LoF, F_NnE, F_GoF)` is reported for every (model, encoding, PDB_ID, seed, fold) cell.
- The macro-F1 + per-class 95 % t-CI is reported.
- LoF F1 ≥ 0.20 for at least 7 of 10 models on the `combined` encoding (the v3 target).
- Macro-F1 is within ±2 pp of the v2 `inverse` macro-F1 on the same `(model, encoding, PDB_ID, seed, fold)` cell (i.e. v3 doesn't tank the majority class).
- For the v3 species-transfer primary (V4/V5), the per-class paired Wilcoxon p-value is reported for each class (the v2 primary readout, kept in v3).

---

## 9. Risk assessment (from the AI's report §5)

| Risk | Likelihood | Mitigation |
|---|---|---|
| v3 path accidentally imports v1/v2 modules and double-balances | Low (subpackage is isolated, linter will catch it) | Unit test `TestV3NoDoubleBalancing`; v3 path is a separate import graph; CI grep for `class_weight.*balanced` in `vep/training/v3/` |
| `BalancedRandomForestClassifier` produces worse F1 than v2's double-balanced RF | Medium (BRFC is a different algorithm) | The local pilot runs both `cost_sensitive` and `brfc` strategies for RF; the user picks the better one for the HPC run |
| `RandomOverSampler` creates duplicates that the inner CV detects as leakage | Low (ROS duplicates, doesn't synthesize) | Unit test `TestV3ResamplingInsideCV`; ROS is documented to be leakage-safe inside imblearn Pipelines |
| `macro_f1` inner objective on unresampled validation produces degenerate HPs (model never predicts minority) | Low (v2 had the same objective, no degeneracy was observed) | Same inner objective as v2; the v3 fix is in the *weighting*, not the objective |
| The v3 subpackage duplicates ~500 lines of v2 code (CV loop, runner, registry) | Certain (this is the trade-off for v1/v2 100% untouched) | Acceptable: the v3 plan explicitly trades code duplication for isolation; a future PR can refactor v1/v2/v3 to share a common base class |
| The local pilot's 5×5 × 30 trials × 10 models × 1 seed × 5 strategies takes longer than 5-8 h on a 16-core laptop | Medium | The user can drop the inner folds to 3 (`--inner-folds 3`) for a 60 % wall-clock reduction; the user can also drop to 3 strategies (`none`, `cost_sensitive`, `ros`) for a 40 % reduction |
| MLPClassifier in sklearn 1.8.0 actually DOES accept `sample_weight`, contradicting the AI's report | Low (worth verifying) | Unit test `TestV3NoDoubleBalancing` will catch it; the v3 path uses `imblearn.pipeline.Pipeline + RandomOverSampler` for MLP regardless, so this is a non-issue |

---

## 10. Open questions (for the user to decide before Code-mode handoff)

1. **Pilot scope:** run all 5 imbalance strategies (`none`, `cost_sensitive`, `ros`, `brfc`, `xgb_inverse`) for the local pilot (~5-8 h laptop), or just 3 (`none`, `cost_sensitive`, `ros` — ~3-5 h laptop)?
2. **`BalancedRandomForestClassifier` vs `RandomForestClassifier(class_weight='balanced')`:** the AI recommends BRFC. Should the v3 `cost_sensitive` strategy also use `class_weight='balanced'` for RF (v2's behaviour, but without the v2 double-balancing bug), or strictly BRFC only?
3. **HP budget for the local pilot:** 30 trials per inner fold (matches the v2 spec) or reduce to 15 trials for a faster pilot? The 30-trial number is in the AI's report as the standard; 15 is a pragmatic local-pilot reduction.
4. **Inner-CV Optuna objective in v3:** keep `macro_f1` (v2 default) or switch to `balanced_accuracy` (the AI's alternative in §4.5)? `macro_f1` is more sensitive to minority-class performance; `balanced_accuracy` is more robust to extreme class imbalance.
5. **HPC v3 seed count:** start with 3 seeds (~6-8 h HPC per PDB) or commit to 10 seeds (~24-32 h HPC per PDB) for the v3 HPC run? The 3-seed pilot is a fast first pass; the 10-seed full run matches v2's statistical power.

These 5 questions do not block the v3 plan; the v3 plan is implementable as written, and the user can override these knobs at CLI time. They are documented here so the user can decide before the Code-mode handoff.

---

## 11. Implementation sequence (Code-mode handoff)

1. Create `vep/training/v3/` subpackage (7.1) — 5 new files, ~600 lines total.
2. Create `scripts/experiments/run_ablation_v3.py` (7.2) — 1 new file, ~400 lines.
3. Create `scripts/experiments/run_comparison_v3.py` (7.2) — 1 new file, ~500 lines.
4. Create `scripts/experiments/compute_feature_importance_perfold_v3.py` (7.2) — 1 new file, ~300 lines.
5. Create `scripts/hpc/hpc_ablation_v3.sh` and `hpc_species_transfer_v3.sh` (7.3) — 2 new files, ~50 lines each.
6. Create unit tests in `scripts/zooimprovement/tests/test_v3.py` (7.4) — 1 new file, ~300 lines.
7. Create `scripts/hpc/V3_CHANGES.md` (7.5) — 1 new file, ~200 lines.
8. Run the local pilot (5) — ~5-8 h laptop.
9. Run the unit tests (6) — < 1 min.
10. Run the HPC v3 pilot (3 seeds) — ~24-32 h HPC.
11. Analyse the v3 results, write the v3 methodology section for the paper.

**Total new lines of code:** ~2,500 lines. **Total v1/v2 lines touched:** 0. The v1 and v2 paths are 100% untouched.
