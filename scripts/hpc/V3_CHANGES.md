# HPC experiment changes for the v3 run (parallel to `HPC_CHANGES.md`)

**Author:** Zoo (planning)
**Date:** 2026-06-16
**Audience:** the developer who will implement the v3 path, and the reviewer who will sanity-check the local pilot before any HPC submission.
**Status:** v1 of the v3 plan; v1 of the v3 implementation is in the same commit.
**Branch:** `v3` (already created; v1 and v2 work stays on `main`).

---

## 1. TL;DR

The v2 `inverse` class-imbalance strategy is **structurally flawed** for 6 of 10 models (double-balancing bug) and **silently non-weighting** for KNN/MLP (silent-drop bug).  The v3 path fixes this by:

1. **Removing the hard-coded `class_weight='balanced'`** from the v3 model configs (it lives in the v2 model registry only).
2. **Using exactly one weighting mechanism per model** (constructor-only for LR/SVM/LightGBM/CatBoost, custom `sample_weight` for XGBoost, `BalancedRandomForestClassifier` for RF, `imblearn.pipeline.Pipeline + RandomOverSampler` for KNN/MLP/GNB).
3. **Resampling strictly inside the CV loop** via `imblearn.pipeline.Pipeline` (so the validation fold is never resampled — no leakage).
4. **Evaluating Optuna on the unresampled validation fold** with `macro_f1` (matches v2; the v3 fix is in the weights, not the objective).
5. **Reporting the per-class 3-tuple** `(F_LoF, F_NnE, F_GoF)` alongside macro-F1 (this is the v2 primary readout — kept).

The v3 path is a **completely separate code path** under `vep/training/v3/` with new drivers `scripts/experiments/run_ablation_v3.py` and `run_comparison_v3.py`.  The v1/v2 paths are 100% untouched.  v3 outputs land in `results/zooimprovement_hpc_v3/`.

**Sequencing:** local pilot first (1 seed × `combined` × 10 models × 5×5 × 30 trials, ~1-2 h on a 16-core laptop) → go/no-go decision on the v3 plan → HPC v3 pilot (3 seeds × `combined` × 10 models × 5×5 × 30 trials × 64 cores, ~6-8 h HPC per (PDB_ID, script)).

---

## 2. The per-model v3 strategy (frozen, from the AI's report §2)

| Model class | v3 Strategy | `imblearn` resampler / classifier | Constructor call | Fit kwargs |
|---|---|---|---|---|
| `logistic_regression` | Cost-Sensitive | None | `LogisticRegression(class_weight='balanced', ...)` | none |
| `svm_rbf` | Cost-Sensitive | None | `SVC(class_weight='balanced', ...)` | none |
| `svm_linear` | Cost-Sensitive | None | `SVC(class_weight='balanced', ...)` | none |
| `random_forest` | Ensemble-Balanced | `BalancedRandomForestClassifier` (imblearn) | `BalancedRandomForestClassifier(...)` | none |
| `lightgbm` | Cost-Sensitive | None | `LGBMClassifier(class_weight='balanced', ...)` | none |
| `knn` | Pipeline Resampling | `RandomOverSampler` in `imblearn.pipeline.Pipeline` | `Pipeline([..., ('oversampler', RandomOverSampler(...)), ('clf', KNeighborsClassifier(...))])` | none |
| `mlp` | Pipeline Resampling | `RandomOverSampler` in `imblearn.pipeline.Pipeline` | `Pipeline([('scaler', RobustScaler()), ('oversampler', RandomOverSampler(...)), ('clf', MLPClassifier(...))])` | none |
| `gaussian_nb` | Pipeline Resampling | `RandomOverSampler` in `imblearn.pipeline.Pipeline` | `Pipeline([('oversampler', RandomOverSampler(...)), ('clf', GaussianNB())])` | none |
| `xgboost` | Pipeline Weighting | None | `xgb.XGBClassifier(...)` (no `class_weight` in constructor) | `sample_weight = 1 / class_freq(training_fold_only)` |
| `catboost` | Cost-Sensitive | None | `CatBoostClassifier(auto_class_weights='Balanced', ...)` | none |

**Critical invariants the v3 path enforces (the v2 bugs):**

- **One weighting mechanism per model** — never both `class_weight` and `sample_weight`.  v2 violated this for 6 of 10 models with a ~7.8x penalty ratio instead of the correct ~2.8x.
- **Frequencies computed on the training fold only** (per-fold in inner CV, per-fold in outer CV).  Never on the full dataset.
- **`macro_f1` inner Optuna objective on the unresampled validation fold** (matches v2; the v3 fix is in the weights, not the objective).
- **Per-class 3-tuple readout** `(F_LoF, F_NnE, F_GoF)` (the v2 primary, kept in v3).

---

## 3. v3 subpackage architecture (v3 keeps v1/v2 untouched)

```
vep/
├── training/
│   ├── v3/                                ← NEW: v3 subpackage (6 files, ~1700 lines)
│   │   ├── __init__.py                    ← re-exports public surface
│   │   ├── sample_weights.py              ← inverse_freq_weights_v3, make_xgb_fit_kwargs_v3
│   │   ├── pipelines.py                   ← get_knn_v3_pipeline, get_mlp_v3_pipeline, get_gnb_v3_pipeline
│   │   ├── model_registry.py              ← AVAILABLE_MODELS_V3, get_model_v3, get_hyperparameter_space_v3
│   │   ├── cross_validation.py            ← nested_cv_v3, species_transfer_cv_v3
│   │   └── runner.py                      ← run_ablation_v3, run_species_transfer_comparison_v3
│   ├── cross_validation.py                ← v1/v2: UNTOUCHED
│   ├── runner.py                          ← v1/v2: UNTOUCHED
│   └── ...
├── models/
│   └── registry.py                        ← v1/v2: UNTOUCHED
└── ...
```

**Public surface of `vep.training.v3`:**

- `AVAILABLE_MODELS_V3: dict[str, ModelConfigV3]` — mirror of v2's `AVAILABLE_MODELS` with per-model v3 strategy fixes.
- `get_model_v3(name, params, random_state, n_jobs, imbalance_strategy)` — returns a fresh estimator (or `imblearn.pipeline.Pipeline`) per the v3 table.
- `get_hyperparameter_space_v3(name, trial, encoding, n_features)` — same HP spaces as v2.
- `inverse_freq_weights_v3(y, normalize_to_mean_one=True)` — same math as v2's `inverse_freq_weights` (in `scripts/zooimprovement/common.py:1115`) but with an explicit per-fold contract.
- `species_transfer_cv_v3(...)` — mirror of v2's `species_transfer_cv` with the per-model v3 strategy applied.
- `nested_cv_v3(...)` — mirror of v2's `nested_cv_xgb` but for the v3 model zoo.
- `run_ablation_v3(...)`, `run_species_transfer_comparison_v3(...)` — mirror of v2's `run_ablation` and `run_species_transfer_comparison`.
- `get_knn_v3_pipeline(seed, n_neighbors, weights, metric)` — the AI's worked code snippet (literal from §3 of the AI report).
- `get_mlp_v3_pipeline(seed, hidden_layer_sizes, activation, alpha, learning_rate_init, batch_size, max_iter, validation_fraction)`.
- `get_gnb_v3_pipeline(seed, var_smoothing)`.

**Reused from v1/v2 (data + encoding only, no v2 logic):**

- `vep/data/loader.py` (`load_mutation_data(source="curated")`)
- `vep/features/noah_original.py` (`CombinedFeatureEncoder` for the `combined` encoding)

---

## 4. The 5 v3 imbalance strategies (CLI enum)

The v3 path exposes a single `--imbalance` CLI flag with 5 valid values; the runner's per-model dispatch is in `vep/training/v3/model_registry.py:V3_STRATEGY_PARTICIPATION`.

| `--imbalance` | LR | SVM-RBF | SVM-Linear | RF | LightGBM | KNN | MLP | GNB | XGBoost | CatBoost |
|---|---|---|---|---|---|---|---|---|---|---|
| `none`           | — | — | — | — | — | — | — | — | — | — |
| `cost_sensitive` | `class_weight='balanced'` | `class_weight='balanced'` | `class_weight='balanced'` | — | `class_weight='balanced'` | — | — | — | — | `auto_class_weights='Balanced'` |
| `ros`            | — | — | — | — | — | `imblearn.Pipeline+ROS` | `imblearn.Pipeline+ROS` | `imblearn.Pipeline+ROS` | — | — |
| `brfc`           | — | — | — | `BalancedRandomForestClassifier` | — | — | — | — | — | — |
| `xgb_inverse`    | — | — | — | — | — | — | — | — | `fit(sample_weight=1/cf)` | — |

The v3 HPC default is `cost_sensitive` (the AI's recommendation).  The local pilot runs all 5 strategies to verify the v3 path produces sane per-class F1 on LoF.

---

## 5. Code-change checklist (in implementation order)

### 5.1 `vep/training/v3/` subpackage (NEW — 6 files)

- [x] `vep/training/v3/__init__.py` — re-exports `AVAILABLE_MODELS_V3`, `get_model_v3`, `get_hyperparameter_space_v3`, `species_transfer_cv_v3`, `run_ablation_v3`, `run_species_transfer_comparison_v3`, `inverse_freq_weights_v3`, `make_xgb_fit_kwargs_v3`, `get_knn_v3_pipeline`, `get_mlp_v3_pipeline`, `get_gnb_v3_pipeline`.  Also exports `V3_VERSION = "v3.0.0"`.
- [x] `vep/training/v3/sample_weights.py` — `inverse_freq_weights_v3(y, normalize_to_mean_one=True, epsilon=1e-12)` with the same math as v2's `inverse_freq_weights` (in `scripts/zooimprovement/common.py:1115-1133`) but with an explicit per-fold contract.  Also exports `make_xgb_fit_kwargs_v3(y)` for the XGBoost fit-kwargs.
- [x] `vep/training/v3/pipelines.py` — `get_knn_v3_pipeline(seed, n_neighbors, weights, metric)` (the AI's literal code snippet), `get_mlp_v3_pipeline(seed, hidden_layer_sizes, activation, alpha, learning_rate_init, batch_size, max_iter, validation_fraction)`, `get_gnb_v3_pipeline(seed, var_smoothing)`.  All three use `imblearn.pipeline.Pipeline` with `RandomOverSampler` placed BEFORE the classifier.
- [x] `vep/training/v3/model_registry.py` — `AVAILABLE_MODELS_V3` dict (10 models, per-model v3 strategy applied), `get_model_v3(name, params, random_state, n_jobs, imbalance_strategy)`, `get_hyperparameter_space_v3(name, trial, encoding, n_features)` (identical to v2's HP spaces), `get_v3_fit_kwargs_fn(name, imbalance_strategy)` (only XGBoost under `xgb_inverse` has a non-None return).  The `V3_STRATEGY_PARTICIPATION` dispatch table encodes the per-model constructor overrides.
- [x] `vep/training/v3/cross_validation.py` — `nested_cv_v3(...)` and `species_transfer_cv_v3(...)`.  Inner CV loop is the same as v2's manual loop (in `vep/training/cross_validation.py:736-842`) but uses the v3 model registry and v3 fit-kwargs dispatch.  The XGBoost label remap (canonical {-1, 0, +1} -> XGB {0, 1, 2}) is local to this module; the remap is *only* applied to XGBoost.
- [x] `vep/training/v3/runner.py` — `run_ablation_v3(...)` and `run_species_transfer_comparison_v3(...)` (mirrors of v2's `run_ablation` and `run_species_transfer_comparison` but using the v3 subpackage).  Output goes to `results/zooimprovement_hpc_v3/...`.

### 5.2 `scripts/experiments/` (3 NEW files)

- [x] `scripts/experiments/run_ablation_v3.py` — new driver.  CLI flags: `--models`, `--encodings` (default: `combined`), `--data-source`, `--outer-folds` (default: 5), `--inner-folds` (default: 3), `--n-trials` (default: 30), `--seeds` (default: `42 43 44`), `--n-jobs` (default: 1), `--output-dir`, `--cv-splitter` (default: `position_ssp`), `--imbalance` (default: `cost_sensitive`), `--optuna-objective` (default: `macro_f1`), `--tag` (default: `v3_default`), `--quick`, `--verbose`.
- [x] `scripts/experiments/run_comparison_v3.py` — new driver.  Same CLI flags as `run_ablation_v3.py` plus `--per-class-report` (default: True), `--no-per-class-report`, `--save-models` (default: False), `--data-sources` (plural).
- [x] `scripts/experiments/compute_feature_importance_perfold_v3.py` — new v3 summary script.  Reads the v3 species-transfer `results.csv` and reports the per-class 3-tuple (ΔF_LoF, ΔF_NnE, ΔF_GoF) and the per-class paired Wilcoxon p-value.  In v3.0.0 this is a *summary* script (no model re-fitting); true `permutation_importance` is deferred to a future v3 release once model persistence is enabled.

### 5.3 `scripts/hpc/` (3 NEW files)

- [x] `scripts/hpc/hpc_ablation_v3.sh` — new bash script.  Mirrors v2's `hpc_ablation_noconflict.sh` with `--imbalance cost_sensitive` (default for the v3 HPC run), `--tag v3_hpc_pilot`, `--seeds "42 43 44"` (3-seed pilot).  The user can scale to 10 seeds by setting `V3_SEEDS="42 43 44 45 46 123 456 789 1011 2024"` via the env var.
- [x] `scripts/hpc/hpc_species_transfer_v3.sh` — new bash script.  Mirrors v2's `hpc_species_transfer_noconflict.sh` with the same v3 defaults.  The post-run `compute_feature_importance_perfold_v3.py` call replaces v2's `compute_feature_importance_perfold.py` (since v3.0.0 doesn't save per-fold models by default).
- [x] `scripts/hpc/V3_CHANGES.md` — this file.  Mirror of v2's `HPC_CHANGES.md` for the v3 changes.

### 5.4 Unit tests (under `scripts/zooimprovement/tests/`)

- [x] `TestV3ModelRegistry` — every v3 model is constructible; no v3 model has BOTH `class_weight='balanced'` AND a `sample_weight` fit kwarg; RF v3 is a `BalancedRandomForestClassifier`; KNN/MLP/GNB v3 are `imblearn.pipeline.Pipeline` instances with a `RandomOverSampler` step.
- [x] `TestV3InnerCV` — for a 1-seed × 1-encoding × 1-fold pilot on a synthetic 3-class dataset, the inner CV produces finite `macro_f1` and a per-class F1 on the minority class ≥ 0.10.
- [x] `TestV3NoDoubleBalancing` — for each v3 model, instantiate the model with the v3 default HPs, fit on a synthetic 3-class dataset, and check that the effective per-class penalty ratio is ≤ 4.0 (the v2 double-balanced ratio is ~7.8; the v3 correct ratio is ~2.8).
- [x] `TestV3ResamplingInsideCV` — fit the KNN v3 pipeline on a synthetic 3-class dataset, check that the post-fit training set has a 1:1:1 class distribution (ROS balances the training fold); separately, check that the validation fold's class distribution is unchanged (no leakage).
- [x] `TestV3OutputCanonicalLabels` — every v3 predictions.csv column is in canonical {-1, 0, 1} space; the v3 label remap is called before save.

### 5.5 Files NOT touched (v1/v2 paths 100% untouched)

- `vep/data/loader.py` (v1 utility, reused by v3)
- `vep/features/noah_original.py` (v1 utility, reused by v3)
- `vep/config.py` (v1 constants, no v3 changes)
- `vep/models/registry.py` (v2 model registry, 100% untouched)
- `vep/training/cross_validation.py` (v1/v2 CV loop, 100% untouched)
- `vep/training/runner.py` (v1/v2 runner, 100% untouched)
- `scripts/experiments/run_ablation.py` (v2 driver, 100% untouched)
- `scripts/experiments/run_comparison.py` (v2 driver, 100% untouched)
- `scripts/experiments/compute_feature_importance_perfold.py` (v2 per-fold importance, 100% untouched)
- `scripts/experiments/compute_feature_importance_posthoc.py` (v2 post-hoc importance, 100% untouched)
- `scripts/zooimprovement/exp01-exp10.py` (ZOOimprovement suite, kept on v2 strategy)
- `scripts/zooimprovement/common.py` (ZOOimprovement shared library, kept on v2 strategy)
- `scripts/hpc/hpc_ablation_noconflict.sh` (v2 HPC ablation, 100% untouched)
- `scripts/hpc/hpc_species_transfer_noconflict.sh` (v2 HPC species-transfer, 100% untouched)
- `paper/` (eventual: add a v3 methodology section to `paper.tex` — out of scope for this plan; the Code-mode implementation does not need to touch `paper/`).

---

## 6. Subfolder convention

### 6.1 v1 vs v2 vs v3

| Aspect | v1 (original) | v2 (HPC 2026-06-14) | v3 (this PR) |
|---|---|---|---|
| Default output | `results/zooimprovement/` | `results/zooimprovement_hpc_v2/` | `results/zooimprovement_hpc_v3/` |
| Class-imbalance strategy | none (unweighted) | `inverse` (double-balanced bug) | per-model (cost_sensitive default) |
| CV splitter | `StratifiedKFold` | `StratifiedGroupKFold` | `StratifiedGroupKFold` (same as v2) |
| Optuna inner objective | `mlogloss` | `macro_f1` | `macro_f1` (same as v2) |
| Species-transfer readout | macro ΔF1 | per-class 3-tuple + macro secondary | per-class 3-tuple + macro secondary (same as v2) |
| Feature importance | post-hoc SHAP | per-fold `permutation_importance` | per-class summary (deferred permutation_importance) |
| v1 outputs | preserved, read-only | not written to | not written to |
| v2 outputs | not read by v1 scripts | fresh, complete | not written to |
| v3 outputs | not read by v1/v2 scripts | not read by v3 scripts | fresh, complete |

The v1 results in `results/zooimprovement/` and the v2 results in `results/zooimprovement_hpc_v2/` are *the gold standard for reproducibility* and must remain untouched.  The v3 run is a *third* parallel set of artefacts, not a replacement for v1 or v2.

---

## 7. Local pilot protocol (1 seed × `combined` × 10 models × 5×5 × 30 trials)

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
    --cv-splitter position_ssp \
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

**Per-strategy budget (5 strategies × 10 models × 5×5 × 30 trials × ~5 s/trial):** ~1-2 h per strategy on a 16-core laptop.  Total pilot wall-clock: **~5-8 h** if all 5 strategies are run sequentially.  If the user wants a faster pilot, run only the 3 most informative strategies (`none`, `cost_sensitive`, `ros`) for a ~3-5 h pilot.

**Pilot acceptance criteria (go/no-go for the HPC v3 run):**

- **Pass:** at least 7 of 10 models produce LoF F1 ≥ 0.20 with their v3 strategy.  Macro-F1 is within ±2 pp of the v2 `inverse` macro-F1 (i.e. the v3 fix doesn't tank the majority class).
- **Inconclusive:** 5-7 of 10 models produce LoF F1 ≥ 0.20.  The user should inspect the per-model summary and decide whether to commit to HPC.
- **Fail:** < 5 of 10 models produce LoF F1 ≥ 0.20, OR any v3 strategy produces macro-F1 ≥ 5 pp lower than the v2 `inverse` baseline.  The v3 plan is not ready for HPC; revise the strategy or extend the pilot.

---

## 8. HPC v3 protocol (after the local pilot passes)

**Command (3 seeds, `combined` encoding, 10 models, 5×5 × 30 trials × 64 cores):**

```bash
sbatch --export=PDB_ID=6BQN scripts/hpc/hpc_ablation_v3.sh
sbatch --export=PDB_ID=6WTH_6BQN scripts/hpc/hpc_ablation_v3.sh
sbatch --export=PDB_ID=6BQN scripts/hpc/hpc_species_transfer_v3.sh
sbatch --export=PDB_ID=6WTH_6BQN scripts/hpc/hpc_species_transfer_v3.sh
```

**Wall-clock estimate:** ~6-8 h per (PDB_ID, script) on 64 cores.  Total: ~24-32 h HPC for the 4 jobs (2 PDB × 2 scripts).  The user can scale to 10 seeds by setting `V3_SEEDS="42 43 44 45 46 123 456 789 1011 2024"`; 10 seeds × 5 folds × 10 models × 5×5 × 30 trials ≈ 72 h (matches the v2 HPC budget).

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
| `BalancedRandomForestClassifier` produces worse F1 than v2's double-balanced RF | Medium (BRFC is a different algorithm) | The local pilot runs both `cost_sensitive` (RF unweighted) and `brfc` (BRFC) strategies for RF; the user picks the better one for the HPC run |
| `RandomOverSampler` creates duplicates that the inner CV detects as leakage | Low (ROS duplicates, doesn't synthesize) | Unit test `TestV3ResamplingInsideCV`; ROS is documented to be leakage-safe inside imblearn Pipelines |
| `macro_f1` inner objective on unresampled validation produces degenerate HPs (model never predicts minority) | Low (v2 had the same objective, no degeneracy was observed) | Same inner objective as v2; the v3 fix is in the *weighting*, not the objective |
| The v3 subpackage duplicates ~1700 lines of v2 code (CV loop, runner, registry) | Certain (this is the trade-off for v1/v2 100% untouched) | Acceptable: the v3 plan explicitly trades code duplication for isolation; a future PR can refactor v1/v2/v3 to share a common base class |
| The local pilot's 5×5 × 30 trials × 10 models × 1 seed × 5 strategies takes longer than 5-8 h on a 16-core laptop | Medium | The user can drop the inner folds to 3 (`--inner-folds 3`) for a 60 % wall-clock reduction; the user can also drop to 3 strategies (`none`, `cost_sensitive`, `ros`) for a 40 % reduction |
| MLPClassifier in sklearn 1.8.0 actually DOES accept `sample_weight`, contradicting the AI's report | Low (worth verifying) | Unit test `TestV3NoDoubleBalancing` will catch it; the v3 path uses `imblearn.pipeline.Pipeline + RandomOverSampler` for MLP regardless, so this is a non-issue |
| The v3.0.0 species-transfer run does NOT save per-fold models by default (limits `compute_feature_importance_perfold_v3.py` to a summary) | Certain (deliberate trade-off) | The v3.0.0 summary script reports the per-class 3-tuple from the v3 results.csv; true `permutation_importance` is deferred to a future v3 release once model persistence is enabled |

---

## 10. Open questions (for the user to decide before Code-mode handoff)

1. **Pilot scope:** run all 5 imbalance strategies (`none`, `cost_sensitive`, `ros`, `brfc`, `xgb_inverse`) for the local pilot (~5-8 h laptop), or just 3 (`none`, `cost_sensitive`, `ros` — ~3-5 h laptop)?
2. **`BalancedRandomForestClassifier` vs `RandomForestClassifier(class_weight='balanced')`:** the AI recommends BRFC.  Should the v3 `cost_sensitive` strategy also use `class_weight='balanced'` for RF (v2's behaviour, but without the v2 double-balancing bug), or strictly BRFC only?
3. **HP budget for the local pilot:** 30 trials per inner fold (matches the v2 spec) or reduce to 15 trials for a faster pilot?
4. **Inner-CV Optuna objective in v3:** keep `macro_f1` (v2 default) or switch to `balanced_accuracy` (the AI's alternative in §4.5)?
5. **HPC v3 seed count:** start with 3 seeds (~6-8 h HPC per PDB) or commit to 10 seeds (~24-32 h HPC per PDB) for the v3 HPC run?

These 5 questions do not block the v3 plan; the v3 plan is implementable as written, and the user can override these knobs at CLI time.

---

## 11. v3.1.0 patch (2026-06-16) — species-transfer group-key plumbing

**Change:** plumb the groups= array from run_species_transfer_comparison_v3 through to species_transfer_cv_v3 so that --cv-splitter position_ssp (and the other group-key strategies position, pmid, full) work for the species-transfer CV.  Before this patch, the species-transfer CV always used plain StratifiedKFold on the human rows (the v3.0.0 default; matches the v2 v-actual per the AI's report §3.5), regardless of the --cv-splitter flag.

**Why:** the v2 E1 finding (XGBoost/combined/curated: +4.68 pp macro-F1 inflation from position-level leakage) applies to the species-transfer CV's outer split too, inflating the absolute F1 numbers (though the V4-vs-V5 paired ΔF1 is approximately unbiased since both conditions share the test set).  For the paper, the user wants **both** the v2 v-actual readout (StratifiedKFold, for v2 vs v3 ΔF1 comparability) and the honest readout (StratifiedGroupKFold(position_ssp), the v3.1.0 fix).

**Where:**
- [vep/training/v3/cross_validation.py:582-597](vep/training/v3/cross_validation.py:582) — added groups: Optional[np.ndarray] = None parameter to species_transfer_cv_v3.
- [vep/training/v3/cross_validation.py:680-683](vep/training/v3/cross_validation.py:680) — when groups is provided, the outer CV uses StratifiedGroupKFold with groups=groups[human_mask]; when groups is None (v3.0.0 default), the outer CV uses plain StratifiedKFold.
- [vep/training/v3/runner.py:531-555](vep/training/v3/runner.py:531) — the runner computes the group key via _select_groups_v3(df, cv_splitter) and passes it to species_transfer_cv_v3.
- [scripts/hpc/hpc_species_transfer_v3.sh:24-29](scripts/hpc/hpc_species_transfer_v3.sh:24) — new V3_CV_SPLITTER env var (default: position_ssp; set to plain for the v2 v-actual readout).
- [scripts/hpc/hpc_species_transfer_v3.sh:54-71](scripts/hpc/hpc_species_transfer_v3.sh:54) — clean up the vestigial double-call from v3.0.0; the bash script now calls run_comparison_v3.py exactly once.
- [environment.yml:30](environment.yml:30) — add - imbalanced-learn to the pip: section (a hard v3 dependency for the ros and brfc strategies).
- [scripts/zooimprovement/tests/test_v3.py:480-540](scripts/zooimprovement/tests/test_v3.py:480) — 2 new unit tests in TestV31SpeciesTransferGroupKey: verify that the v3.1.0 species-transfer CV honors groups= for StratifiedGroupKFold and preserves the groups=None v3.0.0 default.

**Acceptance check:** pytest scripts/zooimprovement/tests/test_v3.py -v --no-cov → 17 passed (15 original + 2 new v3.1.0 tests).  The v3.1.0 species-transfer CV on the real curated 306-row dataset (PDB=6BQN, 3 seeds, 5×5 × 30 trials × 10 models) should produce both:
1. A v2 v-actual readout (V3_CV_SPLITTER=plain): the per-class 3-tuple (ΔF_LoF, ΔF_NnE, ΔF_GoF) and the per-fold ΔF1 (V5 − V4), comparable to the v2 results/zooimprovement_hpc_v2/ numbers.
2. An honest readout (V3_CV_SPLITTER=position_ssp): the per-class 3-tuple on the position-disjoint outer CV; macro-F1 should be ~4-5 pp lower than the v2 v-actual readout (the v2 E1 inflation).

**Risk:** StratifiedGroupKFold may produce slightly unbalanced folds when position groups are small.  The v3 species-transfer CV mitigates this by reporting the per-fold class counts in the results.csv (already implemented in v3.0.0); the user should inspect the per-fold class distribution if a fold has 0 LoF rows.  If folds are too unbalanced, the user can fall back to V3_CV_SPLITTER=plain for that PDB.

---

## 12. v3.1.1 patch (2026-06-16) — CatBoost fork-safety guard

**Change:** add ``_NATIVE_THREAD_MODELS_V3 = {'catboost'}`` to [`vep/training/v3/cross_validation.py`](vep/training/v3/cross_validation.py:1) and force ``study.optimize(n_jobs=1)`` for CatBoost in both ``nested_cv_v3`` and ``species_transfer_cv_v3``.  CatBoost uses its own ``thread_count=-1`` for parallelism (set in the v3 model registry at [`vep/training/v3/model_registry.py`](vep/training/v3/model_registry.py:391)), so it does not lose wall-clock.

**Why:** the v3 path inherited the same Optuna ``n_jobs=64`` from the bash script as the v2 path, but did NOT add the ``_NATIVE_THREAD_MODELS`` guard that the v2 path documents at [`vep/training/cross_validation.py:725-734`](vep/training/cross_validation.py:725).  CatBoost's C++ runtime segfaults when forked by loky/joblib (the multiprocessing backend Optuna uses for ``study.optimize(n_jobs=N)``).  This caused a segfault on the HPC (job 156302, 2026-06-16, exit code 139 = 128 + SIGSEGV) during the CatBoost trial of the v3 ablation run on PDB 6WTH_6BQN.

**Where:**
- [`vep/training/v3/cross_validation.py`](vep/training/v3/cross_validation.py:1) — added ``_NATIVE_THREAD_MODELS_V3 = {'catboost'}`` at module level; added ``optuna_n_jobs = 1 if model_name in _NATIVE_THREAD_MODELS_V3 else n_jobs`` before both ``study.optimize(...)`` calls (in ``nested_cv_v3`` and ``species_transfer_cv_v3``).
- [`scripts/zooimprovement/tests/test_v3.py`](scripts/zooimprovement/tests/test_v3.py:1) — added ``TestV3CatBoostForkSafety`` with 3 tests: (1) CatBoost is in the guard set, (2) the other 9 models are NOT in the guard set, (3) both ``nested_cv_v3`` and ``species_transfer_cv_v3`` reference the guard set and compute ``optuna_n_jobs``.

**Acceptance check:** ``pytest scripts/zooimprovement/tests/test_v3.py -v --no-cov`` → 20 passed (17 original + 3 new v3.1.1 tests).  The failed HPC job (``sbatch --export=PDB_ID=6WTH_6BQN,PSEUDO_RESOLUTION=1,V3_TAG=v3_hpc_ablation scripts/hpc/hpc_ablation_v3.sh``) should now complete without segfault.

**Risk:** CatBoost's HP search is now sequential (one trial at a time) instead of parallel (64 trials in parallel).  For 50 trials × 5 outer folds × 3 seeds × 10 models, the CatBoost wall-clock is roughly 50 × 5 × 3 × ~5 s/trial = ~3750 s = ~1 h per (PDB, script).  This is acceptable because CatBoost uses its own ``thread_count=-1`` for parallelism within each trial (the per-trial wall-clock is ~5 s on 64 cores, vs ~30 s on 1 core).  The other 9 models keep their parallel Optuna HP search (``n_jobs=64``).

---

## 13. v3.1.2 patch (2026-06-18) — model-saving fix

**Change:** add a ``model`` field and a ``model_path`` field to ``V3ConditionFoldResult``; add ``joblib.dump`` calls in ``_train_and_evaluate_condition_v3`` (species transfer) and ``nested_cv_v3`` (ablation); plumb the ``save_models`` flag from the runner down to the CV functions; add ``--save-models`` to the bash scripts; add unit tests.

**Why:** the v3 path inherited the ``save_models`` flag from the v2 path but did NOT add the actual ``joblib.dump`` call. The v3 runner accepted the flag and even created the ``output_dir/models/`` directory, but the fitted per-fold models were never saved. This was a real bug (not a user error) that prevented the v3 species-transfer and ablation runs from being reproducible or from supporting post-hoc permutation importance. The root cause was that the v3 path's ``V3ConditionFoldResult`` dataclass didn't include a ``model`` field, so even if a ``joblib.dump`` call had been added, there was no model to dump.

**Where:**
- [`vep/training/v3/cross_validation.py`](vep/training/v3/cross_validation.py:1) — added ``model`` and ``model_path`` fields to ``V3ConditionFoldResult``; added ``save_models`` and ``model_save_dir`` parameters to ``_train_and_evaluate_condition_v3``, ``nested_cv_v3``, and ``species_transfer_cv_v3``; added ``joblib.dump`` calls in the final-fit blocks of both ``_train_and_evaluate_condition_v3`` and ``nested_cv_v3``.
- [`vep/training/v3/runner.py`](vep/training/v3/runner.py:1) — added ``save_models`` parameter to ``run_ablation_v3`` and ``run_species_transfer_comparison_v3``; added ``model_save_dir`` resolution; plumbed ``save_models`` and ``model_save_dir`` through to the CV functions.
- [`scripts/hpc/hpc_ablation_v3.sh`](scripts/hpc/hpc_ablation_v3.sh:1) and [`scripts/hpc/hpc_species_transfer_v3.sh`](scripts/hpc/hpc_species_transfer_v3.sh:1) — added ``V3_SAVE_MODELS`` env var (default: ``false``) and ``--save-models`` flag.
- [`scripts/zooimprovement/tests/test_v3.py`](scripts/zooimprovement/tests/test_v3.py:1) — added ``TestV312ModelSaving`` with 6 tests: (1) ``V3ConditionFoldResult`` has the new fields, (2-4) the CV functions accept the new parameters, (5) ``save_models=False`` does not save, (6) ``save_models=True`` saves and the model can be loaded back.

**Acceptance check:** ``pytest scripts/zooimprovement/tests/test_v3.py -v --no-cov`` → 26 passed (20 original + 6 new v3.1.2 tests).  Re-running the HPC campaign with ``V3_SAVE_MODELS=true`` will save the fitted per-fold models to ``output_dir/models/`` for both ablation and species-transfer runs.

**Risk:** saving models increases disk usage.  For 10 models × 5 outer folds × 3 seeds × 3 conditions (species transfer) = 450 model files per (PDB, tag).  Each model file is ~1-50 MB depending on the model (LightGBM and XGBoost are the largest).  Total disk usage per (PDB, tag) is ~5-20 GB.  The user can opt out by setting ``V3_SAVE_MODELS=false`` (the default).
