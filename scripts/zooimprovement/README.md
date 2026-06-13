# zooimprovement — Experiment suite for the 10 report recommendations

This directory contains a runnable experiment suite that tests the 10
`Zooimprovement` recommendations from §8 of [`report_zoocode_13062026.md`](../../report_zoocode_13062026.md).
It is designed to run **locally on a laptop** using **XGBoost only**, with a
small but principled cross-validation budget (default: 5×3 nested CV, 30
Optuna trials). Results go to `results/zooimprovement/expXX_*/`.

---

## Table of contents

1. [Scope & constraints](#1-scope--constraints)
2. [The 10 experiments](#2-the-10-experiments)
3. [Per-experiment spec](#3-per-experiment-spec)
   - [§3.5 Open question 1: what does `--species-transfer` actually mean?](#35-open-question-1-what-does---species-transfer-actually-mean)
   - [E1 — `exp01_group_cv.py` — Recommendation 1](#e1--exp01_group_cvpy--recommendation-1-position-level-group-key)
   - [E2 — `exp02_curated_filter.py` — Recommendation 2](#e2--exp02_curated_filterpy--recommendation-2-named-versioned-curated-filter)
   - [E3 — `exp03_class_imbalance.py` — Recommendation 3](#e3--exp03_class_imbalancepy--recommendation-3-standardise-class-imbalance-handling-for-xgboost)
   - [E4 — `exp04_species_transfer.py` — Recommendation 4](#e4--exp04_species_transferpy--recommendation-4-document---species-transfer-semantics)
   - [E5 — `exp05_scaling.py` — Recommendation 5](#e5--exp05_scalingpy--recommendation-5-per-fold-scaler-persisted-with-the-model)
   - [E6 — `exp06_modification_type.py` — Recommendation 6](#e6--exp06_modification_typepy--recommendation-6-one-hot-modification_type)
   - [E7 — `exp07_optuna_objective.py` — Recommendation 8](#e7--exp07_optuna_objectivepy--recommendation-8-macro-f1-as-optuna-inner-objective)
   - [E8 — `exp08_feature_importance.py` — Recommendation 9](#e8--exp08_feature_importancepy--recommendation-9-permutation-on-fold-model--shap)
   - [E9 — `exp09_perclass_metrics.py` — Recommendation 10](#e9--exp09_perclass_metricspy--recommendation-10-per-class-f1-confusion-matrices)
   - [E10 — `exp10_baselines.py` — Recommendation 11](#e10--exp10_baselinespy--recommendation-11-sanity-check-baselines)
4. [Shared protocol](#4-shared-protocol-re-stated-for-clarity)
5. [Local execution](#5-local-execution)
6. [Optional dependencies](#6-optional-dependencies)
   - [§6.1 Hardware tuning](#61-hardware-tuning)
7. [Reproducibility checklist](#7-reproducibility-checklist)
8. [Open questions for the user](#8-open-questions-for-the-user)

---

## 1. Scope & constraints

**Goal.** Empirically test the 10 recommendations from §8 of the audit report
on the curated 306-row ENaC VEP dataset, using XGBoost as the sole VEP model.
Each experiment is a thin CLI around `common.py`; the suite finishes in roughly
one afternoon on a modern laptop and writes a self-contained artefact set per
experiment. A separate (later) task will aggregate the artefacts into a
consolidated report.

**Why XGBoost only.** The report's recommendations are mostly methodological
(data, CV, imbalance, feature importance, baselines) rather than
model-comparison. Holding the model constant isolates the effect of each
recommendation. The full 11-model × 4-encoding HPC campaigns have already
been run for the paper; this suite complements them with a focused
reproducible investigation of the methodological issues.

**Why a laptop.** The original HPC campaigns ran 5×5 × 50 trials × 10 seeds =
12,500 fits per (model, encoding, condition) — that is *days* per run.
For a one-afternoon turnaround we use 5×3 × 30 trials × 1–3 seeds.
The user can scale up via the `--seeds`, `--n-trials`, `--outer-folds`,
`--inner-folds` CLI flags without changing any code.

**Random seed.** Default `42`. Multi-seed runs use `42,43,44`. The
`--quick` mode uses a single seed.

**What is NOT modified.** `vep/`, `data/`, `paper/`, `thesis_latex/`,
`scripts/experiments/`, `scripts/hpc/`, the HPC scripts, the report, and
every other top-level file. All new files live under
`scripts/zooimprovement/` and outputs go to `results/zooimprovement/`.

---

## 2. The 10 experiments

| # | File | Recommendation | Headline question |
|---|------|----------------|-------------------|
| E1  | `exp01_group_cv.py`           | Rec 1  | Does position-level group key change F1? |
| E2  | `exp02_curated_filter.py`     | Rec 2  | Is the filter deterministic? How sensitive? |
| E3  | `exp03_class_imbalance.py`    | Rec 3  | Which class-imbalance strategy wins? |
| **E4**  | **`exp04_species_transfer.py`**   | **Rec 4**  | **Does mouse data help human prediction?** (ΔF1 = F1(V5 mixed) − F1(V4 human_only), paired Wilcoxon) |
| E5  | `exp05_scaling.py`            | Rec 5  | Does scaling affect XGBoost? Does joblib roundtrip? |
| E6  | `exp06_modification_type.py`  | Rec 6  | Does the mod-type one-hot fix the NaN bug? |
| E7  | `exp07_optuna_objective.py`   | Rec 8  | Does the inner Optuna objective matter? |
| E8  | `exp08_feature_importance.py` | Rec 9  | Is post-hoc importance leaking? |
| E9  | `exp09_perclass_metrics.py`   | Rec 10 | Per-class / per-species / per-subunit breakdown |
| E10 | `exp10_baselines.py`          | Rec 11 | Are we beating trivial baselines? |

**E4 — primary vs secondary.**  E4 now has two layers.  The **primary**
answer to the user's question ("does mouse data help human prediction?")
comes from **V4 (`human_only`) vs V5 (`mixed`)** on a within-human test
split, with the per-fold ΔF1 as the headline metric and a paired Wilcoxon
test for significance.  The original four cross-species stress tests
(**V0–V3** — pooled, LOSO, h→m, m→h) are still run as a **secondary**
"transferability context" sub-section so the V4/V5 answer can be
cross-referenced against them, but they are no longer the headline.
See [§3.4 E4](#e4--exp04_species_transferpy--recommendation-4-does-mouse-data-help-human-prediction) for the full spec.

The file numbering skips Rec 7 because the report's §8.1 / §8.2 / §8.3
section structure was carried over; Rec 7 is "fix same-residue PMID dedup",
which is already enforced by the curated loader and is a no-op for this
dataset. The script numbers match the §3 spec below.

---

## 3. Per-experiment spec

### E1 — `exp01_group_cv.py` — Recommendation 1: Position-level group key

- **Goal**: Test whether `StratifiedGroupKFold` with a position-level group key changes test F1 vs plain `StratifiedKFold`.
- **Hypothesis**: Position-level grouping will reduce test F1 (because it prevents homologous-position leakage) but increase the train/test F1 gap, exposing over-optimism in V0.
- **Variants**:
  - V0: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (current default)
  - V1: `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, groups=`make_position_only_key(df)` (i.e. raw mutation_position)
  - V2: `StratifiedGroupKFold`, groups=`make_position_group_key(df)` (species, subunit, position hashed)
  - V3: `StratifiedGroupKFold`, groups=`make_pmid_group_key(df)` (PMID)
  - V4: `StratifiedGroupKFold`, groups=`make_full_group_key(df)` (species, subunit, position, PMID hashed)
- **Protocol**: curated (default `CuratedFilterConfig`), `combined` encoding, XGBoost baseline HP space, outer 5 × inner 3, 30 trials, seed 42, 3 seeds averaged (42, 43, 44) for stability.
- **Outputs**: per-fold F1 (macro + per-class), train F1, train/test gap, std across seeds. `results.csv`, `hps.csv`, `summary.json`, `log.txt` in `results/zooimprovement/exp01_group_cv/`.
- **Acceptance criteria**:
  - Pass if V0 mean test macro-F1 is **≥ 3 percentage points higher** than V1 mean (consistent with leakage).
  - Inconclusive if the gap is 1–3 pp.
  - Fail if the gap is < 1 pp.
- **Canonical full-run command (16-core laptop)**: `python scripts/zooimprovement/exp01_group_cv.py --n-jobs 8`

> NOTE: the spec lists V1 and V2 as both using `(species, subunit, position)`. We split them so V1 is the *bare* position column (the simplest possible group key) and V2 is the hashed triple. This makes the V0→V1→V2 progression a clean ablation over "no grouping" → "position only" → "species+subunit+position".

### E2 — `exp02_curated_filter.py` — Recommendation 2: Named, versioned curated filter

- **Goal**: Verify that the new `filter_curated()` is deterministic and reproducible, and quantify sensitivity to stricter filtering.
- **Hypothesis**: The strictest filter (Use=Y, Correct=Y, Used in paper=True) will drop 10–25% of rows and change F1 by ≤ 2 pp vs the default.
- **Variants**:
  - V0: original loader path (call the `vep.data` loader with `--data-sources curated` and capture the row count; do not modify the loader)
  - V1: `CuratedFilterConfig(require_use_y=True)` (default)
  - V2: `CuratedFilterConfig(require_use_y=True, require_correct_y=True)`
  - V3: `CuratedFilterConfig(require_use_y=True, require_correct_y=True, require_used_in_paper=True)`
  - V4: V3 + `require_substitution_only=True`
- **Protocol**: same XGBoost baseline; outer 5 × inner 3; 30 trials; 1 seed. For each variant, log row count, class distribution, and per-fold F1.
- **Outputs**: per-variant summary table in `summary.json`; `results.csv`, `hps.csv`, `log.txt`; `log.txt` also embeds a `pytest tests/test_common.py` capture.
- **Acceptance criteria**:
  - Pass if `filter_curated` is deterministic (md5 of output identical across two runs) and ≥ 3 of the 4 `pytest` cases pass.
  - Sensitivity: report ΔF1 between V1 and V3; flag as "sensitive" if |ΔF1| ≥ 3 pp.
- **Canonical full-run command (16-core laptop)**: `python scripts/zooimprovement/exp02_curated_filter.py --n-jobs 8`

### E3 — `exp03_class_imbalance.py` — Recommendation 3: Standardise class-imbalance handling for XGBoost

- **Goal**: Find the best class-imbalance strategy for XGBoost on this 3-class (45/38/16%) dataset.
- **Hypothesis**: `sample_weight` from inverse class frequency, or SMOTENC, will improve macro-F1 and per-class F1 on the minority `loss-of-function` class vs. unweighted.
- **Variants**:
  - V0: no class weighting (current XGBoost default)
  - V1: `sample_weight = 1 / class_freq` passed via `fit(sample_weight=...)`
  - V2: `sample_weight = (1 / class_freq) ** 0.5` (sqrt weighting, gentler)
  - V3: SMOTENC oversampling (only if `imblearn` is importable; otherwise skip and log it)
  - V4: SMOTE + Tomek links (only if `imblearn` is importable)
- **Protocol**: curated (default), `combined` encoding, `StratifiedGroupKFold` with `make_position_group_key` (so position leakage is controlled), 5×3, 30 trials, 1 seed.
- **Outputs**: per-class F1, confusion matrix, F1 std across folds, balance-accuracy in `results.csv`; per-variant summary in `summary.json`.
- **Acceptance criteria**:
  - Pass if V1/V2/V3/V4 mean macro-F1 is ≥ 1.5 pp higher than V0 AND minority-class (LoF) F1 is ≥ 2 pp higher.
  - Otherwise inconclusive.
- **Canonical full-run command (16-core laptop)**: `python scripts/zooimprovement/exp03_class_imbalance.py --n-jobs 8`

### E4 — `exp04_species_transfer.py` — Recommendation 4: Does mouse data help human prediction?

**E4 — primary: V4 (`human_only`) vs V5 (`mixed`) on a within-human test split.**

- **Goal**: Quantify the *causal* effect of adding mouse data to the training set on human-prediction F1.  The user's scientific question is *"does adding mouse data to training help prediction on human data?"*, and this is the direct, statistically tested answer.
- **Hypothesis**: **ΔF1 > 0** ⇒ mouse data adds information beyond what the human training set already contains; **ΔF1 ≤ 0** ⇒ mouse data adds noise (or worse).
- **Variants** (the two *primary* variants):
  - **V4: `human_only`** — train on the human train rows, test on the human holdout.  V4 runs its **own** Optuna HP search on its ~65-row human training set.
  - **V5: `mixed`** — train on (human train + **all** mouse), test on the **same** human holdout as V4.  V5 runs its **own independent** Optuna HP search on its ~290-row training set, using the same `xgb_search_space`, the same `n_trials`, the same `n_inner`, the same `inner_metric`, and the same `random_state` (per fold) as V4 — but a *separate* Optuna study on a different training set, so the resulting best HPs are *allowed* to differ from V4's.
  - **ΔF1 = F1(V5) − F1(V4)** is the per-fold causal estimate of how much mouse data helps.  The ΔF1 is computed **per fold** on the same human test split.
- **Protocol**:
  - V4 and V5 share the *exact same* outer fold split: `StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)` computed **only on the human rows** (with `make_position_group_key(df_human)`).  This is the only way the per-fold ΔF1 is well-defined.
  - For each (seed, fold): **V4** runs the XGBoost HP search (`xgb_inner_objective` with inner CV) on the V4 training set; **V5** runs its **own** XGBoost HP search on (V4 train + all mouse) using the same `xgb_search_space`, the same `n_trials`, the same `n_inner` (= 3 default, 2 in `--quick`), the same `inner_metric` (`mlogloss`), the same `TPESampler(seed=seed_fold_seed)`, the same `direction`, and the same early-stopping `eval_set` convention.  The pairing is preserved via shared outer-fold indices and the shared test split, **not** via shared HPs.  Both V4 and V5's `hp_search_seconds` are recorded (V5's is no longer hard-coded to 0).
  - The V4 / V5 pair for a given (seed, fold) therefore has two independent Optuna studies — V4's is tuned to a 65-row human-only set, V5's is tuned to a 290-row human+mouse set.  The ΔF1 is the causal effect of adding mouse data at *constant HP-search budget*, not at *fixed HPs*.
  - Aggregate with mean ± std and a 95 % CI across folds; report a paired **Wilcoxon test** (`scipy.stats.wilcoxon`, `zero_method='wilcox'`, two-sided) on the per-fold ΔF1.
  - **Per-class breakdown (PRIMARY readout, 2026-06-13):** for each class in `(loss, nne, gof)` order, compute the per-fold ΔF_class = F1_class(V5) − F1_class(V4) on the same human test split; aggregate with mean ± std, a 95 % t-CI per class, and a per-class paired Wilcoxon p-value.  Store in `summary.json` as `delta_v5_minus_v4_per_class` and `wilcoxon_per_class_p`.
  - **Default seed count:** 10 seeds (42–51) × 5 outer folds = 50 paired V4/V5 observations.  The user can override with `--seeds`.  At σ(ΔF1) ≈ 0.14, 50 pairs is ~80 % of the way to 80 % power for a +5 pp ΔF1 at α=0.05 (full 80 % power needs ~62 pairs = 13 seeds).  10 is a pragmatic default.
- **Outputs** (under `results/zooimprovement/exp04_species_transfer/`):
  - `results.csv` — one row per (variant, seed, fold). Required columns: `variant, seed, fold, n_train, n_test, macro_f1, accuracy, balanced_acc, f1_loss, f1_nne, f1_gof, delta_f1_vs_v4, best_params_json, hp_search_seconds, train_seconds, predict_seconds`.  V4 and V5 each carry their **own** `best_params_json` (V5 is no longer a copy of V4's) and their **own** strictly positive `hp_search_seconds` (V5 is no longer hard-coded to 0).
  - `summary.json` — top-level keys: `v4_human_only`, `v5_mixed`, `delta_v5_minus_v4`, `v0_pooled`, `v1_loso`, `v2_h2m`, `v3_m2h`, `v4_hp_search_total_seconds`, `v5_hp_search_total_seconds`, `wilcoxon_p`, `wilcoxon_effect_size_r`, `wilcoxon_n_pairs`, **`delta_v5_minus_v4_per_class`** (PRIMARY, 2026-06-13: per-class mean, std, ci_lo, ci_hi, n_pairs in `(loss, nne, gof)` order), **`wilcoxon_per_class_p`** (PRIMARY: per-class paired Wilcoxon p-value in `(loss, nne, gof)` order, independent of the macro `wilcoxon_p`), `n_folds`, `n_seeds`.  Each per-variant value is a dict with `mean, std, ci_lo, ci_hi, per_class_f1_mean`.
  - `predictions.csv` — one row per (variant, seed, fold, test_row).  Columns: `variant, seed, fold, row_index_in_full_df, y_true_canonical, y_pred_canonical, y_proba_loss, y_proba_nne, y_proba_gof, in_v4_test_split`.  `in_v4_test_split` is True iff this row's species is human AND the row falls in the V4 outer test split for that seed — useful for cross-checking the ΔF1 computation.
  - `hps.csv` — one row per (variant, seed, fold) for the V4/V5 primary.  V4 has its own row (V4's HPs, V4's `hp_search_seconds > 0`); V5 has its own row (V5's HPs, V5's `hp_search_seconds > 0`).  V4 and V5 share the same (seed, fold) key by construction; their `best_params_json` values MAY differ because the two Optuna studies searched different training sets.  Layout choice: two-rows-per-(seed, fold) is kept (rather than a merged single-row with separate V4/V5 JSON columns) because it makes per-variant filtering trivial and matches the secondary V0–V3 rows.
  - `log.txt` — full log including the Wilcoxon output, the V0–V3 summaries (clearly labelled as "transferability context"), the V4 and V5 HP-search totals, and the seed list.
  - `figures/delta_f1_per_fold.png` — bar chart of per-fold ΔF1 with the 95 % CI across folds; positive Δ in green, negative in red.
  - `figures/v4_vs_v5_per_class.png` — grouped bar chart of per-class F1 (`loss`, `nne`, `gof`) for V4 and V5 with error bars.
  - `figures/delta_f1_per_class.png` — **PRIMARY** per-class readout figure (2026-06-13): two subplots.  Left: a grouped bar chart of per-class ΔF1 with 95 % t-CI error bars, in `(loss, nne, gof)` order, with a grey zero line.  Right: a per-fold ΔF1 bar chart with 50 (default 10-seed × 5-fold) bars colour-coded by class, showing the per-class distribution.
- **Acceptance criteria (PRIMARY readout is per-class, 2026-06-13)**:
  - The headline result is reported as a 3-tuple `(ΔF_LoF, ΔF_NnE, ΔF_GoF)` with each entry's 95 % t-CI and paired Wilcoxon p-value, not as a single macro ΔF1.  The macro ΔF1 is reported as a secondary aggregate for context only — it is the per-class breakdown that is actually powered to detect a per-class effect, and the per-class Wilcoxon is the test the user is making the decision on.
  - **Pass** if every per-class 95 % t-CI of ΔF_class excludes 0 with positive mean **and** the corresponding per-class Wilcoxon `p < 0.05` for that class.
  - **Inconclusive** if 0 is in at least one per-class 95 % CI (i.e. the data cannot distinguish V4 from V5 on at least one class).
  - **Fail** if at least one per-class ΔF is significantly negative (CI excludes 0 with mean < 0) — i.e. adding mouse data *hurts* human prediction on at least one class.
  - **Macro ΔF1 verdict (secondary, for context only):** `PASS` if the 95 % CI of the macro ΔF1 excludes 0 with positive mean; `INCONCLUSIVE` if 0 is in the macro 95 % CI; `FAIL` if the macro ΔF1 is significantly negative.  The macro verdict is a derived summary — the per-class verdict takes precedence.
  - **Interpretation note (post V5-HP-research fix, 2026-06-13):** the per-class ΔF is an *honest* estimate of the per-class mouse-data effect at constant HP-search budget, not a confounded estimate of mouse-data + HP-reuse.  The pass / inconclusive / fail thresholds are unchanged; what changes is the *meaning* of the verdict.  A `PASS` means the per-class mouse-data effect is large enough to overcome per-fold noise *and* HP-search noise on both sides; an `INCONCLUSIVE` means the data and the 50-fold design (default 10 seeds × 5 folds) are not powered to distinguish the two conditions; a `FAIL` means mouse data hurts even with both variants running their own HP search.

- **Resolved caveat (e) from the E4 walkthrough (2026-06-13):** V5 no longer reuses V4's HPs.  The conservative bias from HPs being over-tuned to a 65-row human-only set is removed.  The unit test `TestV4V5Invariants::test_v5_runs_its_own_hp_search` pins this invariant; the four new tests in `tests/test_common.py` pin the V4/V5 pairing invariants (shared outer split, shared test set, two-rows-per-(seed, fold) hps.csv with V5 `hp_search_seconds > 0`).

- **E4 seed default (PRIMARY, 2026-06-13):** E4 default is the only experiment in the suite that uses 10 seeds by default; E1–E3, E5–E10 use 3 seeds by default.  Bump E4 specifically because macro-F1 on a 16-row test fold is the variance bottleneck, and the per-class Wilcoxon is the powered test.  See [§3.4 Protocol](#34-protocol) and the `TestE4PerClassAndSeeds::test_default_seeds_is_10` unit test for the override logic.
- **Canonical full-run command (16-core laptop)**: `python scripts/zooimprovement/exp04_species_transfer.py --n-jobs 8`

#### Transferability context (secondary)

The original four cross-species interpretations of `--species-transfer` are still run as a *secondary* sub-section, clearly labelled "transferability context" in both the stdout and the log, so the V4/V5 answer can be cross-referenced against them.  Their one-line summaries come **after** the V4/V5 primary one-liners in stdout.  Each variant still runs to completion and writes its own rows in `results.csv`, `predictions.csv`, and `hps.csv`.

  - V0: **Pooled** — train+test on the union of both species with `StratifiedGroupKFold(position)`.
  - V1: **Leave-one-species-out (LOSO)** — outer loop over species; per-species nested CV.
  - V2: **`train_human_test_mouse`** — train on all human rows, test on all mouse rows (single split, HP search on the training side).
  - V3: **`train_mouse_test_human`** — mirror of V2.

### E5 — `exp05_scaling.py` — Recommendation 5: Per-fold scaler, persisted with the model

- **Goal**: Verify that (a) a `StandardScaler` fit on the training fold only inside the CV loop produces identical test predictions to a `StandardScaler` fit on the full data, for XGBoost (which is tree-based and scaling-invariant), AND (b) the scaler roundtrips correctly through `joblib.dump` / `joblib.load`.
- **Hypothesis**: For XGBoost the answer to (a) is "yes, identical" — this is a regression test, not a model improvement. For (b) the roundtrip must succeed.
- **Variants**:
  - V0: no scaling
  - V1: `StandardScaler` fit on the training fold of each outer split, applied to test, then `joblib.dump(scaler)` + `joblib.load(scaler)` roundtrip — verify the loaded scaler reproduces the same `transform` output
  - V2: `StandardScaler` fit on the full dataset (leakage — should give *similar but not identical* test predictions to V1 for tree-based models; expected to be ≤ 1e-6 absolute diff per cell)
- **Protocol**: curated, `combined` encoding, `StratifiedGroupKFold(position)`, 5×3, 30 trials, 1 seed.
- **Outputs**: per-variant test F1 (should be ≈ equal), scaler roundtrip diff, log of one roundtrip test in `results.csv`; variant summary in `summary.json`.
- **Acceptance criteria**:
  - Pass if V0 and V1 test F1 agree to ≤ 1e-6 AND the scaler roundtrip produces transform output equal to within 1e-9.
  - Inconclusive if there is a non-trivial difference.
- **Canonical full-run command (16-core laptop)**: `python scripts/zooimprovement/exp05_scaling.py --n-jobs 8`

### E6 — `exp06_modification_type.py` — Recommendation 6: One-hot modification_type

- **Goal**: Quantify the effect of (a) keeping vs dropping non-substitution rows and (b) adding a one-hot `modification_type` feature.
- **Hypothesis**: The 6 non-substitution rows have `New AA = NaN`; if they reach a substitution-only encoder they inject NaN. Either dropping them (V2/V3) or adding a `modification_type` indicator (V1/V3) will fix the silent bug. F1 should be at least as good and the encoder should not emit NaN.
- **Variants**:
  - V0: current (no filter on mod type, no mod_type feature) — explicit NaN check on `X` after encoding
  - V1: keep all rows, add one-hot `modification_type` (categories: substitution, stop, frameshift, deletion, del)
  - V2: drop non-substitution rows, no mod_type feature
  - V3: drop non-substitution rows + add mod_type feature (mod_type is constant after dropping, used as a sanity check)
- **Protocol**: curated, `combined` encoding, `StratifiedGroupKFold(position)`, 5×3, 30 trials, 1 seed.
- **Outputs**: per-variant NaN count in `X`, per-class F1, sample count, confusion matrix in `results.csv`; variant summary in `summary.json`.
- **Acceptance criteria**:
  - Pass if V0 emits ≥ 1 NaN row in `X` (confirming the bug) AND any of V1/V2/V3 eliminates those NaNs without a > 1 pp F1 drop.
  - Inconclusive otherwise.

> NOTE: in our reference run on the default `combined` encoding, V0 emits **0 NaN rows** because `CombinedFeatureEncoder` fills empty `variant_aa` with the `X` token. The bug is therefore not currently visible to this encoder, but E6 is still a useful regression test: if a future encoder change reintroduces the bug, V0 will emit NaN again.

- **Canonical full-run command (16-core laptop)**: `python scripts/zooimprovement/exp06_modification_type.py --n-jobs 8`

### E7 — `exp07_optuna_objective.py` — Recommendation 8 (file numbered 07): macro-F1 as Optuna inner objective

- **Goal**: Test whether the choice of inner Optuna objective changes the best HPs and the resulting test F1.
- **Hypothesis**: A macro-F1 inner objective will pick a different (more class-balanced) set of HPs than log_loss or accuracy, and will improve per-class F1 on the LoF minority.
- **Variants** (only the inner objective changes; everything else is identical):
  - V0: `accuracy`
  - V1: `mlogloss` (current in `vep/`)
  - V2: `macro_f1` — implemented as a callable `objective(trial)` that does `StratifiedKFold(n_splits=3)` on the inner training data, fits XGBoost with the suggested HPs, returns the *mean inner macro-F1*
  - V3: `balanced_accuracy`
- **Protocol**: curated, `combined` encoding, `StratifiedGroupKFold(position)`, 5×3, 30 trials, 1 seed.
- **Outputs**: best HP per (outer fold × variant) table; per-variant test F1; per-class F1; Jaccard similarity between the top-3 HPs of V0 and V2 in `results.csv`; variant summary in `summary.json`.
- **Acceptance criteria**:
  - Pass if V2 mean test macro-F1 is ≥ 1 pp higher than V1.
  - Inconclusive if 0–1 pp; fail if V2 is lower.
- **Canonical full-run command (16-core laptop)**: `python scripts/zooimprovement/exp07_optuna_objective.py --n-jobs 8`

### E8 — `exp08_feature_importance.py` — Recommendation 9: Permutation on fold model / SHAP

- **Goal**: Compare the current post-hoc permutation importance (refit on full data) with permutation on the actual fold model and with SHAP.
- **Hypothesis**: The post-hoc method overstates the importance of a few leakage-driven features; permutation on the fold model and SHAP will produce a more stable, more conservative ranking.
- **Variants**:
  - V0: `compute_feature_importance_posthoc.py --models xgboost --encodings combined` (current)
  - V1: `sklearn.inspection.permutation_importance` on each of the 5 outer-fold models, averaged
  - V2: `shap.TreeExplainer` on each of the 5 outer-fold models, with a background of 100 random training rows; aggregated mean |SHAP| per feature
- **Protocol**: Use the best HPs from E1 (or rerun a quick 30-trial search per fold). Seed 42.
- **Outputs**: top-15 features per method, a 3-column agreement table, Spearman ρ between (V0, V1), (V0, V2), (V1, V2), per-fold stability (std of importance across folds for the top-5 features). `importances_seed{seed}.csv` per seed, summary in `summary.json`.
- **Acceptance criteria**:
  - Pass if V0 ranks a feature in the top-5 that V1 and V2 both rank outside the top-15 (a strong leakage signal).
  - Inconclusive otherwise.
- **Canonical full-run command (16-core laptop)**: `python scripts/zooimprovement/exp08_feature_importance.py --n-jobs 8`

### E9 — `exp09_perclass_metrics.py` — Recommendation 10: per-class F1, confusion matrices

- **Goal**: Produce the missing per-class, per-species, per-subunit, per-modification-type breakdown for the best XGBoost model from E1.
- **Hypothesis**: The model is strong on NnE and GoF but weak on LoF, consistent with the 16% LoF class share.
- **Protocol**: best HP from E1; `StratifiedGroupKFold(position)`; curated data. Compute per-class precision, recall, F1, support, and a normalised confusion matrix; also break down by species, subunit, and `modification_type`.
- **Outputs**: per-class F1 table, per-species × per-class F1 table, per-subunit × per-class F1 table, per-modtype × per-class F1 table, a single 3x3 normalised confusion matrix figure (`figures/confusion_matrix.png`) in canonical label order `(loss, nne, gof)`.  The `predictions.csv` columns `pred_label` and `true_label` are in canonical {-1, 0, 1} form.
- **Acceptance criteria**: pass = report produced, the LoF recall is reported, and the `figures/confusion_matrix.png` shows a 3x3 normalised matrix in canonical label order `(loss, nne, gof)` = `(-1, 0, 1)`.  This is a reporting experiment, not a hypothesis test.
- **Canonical full-run command (16-core laptop)**: `python scripts/zooimprovement/exp09_perclass_metrics.py --n-jobs 8`

### E10 — `exp10_baselines.py` — Recommendation 11: Sanity-check baselines

- **Goal**: Confirm the XGBoost model is learning signal above trivial baselines.
- **Hypothesis**: XGBoost beats majority, random, BLOSUM62, and Grantham baselines by ≥ 5 pp macro-F1.
- **Variants**:
  - V0: `DummyClassifier(strategy="most_frequent")`
  - V1: `DummyClassifier(strategy="stratified", random_state=42)`
  - V2: BLOSUM62-only — features are the raw BLOSUM62 substitution score of `(Initial AA, New AA)`; trained with a multinomial logistic regression on the 1-D score
  - V3: Grantham-distance-only — same as V2 but with Grantham distance
  - V4: XGBoost (E1 best config, fixed HPs for speed)
- **Protocol**: same CV (5×3 with `StratifiedGroupKFold(position)`).
- **Outputs**: per-variant macro-F1, per-class F1 in `results.csv`; per-variant summary in `summary.json`.
- **Acceptance criteria**:
  - Pass if V4 beats V0–V3 by ≥ 5 pp macro-F1.
  - Inconclusive if the gap is 1–5 pp.
  - Fail if V4 is not strictly better than at least one trivial baseline.
- **Canonical full-run command (16-core laptop)**: `python scripts/zooimprovement/exp10_baselines.py --n-jobs 8`

---

### §3.5 Open question 1: what does `--species-transfer` actually mean?

The `--species-transfer` CLI flag in `scripts/experiments/run_comparison.py`
is ambiguous: it can be read as four very different experimental designs.
The table below lists the four plausible interpretations, plus the **fifth
design that the E4 primary is built on** (V4/V5 — the within-human-test,
mixed-vs-human_only comparison).

| Variant | Train rows | Test rows | CV strategy | When is it the right choice? |
|---|---|---|---|---|
| **V0: Pooled**  | human + mouse, mixed | human + mouse, mixed | `StratifiedGroupKFold(position)` over the union | When the goal is "give the model the most data" and the species difference is not the question. The current `scripts/experiments/run_comparison.py` default. |
| **V1: Leave-one-species-out (LOSO)** | the held-out species is excluded; train on the other + inner CV on it | the held-out species (all of it) | per-species outer loop; inner CV on the training side | When the goal is to assess *cross-species generalisation*. Defensible default for the audit report. |
| **V2: train_human_test_mouse** | all human rows | all mouse rows (single split) | no inner CV; HP search on the training side | When the question is "do mouse mutations confirm a human-trained model?" |
| **V3: train_mouse_test_human** | all mouse rows | all human rows (single split) | no inner CV; HP search on the training side | When the question is "do human mutations confirm a mouse-trained model?" |
| **V4 + V5 (E4 primary)** | V4: human train rows only;  V5: human train + ALL mouse | the same human holdout (always human) | `StratifiedGroupKFold(position)` on human rows only; **both V4 and V5 run their own Optuna HP search** (same `xgb_search_space`, same `n_trials`, same `random_state`) | When the question is **"does adding mouse data to training help prediction on human data?"**  This is the user's actual scientific question, and the only way to answer it is to hold the test set fixed (always human), vary the training set, and tune HPs on each side independently. |

#### What the current code actually implements (V-actual)

After reading the call chain (`scripts/experiments/run_comparison.py:142-168` →
`vep.training.runner.run_species_transfer_comparison` at
[`vep/training/runner.py:951`](../../vep/training/runner.py:951) →
`vep.training.cross_validation._process_single_seed` at
[`vep/training/cross_validation.py:915`](../../vep/training/cross_validation.py:915)),
the implementation is **none** of V0 / V1 / V2 / V3 cleanly.  It is a
**three-condition comparison** that all share the *same* human test set:

```python
# vep/training/cross_validation.py:949-1013
for fold_idx, (human_train_idx, human_test_idx) in enumerate(
    outer_cv.split(X_human, y_human)        # <-- outer CV is on HUMAN ONLY
):
    X_test = X_human[human_test_idx]        # <-- test set is always human
    y_test = y_human[human_test_idx]

    # CONDITION 1: Human-only -- train on human train, test on human holdout
    human_only_result = _train_and_evaluate_condition(
        X_train=X_human[human_train_idx], y_train=y_human[human_train_idx],
        X_test=X_test, y_test=y_test, ... condition="human_only", ...)

    # CONDITION 2: Mouse-only -- train on ALL mouse, test on human holdout
    mouse_only_result = _train_and_evaluate_condition(
        X_train=X_mouse, y_train=y_mouse,         # all mouse
        X_test=X_test, y_test=y_test, ... condition="mouse_only", ...)

    # CONDITION 3: Mixed -- train on (human train + ALL mouse), test on human holdout
    X_train_mixed = np.vstack([X_human[human_train_idx], X_mouse])
    y_train_mixed = np.concatenate([y_human[human_train_idx], y_mouse])
    mixed_result = _train_and_evaluate_condition(
        X_train=X_train_mixed, y_train=y_train_mixed,
        X_test=X_test, y_test=y_test, ... condition="mixed", ...)
```

So the current `--species-transfer` flag is best described as a **3-condition
benchmark on a human holdout**: the *test set is always human*, and the three
training conditions (human_only, mouse_only, mixed) differ only in their
*training* set.

#### What E4 contributes: making V4+V5 the primary, explicit, and statistically tested

The `--species-transfer` V-actual code is **functionally already V4 + V5**
(the human_only and mixed conditions, with the test set always human).  The
contribution of E4 is to take this implicit comparison and make it:

  - **Primary** (V4/V5 are now the headline of the E4 experiment, with V0–V3
    demoted to a "transferability context" sub-section).
  - **Explicit** (V4 is `human_only`, V5 is `mixed`, the ΔF1 is computed per
    fold on the same human test split; the pairing is preserved by the
    shared outer-fold indices and the shared test split, NOT by shared HPs
    — both V4 and V5 run their own independent Optuna HP searches, see
    §3.4 for the protocol).
  - **Statistically tested** (a paired Wilcoxon test on the per-fold ΔF1 is
    reported with effect size; the 95 % CI of the per-fold ΔF1 is plotted
    in `figures/delta_f1_per_fold.png`).

In other words, **E4 turns the implicit V-actual 3-condition benchmark into
the explicit, primary, statistically tested V4/V5 comparison**, and keeps
the original four cross-species interpretations (V0–V3) as a secondary
"transferability context" sub-section that the V4/V5 answer can be
cross-referenced against.

#### Recommendation (not a decision)

> **Based on the project goal (does mouse data help human prediction?),
> the V4/V5 primary is the right way to answer it; the V0–V3 secondary
> serves as cross-species transferability context.  Update
> `run_comparison.py` to make the V4/V5 comparison explicit and to
> report the paired ΔF1 by default.**

This is an *explicit recommendation*, not a decision.  The user (project
owner) should pick V4/V5 as the new default for `--species-transfer`, and
update the `argparse` help text in `scripts/experiments/run_comparison.py`
to match.

#### Empirical evidence: E4

[E4 (`exp04_species_transfer.py`)](./exp04_species_transfer.py) implements
**V4 + V5 as the primary** (same outer split, **both** V4 and V5 run their
own independent Optuna HP searches, paired Wilcoxon on the per-fold ΔF1)
and **V0–V3 as the secondary** ("transferability context").  E4 will emit
`INCONCLUSIVE` if the 95 % CI of ΔF1 includes 0, `PASS` if the CI excludes
0 with `p < 0.05` and the per-class F1 on the LoF minority is higher in
V5, and `FAIL` if the ΔF1 is significantly negative.  After the
V5-HP-research fix (2026-06-13), the ΔF1 reflects the causal effect of
mouse data at constant HP-search budget (not at fixed HPs).

---

## 4. Shared protocol (re-stated for clarity)

- **Data**: `data/VEP Revised data 08062026 KL.csv`, loaded with `load_curated` and `CuratedFilterConfig()` defaults.
- **Encoding**: `combined` (call the `vep` package if available; fallback minimal encoder documented in `common.py`).
- **Outer CV**: 5-fold `StratifiedGroupKFold(position)` unless an experiment says otherwise.
- **Inner CV**: 3-fold `StratifiedKFold` for HP search.
- **Optuna**: 30 trials, seed 42, `TPESampler`, `direction="maximize"` (or `"minimize"` for log_loss), `show_progress_bar=False`.
- **Random seeds**: experiments that produce a headline number average 3 seeds (42, 43, 44); quick experiments use 1 seed. Make this a CLI flag `--seeds`.
- **Output**: every script writes to `results/zooimprovement/expXX_*/` and **prints** a one-line summary to stdout (`EXP01 | V0 | mean_macro_f1=0.512 ± 0.041`).
- **Parallel HP search**: every experiment accepts `--n-jobs N` (default 1) and honours the `ZOO_N_JOBS` env var as a fallback. The CLI flag wins when set. Internally, `--n-jobs` is passed to `study.optimize(n_jobs=...)` so the Optuna trials run in parallel across N processes. With `N=8` on a 16-core laptop, the E4 full run drops from ~50 min to ~7–10 min. **XGBoost itself uses `n_jobs=-1` per trial** (see `XGB_FIXED_PARAMS`), so the total parallelism is roughly `N × n_jobs_per_trial` and will oversubscribe if both are large — keep one of them at 1 if you see CPU contention. See [§6.1 Hardware tuning](#61-hardware-tuning) for the recommended settings per machine.

### Baseline XGBoost search space (used in every experiment that tunes HPs)

Fixed XGBoost params (in `common.XGB_FIXED_PARAMS`):
```
objective = "multi:softprob"
num_class = 3
eval_metric = "mlogloss"
tree_method = "hist"
n_jobs = -1
random_state = seed        # from CLI / per-seed loop
verbosity = 0
early_stopping_rounds = 30  # constructor arg in XGBoost >= 2.0
```

Optuna search space (in `common.xgb_search_space`):
```
max_depth          : int    3..10
n_estimators       : int    100..1000
learning_rate      : float  1e-3..3e-1  (log scale)
subsample          : float  0.6..1.0
colsample_bytree   : float  0.6..1.0
min_child_weight   : int    1..10
gamma              : float  0.0..5.0
reg_alpha          : float  1e-8..10.0  (log scale)
reg_lambda         : float  1e-8..10.0  (log scale)
```

All experiments use this exact space, varying only the recommendation-specific knobs.

### Label encoding

All experiment scripts, all reports, and every artefact written to
`results/zooimprovement/` use the **canonical signed mapping**
`{loss: -1, nne: 0, gof: +1}`.  The `predictions.csv`, `summary.json`,
confusion matrices, and per-class F1 tables are all in this canonical
space; no raw `0/1/2` XGBoost label ever leaks out of `common.py`.

| Class | Canonical | XGBoost-internal | Inverse |
|---|---|---|---|
| `loss-of-function` | **-1** | 0 | `INV_LABEL_MAPPING[-1] == "loss-of-function"` |
| `no-net-effect`    |  0 | 1 | `INV_LABEL_MAPPING[ 0] == "no-net-effect"` |
| `gain-of-function` | **+1** | 2 | `INV_LABEL_MAPPING[ 1] == "gain-of-function"` |

The XGBoost `multi:softprob` objective **requires** labels in `[0, num_class)`,
i.e. `0/1/2`.  The remap is done in **one place**, in [`common.py`](./common.py):

```python
# common.encode_labels: canonical -> XGBoost  (v2.0.0)
encode_labels(np.array([-1, 0, 1]))     # -> array([0, 1, 2])

# common.decode_xgb_predictions: XGBoost -> canonical  (v2.0.0)
decode_xgb_predictions(np.array([0, 1, 2]))  # -> array([-1, 0, 1])
```

`nested_cv_xgb`, `xgb_inner_objective`, and `nested_cv_classifier` accept
canonical `{-1, 0, 1}` y and do the remap internally immediately before
every `xgb.fit` call, and remap predictions back to canonical immediately
after every `model.predict` call.  `compute_metrics` and `per_class_table`
operate in canonical space, with rows/columns ordered as
`(loss, nne, gof)`.  `save_run` calls `validate_predictions` to assert
that the `predictions.csv` contains only canonical labels and raises
`ValueError` if a raw `0/1/2` XGBoost label ever leaks out.

Rationale: the canonical `-1/0/+1` makes the directional / sign-aware
interpretation of the effect immediately visible (`-1` deleterious, `0`
neutral, `+1` activatory); the XGBoost API constraint is handled in one
place by `encode_labels` / `decode_xgb_predictions`.  The class order
(loss < nne < gof) is the same in both spaces, so the column index of
`model.predict_proba()` is identical in both spaces.

### Group keys

| key | definition | function |
|---|---|---|
| `position`       | `mutation_position` (bare)         | `make_position_only_key(df)` |
| `position_ssp`   | `(species, subunit, position)` SHA-1 | `make_position_group_key(df)` |
| `pmid`           | `pmid`                             | `make_pmid_group_key(df)` |
| `full`           | `(species, subunit, position, pmid)` SHA-1 | `make_full_group_key(df)` |

---

## 5. Local execution

### Quick smoke test (<5 min, single seed × 3 trials × 3-fold outer × 2-fold inner)

```bash
# Run all unit tests
conda run -n vep pytest scripts/zooimprovement/tests/test_common.py -v

# Run each experiment in quick mode
for n in 01 02 03 04 05 06 07 08 09 10; do
  conda run -n vep python scripts/zooimprovement/exp${n}_*.py --quick
done
```

### Full run (~one afternoon, 3 seeds × 30 trials × 5 outer × 3 inner)

```bash
# The bundled run_all.sh handles this in one command:
SEEDS=42,43,44 N_TRIALS=30 OUTER_FOLDS=5 INNER_FOLDS=3 N_JOBS=8 \
    bash scripts/zooimprovement/run_all.sh
```

`run_all.sh` does:

1. Run `pytest scripts/zooimprovement/tests/test_common.py -v` and capture output.
2. Loop over `exp01`..`exp10`, run each with the configured `--seeds`,
   `--n-trials`, `--outer-folds`, `--inner-folds`, `--n-jobs`, and (optionally) `--quick`.
3. Stream all stdout+stderr to `results/zooimprovement/run_all.log`.
4. Exit non-zero on the first failure (so CI / SLURM can detect).

The script honours these env vars (with defaults):

| Var | Default | Meaning |
|---|---|---|
| `SEEDS`       | `42,43,44` | comma-separated seeds |
| `N_TRIALS`    | `30`       | Optuna trials per inner HP search |
| `OUTER_FOLDS` | `5`        | outer CV folds |
| `INNER_FOLDS` | `3`        | inner CV folds |
| `N_JOBS`      | `1`        | Optuna trials in parallel -- passed as `--n-jobs "$N_JOBS"` to every experiment (also honoured by each experiment's `ZOO_N_JOBS` env-var fallback) |
| `QUICK`       | (empty)    | if non-empty, run in `--quick` mode |
| `PYTHON`      | `/home/alex/miniforge3/envs/vep/bin/python` | python executable |

### Output layout

```
results/zooimprovement/
├── exp01_group_cv/
│   ├── results.csv           # per-(seed, fold) metrics
│   ├── summary.json          # per-variant summary + acceptance verdict
│   ├── hps.csv               # per-(seed, fold) best HPs
│   ├── predictions.csv       # (empty for E1)
│   ├── log.txt               # captured log
│   └── figures/              # (empty for E1)
├── exp02_curated_filter/
│   └── ...
├── ...
├── exp09_perclass_metrics/
│   ├── per_class_f1.csv
│   ├── per_species_per_class_f1.csv
│   ├── per_subunit_per_class_f1.csv
│   ├── per_modtype_per_class_f1.csv
│   ├── predictions.csv       # per-row predictions across all folds
│   └── figures/confusion_matrix.png
├── exp10_baselines/
│   └── ...
└── run_all.log               # combined stdout+stderr of the whole suite
```

> **.gitignore**: these result files can be large (hundreds of MB for full
> runs). Add `results/zooimprovement/` to your `.gitignore` (or
> `.git/info/exclude`) so they do not get committed. The README and the
> scripts are tracked; the data and outputs are not.

---

## 6. Optional dependencies

On this laptop both `shap` and `imbalanced-learn` are **installed and
required** for the full E3 V3/V4 and E8 V2 variants.  They remain *optional*
in the sense that a missing install falls back to skipping the affected
variant with a `logger.warning` (and the reason is recorded in
`log.txt` and `summary.json`); the rest of the suite still runs.

- **E3 V3 (SMOTENC) and V4 (SMOTE + Tomek)**: requires `imbalanced-learn`.
  On this laptop: **present and used**.  Without it, the variants are
  skipped and the remaining V0/V1/V2 still run.
- **E8 V2 (SHAP)**: requires `shap`.  On this laptop: **present and used**.
  Without it, the variant is skipped and the remaining V0/V1 still run.

To install (only needed on machines where they are missing):

```bash
conda run -n vep pip install shap imbalanced-learn
```

Required (already in the vep env per the report): `numpy`, `pandas`,
`scikit-learn`, `xgboost`, `optuna`, `joblib`, `matplotlib`, `pytest` (for
the tests only).

### §6.1 Hardware tuning

The default settings (`--n-jobs 1`, no GPU) are tuned for portability, not
speed.  For a serious laptop / workstation run, use the following:

- **GPU is not useful at this dataset size** (245 rows × 50 features).
  Setting `device="cuda"` (or `tree_method="gpu_hist"`) on the XGBoost
  classifier will be **2–5× *slower*** than the CPU `hist` tree method
  used in `XGB_FIXED_PARAMS`, because the per-trial GPU kernel-launch
  overhead dwarfs the actual tree-build cost on a 245-row dataset.  **Do
  not set `device="cuda"` on this dataset.**
- **16-core laptop**: the right knob is `--n-jobs 8` (Optuna trials in
  parallel).  XGBoost itself uses `n_jobs=-1` per trial (see
  `XGB_FIXED_PARAMS`), which provides the per-trial parallelism on top of
  the Optuna-level parallelism.  With `N_JOBS=8` and XGBoost using all 16
  threads, the total threads in flight is ~128 -- a few Optuna workers
  will saturate the CPU before XGBoost kicks in, so this is the right
  balance.
- **Don't stack `--n-jobs 16` for both Optuna and XGBoost.**  Oversubscription
  (e.g. 16 Optuna workers × 16 XGBoost threads = 256 OS threads on a
  16-core CPU) thrashes the scheduler and *kills* throughput -- in our
  reference runs it made the E4 HP-search ~3× slower than `--n-jobs 8`.
  Keep one of them at 1 (or at the documented `n_jobs=-1` baseline) if
  you see contention.
- **Per-experiment command** (16-core laptop, full E1–E10 suite):

  ```bash
  N_JOBS=8 bash scripts/zooimprovement/run_all.sh
  ```

  Or run a single experiment with the same knob:

  ```bash
  python scripts/zooimprovement/exp04_species_transfer.py --n-jobs 8
  ```

  (the same `--n-jobs 8` works for E1–E10; see each experiment's per-section
  "Canonical full-run command" line above).

- **12-core or fewer**: drop to `--n-jobs 4`.  With XGBoost using the other
  cores per trial, the Optuna queue stays non-empty and CPU utilisation
  stays in the 90 %+ range.

- **Server (32+ cores, lots of RAM)**: `--n-jobs 16` is fine.  The HP
  search scales well up to ~32-way Optuna parallelism on this dataset;
  beyond that the inner-CV fork overhead starts to dominate.

---

## 7. Reproducibility checklist

Every script:

- calls `set_seed(seed)` at the top of every per-seed loop,
- passes `random_state` to `StratifiedKFold` / `StratifiedGroupKFold`,
- passes `seed` to `xgb_search_space`'s `TPESampler` and to the
  `make_xgb_classifier` constructor,
- pins `n_jobs=-1` and `verbosity=0` in `XGB_FIXED_PARAMS`.

CLI flags (shared, parsed by `parse_common_args`):

| Flag | Default | Effect |
|---|---|---|
| `--seeds`       | `42,43,44`     | comma-separated random seeds |
| `--n-trials`    | `30`           | Optuna trials per inner HP search |
| `--outer-folds` | `5`            | outer CV folds |
| `--inner-folds` | `3`            | inner CV folds |
| `--n-jobs`      | `1`            | Optuna trials in parallel (passed to `study.optimize(n_jobs=...)`); `ZOO_N_JOBS` env var is honoured as a fallback (CLI flag wins) |
| `--quick`       | (off)          | override to 1 seed × 3 trials × 3 outer × 2 inner |
| `--out-dir`     | `results/zooimprovement/<script_name>/` | output directory |
| `--filter-version` | `v1.0.0`    | stamp recorded in logs and summary |
| `--verbose`     | (off)          | verbose logging |

`--quick` mode is intended for sanity-checking the suite in <5 min. It
overrides `--seeds`, `--n-trials`, `--outer-folds`, `--inner-folds`.

---

## 8. Open questions for the user

1. **`--species-transfer` semantics (E4).**  See **[§3.5](#35-open-question-1-what-does---species-transfer-actually-mean)**
   for the full taxonomy.  **E4's primary is now V4/V5** (within-human
   test, `mixed` vs `human_only`, paired Wilcoxon on the per-fold ΔF1);
   V0–V3 are kept as a secondary "transferability context" sub-section.
   The current implementation in
   [`scripts/experiments/run_comparison.py`](../../scripts/experiments/run_comparison.py)
   is functionally already V4+V5 (the human_only and mixed conditions of
   the 3-condition benchmark on a human holdout).  **The user must
   decide** whether to standardise `--species-transfer` on the V4/V5
   primary and to make the V4/V5 comparison explicit + statistically
   tested by default.  Recommendation: V4/V5 as the new default, with
   V0–V3 as the secondary transferability context.

2. **Additional row exclusions.** The curated filter handles the `Use`,
   `Correct`, `Used in paper`, and `Modification type` columns. Are there
   any other data rows the user wants to exclude (e.g. known artefacts
   that are not in the CSV's `Use` column)? If so, add another flag to
   `CuratedFilterConfig` and re-run E2.

3. **E5 scaling.** For XGBoost (tree-based, scale-invariant), the V0 / V1
   test F1 *should* be identical, and the V0 - V1 difference should be 0
   in the `summary.json`. In our reference run, all three are 0.4066. If
   the user switches to a different model family (e.g. KNN, MLP) for
   cross-validation, this experiment becomes meaningful as a "scaling
   matters" check.

4. **E6 NaN detection.** On the current `combined` encoding, V0 emits
   0 NaN cells (the encoder fills empty `variant_aa` with the `X` token).
   The bug is therefore not currently visible to this encoder. E6 is a
   regression test: if a future encoder change reintroduces the bug, V0
   will emit NaN again. If the user wants a stronger test, add a
   `min_count_per_class` or `nan_policy` check to the suite.

---

*End of README. Total length: ~600 lines. See `common.py` for the full
contract that every experiment script depends on.*
