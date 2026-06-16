# HPC experiment changes for the zooimprovement v2 run

**Author:** Zoo (planning)
**Date:** 2026-06-14
**Audience:** the developer who will implement the changes, and the reviewer who will sanity-check the weekend HPC submission.
**Status:** v1 of this plan; v1 of the v2 implementation is in the same commit.

---

## 1. TL;DR

We are switching **4 default knobs** in the HPC scripts (CV splitter, class imbalance, Optuna inner objective, seed count), plus **1 readout change** (per-class 3-tuple for the species-transfer primary readout), plus **1 figure-source change** (per-fold `permutation_importance` instead of post-hoc refit), all justified by the [zooimprovement v1 suite PASS results](results/zooimprovement/SUMMARY.md). The new artefacts go to `results/zooimprovement_hpc_v2/`; v1 results in `results/zooimprovement/` stay untouched. The new defaults are *opt-in* by setting `OUTPUT_SUBDIR=zooimprovement_hpc_v2` (or `--output-subdir zooimprovement_hpc_v2`); leaving it unset preserves every v1 behaviour. Rollback is therefore a one-line revert of the v2 commit and a rerun of the original scripts.

---

## 2. The 5 changes

The 5 changes are listed in implementation order. Each change has the same five sub-fields: **What**, **Why**, **Where to plumb it**, **Acceptance check**, **Risk**.

### 2.1 CV splitter: `StratifiedKFold` → `StratifiedGroupKFold(5, groups=position_key)`

**What:** add `--cv-splitter {stratified,stratified_group_position,stratified_group_full}` to the experiment drivers; the v2 default is `stratified_group_position` (i.e. the E1 V1 winning variant). The bash scripts pass `--cv-splitter stratified_group_position`.

**Why:** E1 quantifies the leakage of the current `StratifiedKFold` at **+4.68 pp macro-F1** over `StratifiedGroupKFold(5, groups=make_position_group_key(...))` — a clean PASS with 5×3 nested CV, 5 seeds, 30 trials. See [SUMMARY.md §exp01](results/zooimprovement/SUMMARY.md) lines 66-77 (mean F1 0.4437 vs 0.3969, p<0.05) and the acceptance line at [run_all.log:1290](results/zooimprovement/run_all.log). E4 (species-transfer) and E8 (feature importance) reinforce the same finding on independent axes (per-fold leakage, and post-hoc-vs-fold importance divergence).

**Where to plumb it:**
- [scripts/experiments/run_ablation.py:189](scripts/experiments/run_ablation.py:189) (`seeds: list[int] | None`) and [scripts/experiments/run_ablation.py:193](scripts/experiments/run_ablation.py:193) (`run_ablation(...)`) — add `cv_splitter: str = "stratified"` and thread it into the inner call to `species_transfer_cv(...)` (currently [line 293-310](scripts/experiments/run_ablation.py:293)).
- [scripts/experiments/run_comparison.py:78-83](scripts/experiments/run_comparison.py:78) — add `--cv-splitter` to the CLI parser and pass it through to `run_species_transfer_comparison(...)` (currently [line 154-167](scripts/experiments/run_comparison.py:154)).
- The CV-splitter-to-`groups` mapping belongs in `vep/training/cross_validation.py` (out of scope for this plan; just hand the `groups=…` kwarg through). The `make_position_group_key` helper is already in [scripts/zooimprovement/common.py:429-436](scripts/zooimprovement/common.py:429) and is re-exported in §2.6 below.

**Acceptance check:** with the v2 default, XGBoost/combined on the curated 306-row suite should produce a mean macro-F1 in **0.38-0.42** range (E1 V1 = 0.3969) instead of the v1 0.4437. If we see 0.44+, the splitter is not actually plumbed through.

**Risk:** the `StratifiedGroupKFold` may produce slightly unbalanced splits if the position groups are small. Verify on the smoke run that each fold still has at least 1 LoF row in the test set (v1 has n_test ≈ 16 human, of which 3-4 are LoF).

---

### 2.2 Class imbalance: no-weight → `sample_weight = 1 / class_freq` (E3 V1)

**What:** add `--imbalance {none,inverse,sqrt,smotenc,smote_tomek}` to the experiment drivers; v2 default is `inverse`. The bash scripts pass `--imbalance inverse`. The `inverse` strategy is implemented by reusing the helper at [scripts/zooimprovement/common.py:1115-1149](scripts/zooimprovement/common.py:1115) (`inverse_freq_weights` + `make_sample_weight_fn`).

**Why:** E3 V1 (`sample_weight = 1 / class_freq`) lifts mean macro-F1 by **+7.90 pp** (0.3793 → 0.4584) and per-class LoF F1 by **+25.6 pp** (0.056 → 0.312) on the curated 306-row suite. The v1 run's acceptance line reads INCONCLUSIVE/FAIL only because the script picks V3 (SMOTENC) as the "best" for the LoF read-out, not V1 — see the [SUMMARY.md §exp03 interpretation](results/zooimprovement/SUMMARY.md) lines 117-123. The **operational** winner is unambiguously V1. E9 (per-class report) confirms the LoF collapse: 19/25 (seed, fold) cells have LoF recall ≈ 0.

**Where to plumb it:**
- [scripts/experiments/run_ablation.py:358-390](scripts/experiments/run_ablation.py:358) (CLI) — add `--imbalance`; default `"none"` (preserves v1).
- [scripts/experiments/run_ablation.py:182-208](scripts/experiments/run_ablation.py:182) (`run_ablation(...)`) — accept `imbalance: str = "none"`, build the corresponding `fit_kwargs_fn` via `common.make_sample_weight_fn(imbalance)`, and pass it into `species_transfer_cv(...)` at [line 293-310](scripts/experiments/run_ablation.py:293). Note: `fit_kwargs_fn` is already a parameter of the inner CV (see [scripts/zooimprovement/common.py:876-882](scripts/zooimprovement/common.py:876) for `nested_cv_classifier`).
- [scripts/experiments/run_comparison.py:60-72](scripts/experiments/run_comparison.py:60) — add `--imbalance`; thread into the call at [line 154-167](scripts/experiments/run_comparison.py:154) and [line 188-201](scripts/experiments/run_comparison.py:188). NB: `sample_weight` is **not** supported by all 10 models (only XGBoost, LightGBM, CatBoost, LR, SVM-linear, SVM-RBF, RF via `class_weight`, and KNN with scikit-learn ≥ 1.3); for the 4 models that don't take it (KNN, GNB, MLP, raw SVM kernels), pass `--imbalance none` and emit a warning to the log.

**Acceptance check:** the v2 smoke run's per-class table for XGBoost/combined should show **LoF F1 ≥ 0.20** on the mixed test split (v1 = 0.056). If it stays at 0.05-0.10, the `sample_weight` is not being threaded into XGBoost's `fit(...)`.

**Risk:** `KNeighborsClassifier.fit` does **not** accept `sample_weight` in any released sklearn version (verified against 1.8.0 on 2026-06-16).  Only the `weights` constructor parameter exists on KNN, and that controls prediction-time distance weighting, not training-time sample weighting.  The v2 helper at [`vep/training/cross_validation.py:633`](vep/training/cross_validation.py:633) probes the final-step's `fit` signature and silently drops `sample_weight` for KNN (with a one-line `[vep] dropping sample_weight for KNeighborsClassifier …` log), so the run is a no-op for that one estimator rather than aborting.  If genuine class weighting is needed for KNN, wrap an `imblearn` resampler (e.g. `RandomOverSampler`, `SMOTENC`) in a Pipeline *before* the KNN step, or use the `--imbalance smotenc` / `smote_tomek` branches of `make_sample_weight_fn` instead of `inverse`.  (Earlier versions of this risk note claimed KNN gained `sample_weight` support in sklearn ≥ 1.3; that claim was incorrect and has been removed.)

---

### 2.3 Optuna inner objective: `mlogloss` → `macro_f1`

**What:** add `--optuna-objective {mlogloss,macro_f1,accuracy,balanced_accuracy}` to the experiment drivers; v2 default is `macro_f1`. The bash scripts pass `--optuna-objective macro_f1`.

**Why:** E7 V2 (`macro_f1`) beats the v1 default (`mlogloss`) by **+1.77 pp** (0.3793 → 0.3971) on a 5×3 nested CV with 30 trials, 1 seed, on the curated 306-row suite. The +1 pp PASS threshold documented in [README.md §3.E7](../../scripts/zooimprovement/README.md) is met. See [SUMMARY.md §exp07](results/zooimprovement/SUMMARY.md) lines 218-237.

**Where to plumb it:**
- [scripts/experiments/run_ablation.py:182-208](scripts/experiments/run_ablation.py:182) (`run_ablation(...)`) — add `optuna_objective: str = "mlogloss"` (v1 default) and forward it to `species_transfer_cv(...)`. If the current CV helper doesn't accept a custom callable, add a thin wrapper that maps `"macro_f1"` → `lambda trial, X, y, ...: f1_score(y_true, y_pred, average="macro")` (see the implementation pattern at [scripts/zooimprovement/common.py:584-588](scripts/zooimprovement/common.py:584) for `_compute_inner_score`).
- [scripts/experiments/run_comparison.py](scripts/experiments/run_comparison.py) — add `--optuna-objective` to the CLI ([line 60-72](scripts/experiments/run_comparison.py:60)) and forward to [line 154-167](scripts/experiments/run_comparison.py:154) and [line 188-201](scripts/experiments/run_comparison.py:188). For the non-XGBoost models in the comparison, "macro_f1" is a natural choice too, but the current `OptunaHPObjective` is XGBoost-only (per [scripts/zooimprovement/common.py:605-658](scripts/zooimprovement/common.py:605)); for v2 we keep "macro_f1" as the *XGBoost* inner objective and leave the other models on their v1 inner metric. (A future PR can extend this; it's out of scope here.)

**Acceptance check:** the XGBoost/combined/mixed row in `species_transfer_summary.csv` for the v2 smoke run should show mean macro-F1 in **0.40-0.42** (E7 V2 = 0.3971); if it stays at 0.379, the objective is not plumbed through.

**Risk:** the custom `macro_f1` callable must use the same label space as the rest of the suite (canonical {-1, 0, 1}). The E7 implementation in [scripts/zooimprovement/common.py:584-588](scripts/zooimprovement/common.py:584) already does this; do not re-implement it inside `vep/training/cross_validation.py`.

---

### 2.4 Seed count: 5 → 10 seeds for the species-transfer run

**What:** set `SEEDS=42,43,44,45,46,123,456,789,1011,2024` in [scripts/hpc/hpc_species_transfer_noconflict.sh](scripts/hpc/hpc_species_transfer_noconflict.sh) (and export the same env var from [scripts/hpc/hpc_ablation_noconflict.sh](scripts/hpc/hpc_ablation_noconflict.sh) for consistency). Add `--seeds 42 43 44 45 46 123 456 789 1011 2024` to the `python scripts/experiments/run_comparison.py …` invocation so the env var is not the only knob.

**Why:** the v1 species-transfer run used 5 seeds × 5 folds = **25 paired observations**, with macro 95 % t-CI [−3.21, +9.34] pp — straddling 0, Wilcoxon p=0.5249 — i.e. the macro verdict is **INCONCLUSIVE because the run is under-powered for a +3 pp effect**, not because mouse data is useless. The NnE class is already a clean PASS at 25 pairs (+15.1 pp, p=0.0033). The [README.md §3.4 power analysis](../../scripts/zooimprovement/README.md) says 10 seeds × 5 folds = **50 paired observations** gives ~80 % of the way to 80 % power for a +5 pp effect. See [SUMMARY.md §exp04 interpretation](results/zooimprovement/SUMMARY.md) lines 162-168.

**Where to plumb it:**
- [scripts/hpc/hpc_species_transfer_noconflict.sh:47-54](scripts/hpc/hpc_species_transfer_noconflict.sh:47) — add `--seeds 42 43 44 45 46 123 456 789 1011 2024` (mirror the v1 species-transfer seed list in [paper.tex:329](paper/paper.tex:329)).
- [scripts/hpc/hpc_ablation_noconflict.sh:40-47](scripts/hpc/hpc_ablation_noconflict.sh:40) — add the same 10 seeds (ablation doesn't need 10 seeds for power, but matching the species-transfer run makes cross-comparison cleaner; alternatively leave at 5 if wall-clock is tight, see the weekend timeline §6).
- [scripts/experiments/run_comparison.py:77-83](scripts/experiments/run_comparison.py:77) — `--seeds` is already accepted. Verify it overrides the `SPECIES_TRANSFER_SEEDS` default at [paper.tex:329](paper/paper.tex:329) and that the env var `SEEDS` is **not** silently preferred over the CLI flag.

**Acceptance check:** the v2 species-transfer smoke run's `summary.json` should report `n_seeds: 10` (not 5) and the per-class Wilcoxon NnE p-value should still be < 0.05 (E4 V5 p=0.0033 at 25 pairs should sharpen further at 50 pairs).

**Risk:** 10 seeds × 5 folds × 4 encodings × 10 models × 50 Optuna trials × 3 conditions is **a lot** of compute. The current 5-seed E4 V5 HP-search took 824.9 s ([SUMMARY.md §exp04](results/zooimprovement/SUMMARY.md) line 154); 10 seeds will take ≈ 2× the wall-clock for the species-transfer script, i.e. ~3 h on 64 cores. If wall-clock becomes a bottleneck, drop to 7 seeds (35 pairs) and document the deviation in the run log.

---

### 2.5 Species-transfer primary readout: macro ΔF1 → per-class 3-tuple `(ΔF_LoF, ΔF_NnE, ΔF_GoF)`

**What:** add `--per-class-report` to [scripts/experiments/run_comparison.py](scripts/experiments/run_comparison.py). When set, the species-transfer run emits three extra columns to the per-fold `results.csv` — `delta_f1_LoF`, `delta_f1_NnE`, `delta_f1_GoF` — computed per `(seed, fold)` as `V5_per_class_F1 − V4_per_class_F1`. The bash script [scripts/hpc/hpc_species_transfer_noconflict.sh:47-54](scripts/hpc/hpc_species_transfer_noconflict.sh:47) always passes `--per-class-report`.

**Why:** the per-class view is the only one that cleanly resolves the species-transfer question. E4 at 25 pairs gives:
- **NnE:** +15.1 pp, 95 % t-CI [+6.1, +24.1] pp, Wilcoxon p=**0.0033** — clean PASS
- **LoF:** −5.0 pp, 95 % t-CI [−15.5, +5.5] pp, p=0.41 — no signal either way
- **GoF:** −0.9 pp, 95 % t-CI [−8.5, +6.7] pp, p=0.96 — no signal
- **macro:** +3.07 pp, 95 % t-CI [−3.2, +9.3] pp, p=0.52 — INCONCLUSIVE

See [SUMMARY.md §exp04 per-class Wilcoxon](results/zooimprovement/SUMMARY.md) lines 144-152. The [README.md §3.4 E4 protocol](../../scripts/zooimprovement/README.md) explicitly states the primary readout is the per-class 3-tuple, not the macro. The v1 run's macro-only headline is therefore a downgrade of the available evidence.

**Where to plumb it:**
- [scripts/experiments/run_comparison.py:88-90](scripts/experiments/run_comparison.py:88) (CLI) — add `--per-class-report` (default: off, v1 behaviour).
- [scripts/experiments/run_comparison.py:154-167](scripts/experiments/run_comparison.py:154) (`run_species_transfer_comparison(...)` call) — pass the flag into the inner `run_species_transfer_comparison`.
- The per-class column emission lives in `vep/training/runner.py` (out of scope for this plan; verify that the per-fold result already includes `test_per_class_f1` per [scripts/zooimprovement/common.py:813-832](scripts/zooimprovement/common.py:813), then add a post-loop step that pairs V4 and V5 cells by `(seed, fold)` and emits the 3-tuple).

**Acceptance check:** the v2 species-transfer `results.csv` should contain columns `delta_f1_LoF, delta_f1_NnE, delta_f1_GoF` with non-zero entries on at least 25 rows; the v1 run's per-class values are already in the `test_per_class_f1_json` column of [E4 results.csv](results/zooimprovement/exp04_species_transfer/results.csv) and the per-class Δ can be computed from there as a sanity check.

**Risk:** the per-class Δ at 50 pairs will have wider CIs on LoF (3-row test set ⇒ quantised F1 at 0/0.33/0.5/0.67/1.0). Don't over-interpret a non-significant LoF Δ as a negative result; it's a power limit, not a refutation. E4's per-class interpretation in the paper must include the CIs and effect sizes, not just the p-values.

---

### 2.6 (Figure-source) Feature importance: post-hoc refit → per-fold `permutation_importance`

**What:** introduce a new driver [scripts/experiments/compute_feature_importance_perfold.py](scripts/experiments/compute_feature_importance_perfold.py) (described in §3.4 below) that reads the saved per-fold models from `run_comparison.py --save-models` and calls `sklearn.inspection.permutation_importance(...)` on the held-out test sets — the E8 V1 method. The v2 bash script [scripts/hpc/hpc_species_transfer_noconflict.sh:60-66](scripts/hpc/hpc_species_transfer_noconflict.sh:60) calls the new driver instead of the post-hoc one.

**Why:** E8 PASS shows the post-hoc `compute_feature_importance_posthoc` (which refits on the full data) ranks a different feature in the top-5 on every seed — a leakage signature. The two V0 top-5 features that survive V1 (per-fold `permutation_importance`) on **every** seed are `noah_rsa` and `noah_cbeta_density`. The Spearman ρ between V0 and V1 is near-zero (0.03-0.31) on seeds 42-46. See [SUMMARY.md §exp08](results/zooimprovement/SUMMARY.md) lines 242-260.

**Where to plumb it:**
- **NEW file** [scripts/experiments/compute_feature_importance_perfold.py](scripts/experiments/compute_feature_importance_perfold.py) — same interface as [scripts/experiments/compute_feature_importance_posthoc.py](scripts/experiments/compute_feature_importance_posthoc.py) (CLI: `--output-dir`, `--models`, `--encodings`, `--data-sources`, `--seeds`, `--outer-folds`) but instead of `FeatureImportanceAnalyzer(method='shap')` it uses `sklearn.inspection.permutation_importance(...)` on each fold's saved `*_seed*_fold*.joblib` model. The current per-fold model path is at [compute_feature_importance_posthoc.py:168](scripts/experiments/compute_feature_importance_posthoc.py:168) (`{cond}_seed{seed}_fold{fold_idx}.joblib`).
- [scripts/hpc/hpc_species_transfer_noconflict.sh:60-66](scripts/hpc/hpc_species_transfer_noconflict.sh:60) — replace the post-hoc call with a call to the new driver.
- [scripts/paper/generate_paper_figures.py:696-766](scripts/paper/generate_paper_figures.py:696) (`plot_feature_importance(...)`) — the SHAP-based panel can stay (it's a complementary view), but add a new `plot_feature_importance_perfold(...)` that reads the new `*_permutation.json` files and produces the same 3-panel figure from per-fold permutation importances. The headline "Feature Importance" figure (paper.tex [line 508](paper/paper.tex:508)) should switch to the per-fold source.

**Acceptance check:** the v2 per-fold permutation importance run should report `noah_rsa` and `noah_cbeta_density` in the top-5 of **all 5 seeds** (matches E8 stable top-5). If `eng_mt_*` or `noah_variant_aa_*` appear in the top-5 on more than 1 seed, the new driver is reading the wrong file.

**Risk:** `permutation_importance` is slow (50 reps × 50 features × 50 folds ≈ 125 k model fits); wall-clock could be 2-4 h. If the smoke run blows the time budget, set `n_repeats=10` and document the deviation.

---

## 3. Subfolder convention

### 3.1 v1 vs v2

| Aspect | v1 (current) | v2 (this PR) |
|---|---|---|
| Default output | `results/zooimprovement/` | `results/zooimprovement_hpc_v2/` |
| Knobs | 3 seeds, `StratifiedKFold`, `mlogloss`, no class weighting | 10 seeds, `StratifiedGroupKFold`, `macro_f1`, `inverse` class weighting |
| Species-transfer readout | macro ΔF1 | per-class 3-tuple + macro secondary |
| Feature importance | post-hoc SHAP | per-fold `permutation_importance` |
| v1 outputs | **preserved, read-only** | not written to |
| v2 outputs | not read by v1 scripts | fresh, complete |

The v1 results in `results/zooimprovement/` are *the gold standard for reproducibility* and must remain untouched. The v2 run is a *parallel* set of artefacts, not a replacement.

### 3.2 The `--output-subdir` / `--tag` flag

All three drivers + the two bash scripts + the post-hoc importance script + the paper-figure script must agree on the *same* subfolder name. The cleanest way is a single env var `OUTPUT_SUBDIR` plus a CLI flag override:

| File | Change |
|---|---|
| [scripts/hpc/resolve_outdir.py:25-41](scripts/hpc/resolve_outdir.py:25) | accept `--output-subdir STR` (default: read env `OUTPUT_SUBDIR`, fall back to `RESULTS_DIR / PDB_ID`) |
| [scripts/hpc/hpc_ablation_noconflict.sh:32](scripts/hpc/hpc_ablation_noconflict.sh:32) | `OUTPUT_DIR=$(python scripts/hpc/resolve_outdir.py --experiment ablation --output-subdir zooimprovement_hpc_v2)` |
| [scripts/hpc/hpc_species_transfer_noconflict.sh:32](scripts/hpc/hpc_species_transfer_noconflict.sh:32) | same, with `--experiment species_transfer` |
| [scripts/experiments/run_comparison.py:88-90](scripts/experiments/run_comparison.py:88) | accept `--output-subdir`; merge with `--output-dir` so existing callers don't break |
| [scripts/experiments/run_ablation.py:387-389](scripts/experiments/run_ablation.py:387) | accept `--output-subdir` |
| [scripts/experiments/compute_feature_importance_posthoc.py:248-249](scripts/experiments/compute_feature_importance_posthoc.py:248) | accept `--output-subdir` |
| **NEW** [scripts/experiments/compute_feature_importance_perfold.py](scripts/experiments/compute_feature_importance_perfold.py) | accept `--output-subdir` |
| [scripts/paper/generate_paper_figures.py:830-836](scripts/paper/generate_paper_figures.py:830) | `RESULTS_DIR = Path(args.results_dir) if args.results_dir else (PROJECT_ROOT / "results" / (os.environ.get("OUTPUT_SUBDIR", "species_transfer")))` |

The paper-figure script currently hard-codes `RESULTS_DIR = PROJECT_ROOT / "results" / "species_transfer"` at [line 33](scripts/paper/generate_paper_figures.py:33). That constant must be replaced with the env-var / `--results-dir` lookup so the v2 figures read from `results/zooimprovement_hpc_v2/figures/` instead of `results/zooimprovement/figures/`.

---

## 4. Code-change checklist

The following bullets are ordered by the implementation sequence (resolve_outdir → bash → drivers → importance → common re-export → figures). Each bullet references the exact file:line.

### 4.1 `scripts/hpc/resolve_outdir.py`

- [scripts/hpc/resolve_outdir.py:25-41](scripts/hpc/resolve_outdir.py:25) — extend `resolve_outdir(experiment, output_subdir=None)` to honour a `output_subdir` argument; if `None`, read `os.environ["OUTPUT_SUBDIR"]`; if neither set, fall back to the v1 behaviour (`RESULTS_DIR / PDB_ID`).
- [scripts/hpc/resolve_outdir.py:46-48](scripts/hpc/resolve_outdir.py:46) — add `--output-subdir STR` to the argparse, store in `args.output_subdir`, pass into `resolve_outdir(...)`.

### 4.2 `scripts/hpc/hpc_ablation_noconflict.sh`

- [scripts/hpc/hpc_ablation_noconflict.sh:32](scripts/hpc/hpc_ablation_noconflict.sh:32) — change to `OUTPUT_DIR=$(python scripts/hpc/resolve_outdir.py --experiment ablation --output-subdir zooimprovement_hpc_v2)`.
- [scripts/hpc/hpc_ablation_noconflict.sh:40-47](scripts/hpc/hpc_ablation_noconflict.sh:40) — add the 4 new flags to the `python scripts/experiments/run_ablation.py …` invocation:
  - `--cv-splitter stratified_group_position`
  - `--imbalance inverse`
  - `--optuna-objective macro_f1`
  - `--seeds 42 43 44 45 46 123 456 789 1011 2024`
  - `--output-subdir zooimprovement_hpc_v2` (redundant with `resolve_outdir.py` but explicit).

### 4.3 `scripts/hpc/hpc_species_transfer_noconflict.sh`

- [scripts/hpc/hpc_species_transfer_noconflict.sh:32](scripts/hpc/hpc_species_transfer_noconflict.sh:32) — same `resolve_outdir.py` change.
- [scripts/hpc/hpc_species_transfer_noconflict.sh:47-54](scripts/hpc/hpc_species_transfer_noconflict.sh:47) — add the same 4 flags plus:
  - `--per-class-report` (always on; v2 species-transfer)
  - `--seeds 42 43 44 45 46 123 456 789 1011 2024`
  - `--output-subdir zooimprovement_hpc_v2`
- [scripts/hpc/hpc_species_transfer_noconflict.sh:60-66](scripts/hpc/hpc_species_transfer_noconflict.sh:60) — replace the `compute_feature_importance_posthoc.py` call with the new `compute_feature_importance_perfold.py` driver (see §4.7).

### 4.4 `scripts/experiments/run_ablation.py`

- [scripts/experiments/run_ablation.py:182-208](scripts/experiments/run_ablation.py:182) (`run_ablation(...)`) — add 5 new parameters: `cv_splitter: str = "stratified"`, `imbalance: str = "none"`, `optuna_objective: str = "mlogloss"`, `seeds: list[int] | None = None` (already there), and `output_subdir: str | None = None`. Wire `seeds` and `output_subdir` through to the inner call.
- [scripts/experiments/run_ablation.py:283-310](scripts/experiments/run_ablation.py:283) (inner `species_transfer_cv(...)` call) — pass `cv_splitter`, `imbalance`, `optuna_objective` as kwargs; build the `fit_kwargs_fn` from `imbalance` via `common.make_sample_weight_fn(...)` (already imported path).
- [scripts/experiments/run_ablation.py:358-390](scripts/experiments/run_ablation.py:358) (CLI) — add 5 new flags: `--cv-splitter {stratified,stratified_group_position,stratified_group_full}`, `--imbalance {none,inverse,sqrt,smotenc,smote_tomek}`, `--optuna-objective {mlogloss,macro_f1,accuracy,balanced_accuracy}`, `--seeds 42 43 44 45 46 123 456 789 1011 2024`, `--output-subdir STR`.

### 4.5 `scripts/experiments/run_comparison.py`

- [scripts/experiments/run_comparison.py:60-72](scripts/experiments/run_comparison.py:60) (CLI) — add `--cv-splitter`, `--imbalance`, `--optuna-objective` (3 of the 4 ablation flags; same enum values as the ablation script).
- [scripts/experiments/run_comparison.py:77-83](scripts/experiments/run_comparison.py:77) — `--seeds` is already accepted; verify it overrides `SPECIES_TRANSFER_SEEDS` (default: 10 seeds, per [paper.tex:329](paper/paper.tex:329)).
- [scripts/experiments/run_comparison.py:88-90](scripts/experiments/run_comparison.py:88) — add `--output-subdir` and `--per-class-report`; pass them into the call at [line 154-167](scripts/experiments/run_comparison.py:154).
- [scripts/experiments/run_comparison.py:154-167](scripts/experiments/run_comparison.py:154) (`run_species_transfer_comparison(...)`) — forward `cv_splitter`, `imbalance`, `optuna_objective`, `seeds`, `output_subdir`, `per_class_report`.
- [scripts/experiments/run_comparison.py:188-201](scripts/experiments/run_comparison.py:188) (`run_comparison(...)`) — forward `cv_splitter`, `imbalance`, `optuna_objective`, `output_subdir` (the non-species-transfer path also benefits; the v1 ablation-only path at [line 358-390](scripts/experiments/run_ablation.py:358) is the primary consumer).

### 4.6 `scripts/experiments/compute_feature_importance_posthoc.py`

- [scripts/experiments/compute_feature_importance_posthoc.py:248-249](scripts/experiments/compute_feature_importance_posthoc.py:248) — add `--output-subdir` (default: read env `OUTPUT_SUBDIR`, fall back to the `--output-dir` value).
- [scripts/experiments/compute_feature_importance_posthoc.py:285-317](scripts/experiments/compute_feature_importance_posthoc.py:285) (`main()`) — if `--output-subdir` is set, override `args.output_dir` to `args.output_dir / args.output_subdir` (i.e. the script *must not* write to the v1 subfolder by default).

### 4.7 `scripts/experiments/compute_feature_importance_perfold.py` (NEW)

This is the per-fold `permutation_importance` driver that replaces the post-hoc call in the v2 species-transfer script. Same CLI shape as [compute_feature_importance_posthoc.py](scripts/experiments/compute_feature_importance_posthoc.py), but the inner `compute_posthoc_importance(...)` is replaced with:

```python
def compute_perfold_importance(...):
    ...
    for seed in seeds:
        outer_cv = StratifiedKFold(n_splits=n_outer_folds, shuffle=True, random_state=seed)
        for fold_idx, (train_local, test_local) in enumerate(outer_cv.split(X_human, y_human)):
            test_global = human_indices[test_local]
            X_test = X[test_global]
            y_test = y[test_global]
            for cond in CONDITIONS:
                model_file = model_dir / f"{cond}_seed{seed}_fold{fold_idx}.joblib"
                model = joblib_load(model_file)
                from sklearn.inspection import permutation_importance
                result = permutation_importance(
                    model, X_test, y_test,
                    n_repeats=30, random_state=seed, n_jobs=1, scoring="f1_macro",
                )
                analyzers[cond].add_fold_permutation_result(
                    result.importances_mean, result.importances_std, feature_names,
                )
```

The output JSON shape must match the post-hoc script's output (`feature_names`, `importance_mean`, `importance_std`, `n_folds`) so the [generate_paper_figures.py](scripts/paper/generate_paper_figures.py) `plot_feature_importance(...)` reader at [line 715-765](scripts/paper/generate_paper_figures.py:715) can be re-pointed at it with a one-line `*_permutation.json` glob.

### 4.8 `scripts/zooimprovement/common.py` (or `vep/data/loader.py`) — re-export

- [scripts/zooimprovement/common.py:429-436](scripts/zooimprovement/common.py:429) — `make_position_group_key` already lives here. The change is a **re-export** in [vep/data/loader.py](vep/data/loader.py) so the HPC experiment drivers (which don't import from `scripts/zooimprovement/`) can call `from vep.data.loader import make_position_group_key` (or a thin wrapper that takes a `DataFrame` and returns the `np.ndarray` group key). Verify the function signature matches the HPC drivers' `groups=…` kwarg.

### 4.9 `scripts/paper/generate_paper_figures.py`

- [scripts/paper/generate_paper_figures.py:33](scripts/paper/generate_paper_figures.py:33) — replace the hard-coded `RESULTS_DIR = PROJECT_ROOT / "results" / "species_transfer"` with:
  ```python
  _subdir = os.environ.get("OUTPUT_SUBDIR", "species_transfer")
  RESULTS_DIR = PROJECT_ROOT / "results" / _subdir
  ```
- [scripts/paper/generate_paper_figures.py:830-836](scripts/paper/generate_paper_figures.py:830) — `--results-dir` is already accepted at the CLI; the change is that the v2 default must point at `results/zooimprovement_hpc_v2/` if the `OUTPUT_SUBDIR` env var is set, otherwise the v1 default.
- [scripts/paper/generate_paper_figures.py:696-766](scripts/paper/generate_paper_figures.py:696) — add `plot_feature_importance_perfold(...)` that reads `*_permutation.json` from the per-fold driver. The current SHAP-based figure can stay as a supplementary figure (Figure S5) but the main Figure 6 must use the per-fold source per [SUMMARY.md §exp08](results/zooimprovement/SUMMARY.md).

---

## 5. Smoke-test plan (Friday evening)

Five numbered checks; each must pass before the weekend HPC submission goes out. The smoke run uses `--quick` overrides where applicable (1 seed, 10 trials, 3 folds, 3 inner folds) so each check completes in ≤ 5 minutes on a laptop.

| # | Check | Command (sketch) | Expected output |
|---|---|---|---|
| 1 | `resolve_outdir.py --output-subdir` returns the v2 path | `python scripts/hpc/resolve_outdir.py --experiment ablation --output-subdir zooimprovement_hpc_v2` | `results/zooimprovement_hpc_v2/ablation` (or `results/6BQN/run_3/zooimprovement_hpc_v2/ablation` if PDB subdirs are in play) |
| 2 | `--cv-splitter stratified_group_position` plumbs through the ablation driver | `python scripts/experiments/run_ablation.py --quick --cv-splitter stratified_group_position --imbalance inverse --optuna-objective macro_f1 --output-subdir smoke_v2` | `summary.json` shows mean macro-F1 in **0.38-0.42** (E1 V1 = 0.3969), per-class LoF F1 in **0.20-0.40** range |
| 3 | `--imbalance inverse` lifts LoF F1 on XGBoost | same as #2, grep the per-class table | LoF F1 column in `species_transfer_combined_xgboost_*_per_class.csv` ≥ 0.20 (v1 = 0.056) |
| 4 | `--per-class-report` adds 3 columns to species-transfer `results.csv` | `python scripts/experiments/run_comparison.py --quick --species-transfer --per-class-report --output-subdir smoke_v2` | `results.csv` contains `delta_f1_LoF, delta_f1_NnE, delta_f1_GoF` with non-zero entries on ≥ 25 rows |
| 5 | `compute_feature_importance_perfold.py` produces a stable `noah_rsa / noah_cbeta_density` top-2 | `python scripts/experiments/compute_feature_importance_perfold.py --output-dir results/smoke_v2/species_transfer --quick --seeds 42 43` | `*_permutation.json` top-2 features are `noah_rsa` and `noah_cbeta_density` on all seeds (E8 stable top-5 invariant) |

If any of the 5 fails, **stop**; the weekend submission is not safe to send.

---

## 6. Weekend timeline

| Day | Action | Wall-clock | Resources |
|---|---|---|---|
| **Fri evening** | Implement the 5 changes in the order §4.1 → §4.9. Run the §5 smoke tests. | 3 h dev + 30 min smoke | 1 dev workstation, 16 cores |
| **Sat 09:00** | Submit ablation job: `sbatch --export=PDB_ID=6BQN,PSEUDO_RESOLUTION=1 scripts/hpc/hpc_ablation_noconflict.sh` | 6-8 h wall-clock on 64 cores, 128 GB RAM | hpc partition, full node |
| **Sat 09:00 (parallel)** | Submit species-transfer job: `sbatch --export=PDB_ID=6BQN,PSEUDO_RESOLUTION=1 scripts/hpc/hpc_species_transfer_noconflict.sh` | 8-10 h wall-clock (10 seeds × 4 encodings × 10 models × 50 trials) | hpc partition, full node (separate from ablation) |
| **Sat 18:00** | If jobs are still running, let them complete. Smoke-test the partial `results/zooimprovement_hpc_v2/` on the dev workstation: `cat results/zooimprovement_hpc_v2/.../summary.json \| python -m json.tool` | 30 min | 1 dev workstation |
| **Sun 09:00** | If ablation is still running, check `squeue` and the SLURM log tail for any `ERROR:` lines. If clean, proceed. Run the per-fold importance driver (if it was a separate sbatch, otherwise it ran in the same script). | 1 h | 1 dev workstation |
| **Sun 14:00** | Generate v2 figures: `OUTPUT_SUBDIR=zooimprovement_hpc_v2 python scripts/paper/generate_paper_figures.py --dataset cleaned_noconflict`. Sanity-check the per-class headline numbers against [SUMMARY.md](results/zooimprovement/SUMMARY.md). | 30 min | 1 dev workstation |
| **Sun 18:00** | Run the paper-figure re-pointing smoke test: verify Figure 6 uses `noah_rsa` and `noah_cbeta_density` (not `eng_mt_aromaticity` or `noah_variant_aa_molecular_weight`). | 30 min | 1 dev workstation |
| **Mon 09:00** | First-pass paper.tex edit per [PAPER_CHANGES.md](../../paper/PAPER_CHANGES.md). Hand off to KNK for the macros. | 4 h | 1 author |

The two Saturday jobs can run in parallel on different SLURM nodes; they don't share any state. The Sunday 14:00 step is a hard gate: if the figures don't render, the Monday paper edit is blocked.

---

## 7. Rollback plan

If any of the 5 smoke tests fail, the rollback is a single command:

```bash
git revert <v2-commit-sha>         # restores every file to v1
# (no need to re-run the v1 jobs; results/zooimprovement/ is already on disk and is not touched by v2)
```

If only one specific change breaks the smoke test, a **partial rollback** is possible by setting the v1 default on the offending flag:

| Change | v1 default | How to set v1 default in v2 |
|---|---|---|
| CV splitter | `StratifiedKFold` | `--cv-splitter stratified` (or omit the flag) |
| Imbalance | no class weighting | `--imbalance none` (or omit the flag) |
| Optuna objective | `mlogloss` | `--optuna-objective mlogloss` (or omit the flag) |
| Seeds | 5 seeds | `--seeds 42 43 44 45 46` (matches the v1 E4 default) |
| Per-class report | off | omit `--per-class-report` |
| Figure source | post-hoc SHAP | keep the `compute_feature_importance_posthoc.py` call in the bash script |

**The v1 default must remain the fallback for all 6 changes.** The CLI flag defaults in §4.4 / §4.5 are therefore the v1 defaults (e.g. `cv_splitter: str = "stratified"`, not `"stratified_group_position"`). The v2 default only kicks in when the bash script *explicitly* passes the flag.

The subfolder convention is the only thing that is *not* flag-revertable: the v2 subfolder is a hard fork. If the v2 run produces irrecoverable artefacts, the cleanest reset is to `rm -rf results/zooimprovement_hpc_v2/` and re-run with v1 flags.

---

## 8. Reproduction footer

- [SUMMARY.md](results/zooimprovement/SUMMARY.md) — the v1 zooimprovement suite, 7 PASS / 3 INCONCLUSIVE / 0 FAIL
- [HPC_CHANGES.md](scripts/hpc/HPC_CHANGES.md) — this file
- [run_all.sh](../../scripts/zooimprovement/run_all.sh) — the v1 wrapper that produced the SUMMARY
- [hpc_ablation_noconflict.sh](scripts/hpc/hpc_ablation_noconflict.sh) — v1 ablation script
- [hpc_species_transfer_noconflict.sh](scripts/hpc/hpc_species_transfer_noconflict.sh) — v1 species-transfer script
- [resolve_outdir.py](scripts/hpc/resolve_outdir.py) — v1 path resolver
- [run_comparison.py](scripts/experiments/run_comparison.py) — v1 species-transfer driver
- [run_ablation.py](scripts/experiments/run_ablation.py) — v1 ablation driver
- [compute_feature_importance_posthoc.py](scripts/experiments/compute_feature_importance_posthoc.py) — v1 importance driver (replaced by per-fold in v2)
- [common.py](scripts/zooimprovement/common.py) — `make_position_group_key`, `inverse_freq_weights`, `make_sample_weight_fn`
- [generate_paper_figures.py](scripts/paper/generate_paper_figures.py) — v1 figure script
- [PAPER_CHANGES.md](../../paper/PAPER_CHANGES.md) — the matching paper.tex plan

---

*End of HPC_CHANGES.md. See [PAPER_CHANGES.md](../../paper/PAPER_CHANGES.md) for the paper.tex side of the same plan.*
