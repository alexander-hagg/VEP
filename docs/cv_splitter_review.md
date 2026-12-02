# Prompt: Review the v3 species-transfer outer-CV splitter choice

**Audience:** any competent AI with knowledge of scikit-learn's `StratifiedKFold` and `StratifiedGroupKFold` and the v2 VEP audit report. The reviewer does NOT need to read the v3 codebase — the context and the question are below.

**Length:** ~600 words, self-contained.

---

## Context (please read carefully before answering)

I am building a v3 class-imbalance pipeline on a new git branch (`v3`) for a 306-row ENaC variant effect prediction dataset. The dataset has 3 classes: loss-of-function (16.3%), no-net-effect (38.3%), gain-of-function (45.4%). Each row has a `species` column (`human` or `mouse`), a `protein_subunit` column, and a `mutation_position` column.

The v2 audit (separate report) flagged that the v2 species-transfer CV path uses **plain `StratifiedKFold` on the human rows** for the outer CV. The v2 ablation path was later changed (post-audit) to use **`StratifiedGroupKFold` with the position-ssp group key** (= `(species, subunit, position)` hashed). The v2 audit's E1 finding says: switching from `StratifiedKFold` to `StratifiedGroupKFold` (with the position-ssp group key) drops macro-F1 by **+4.68 pp** on XGBoost/combined/curated — i.e. `StratifiedKFold` was overstating performance by ~5 pp due to position-level leakage between train and test folds.

The species-transfer experiment trains 3 conditions on the *same* human test fold:

- **V4 (human_only)**: train on human_train, test on human_holdout
- **V5 (mixed)**: train on (human_train + ALL mouse), test on human_holdout
- The "mouse_only" condition is also run for context.

The primary scientific question is: does adding mouse data to the training set help prediction on human data? The per-fold ΔF1 = F1(V5) − F1(V4) is the per-fold causal estimate, and a paired Wilcoxon test is run on the per-fold ΔF1.

**My v3.0.0 decision:** I kept the v2 v-actual behavior — the v3 species-transfer CV uses **plain `StratifiedKFold` on the human rows** (no group key). I documented this as a "v3.0.0 simplification" in [`plans/v3_class_imbalance.md`](v3_class_imbalance.md). The v3 ablation CV (a different experiment — leave-one-group-out ablation over feature groups) does use `StratifiedGroupKFold(position_ssp)`.

**My reasoning for keeping `StratifiedKFold` in v3 species-transfer:**

1. **The test set is always human.** The species-transfer CV's outer split is on the *human* rows only. The training set in V4 is human_train (no mouse), and in V5 is human_train + ALL mouse. Position-level leakage is a concern if a *position* appears in both the train fold and the test fold, regardless of species.
2. **`StratifiedGroupKFold` produces slightly unbalanced folds.** When position groups are small, sklearn may drop groups or merge folds, which can drop test rows and reduce the per-fold signal.
3. **The v2 v-actual is the established baseline.** Changing the splitter now would break the v2 vs v3 comparison (the v2 macro-F1 was computed with `StratifiedKFold`).
4. **The v3 fix is on the class-imbalance strategy, not on the CV splitter.** The v3 plan is explicit that v3 keeps all v2 CV knobs (CV splitter, Optuna objective, seed count) and only changes the class-imbalance strategy. Adding a CV-splitter change on top would conflate two effects.

**My reasoning for switching to `StratifiedGroupKFold` (the counter-argument I am NOT taking):**

1. **The E1 finding is unambiguous.** Position-level leakage inflates macro-F1 by ~5 pp. If the species-transfer CV inherits this leakage, then the V4 and V5 macro-F1 numbers are both inflated by ~5 pp, but the ΔF1 (V5 − V4) might still be unbiased if the leakage affects both conditions equally. **However**, this is an empirical question I have not tested.
2. **The v2 ablation was changed to `StratifiedGroupKFold` for this exact reason.** The v2 ablation and the v2 species-transfer are inconsistent in their CV-splitter choice; the v3 path inherits this inconsistency.
3. **The v3 path is a clean break from v2.** It does not need to preserve v2's v-actual behavior; it should pick the right choice on first principles.

---

## The question I want you to answer

**For the v3 species-transfer CV on the human rows, should the outer CV use `StratifiedKFold` or `StratifiedGroupKFold` with the position-ssp group key?**

Please structure your answer as:

1. **Recommendation**: `StratifiedKFold` or `StratifiedGroupKFold`? One sentence.
2. **Reasoning (3-5 bullet points)**: focus on the leakage risk vs. fold-balance trade-off, and on whether the v2 E1 finding (5-pp position-leakage inflation) is likely to bias the per-fold ΔF1 (V5 − V4) or just the absolute macro-F1 numbers.
3. **Empirical check you would run** before committing: what would you compute on the existing v2 species-transfer results (`results/zooimprovement_hpc_v2/species_transfer/...`) to decide? For example, would you compare the per-fold ΔF1 between v-actual (`StratifiedKFold`) and a hypothetical `StratifiedGroupKFold` rerun, or would you inspect the per-fold train/test position overlap?
4. **If you recommend `StratifiedGroupKFold`**: what is the minimum code change to the v3 path? (The v3 species-transfer CV lives at `vep/training/v3/cross_validation.py:species_transfer_cv_v3`; the runner is at `vep/training/v3/runner.py:run_species_transfer_comparison_v3`. The group key helpers are at `vep/training/v3/runner.py:_make_position_group_key_v3`.)
5. **If you recommend `StratifiedKFold`**: do you agree with the v3.0.0 simplification, or would you add a v3 flag (e.g. `--cv-splitter position_ssp`) to let the user opt in?

Please be specific and reference the v3 plan and the v2 audit findings where relevant. Do NOT read the v3 source code — answer based on the context above.
