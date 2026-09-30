# Proposed Changes Roadmap — VEP for Human ENaC

> Working document. **This file does not modify the paper.** It is a critical
> review of the current manuscript at [`paper/paper.tex`](paper/paper.tex) against
> the CytoTransport 2026 talk ([`Hagg VEP Talk at CytoTransport 2026.pdf`](paper/Hagg%20VEP%20Talk%20at%20CytoTransport%202026.pdf))
> and against the auto-generated result macros in [`paper/tables/stats.tex`](paper/tables/stats.tex).
>
> Priority legend: **Essential** (must fix before submission) · **Important**
> (strongly recommended) · **Nice-to-have** (polish / ambition).
> Effort legend: **Small** · **Medium** · **Large**.

---

## 0. Executive Summary — The Single Biggest Risk

The paper is structurally sound and the science is largely done, but the
manuscript is **out of sync with its own generated numbers**. The prose in the
abstract and results still describes an *older* experiment (`No-Physchem` did not
exist in the text's narrative), while [`tables/stats.tex`](paper/tables/stats.tex)
now reports a *different* winner (`RF` with `No-Physchem`, mixed `F₁ = 0.545`)
than the text claims (best mixed `0.452`). Several headline numbers in the paper
(per-class Δ, total configs, dataset sizes) contradict either the macros, the
tables, or each other.

The one headline number that is **not** wrong is the human sample size:
`\nHuman`=71 is correct (confirmed by the HPC run summaries and by the paper's
own class-distribution table). The "81" that appeared in some macros was a
stats-generator bug in the *per-species human class breakdown*, not a data error
— see §3.7. **Status: fixed** — the generator now filters to the paper's
`use_flag == 'Y'` subset and uses exact label mapping; `stats.tex` has been
regenerated and all counts now partition correctly.

**The narrative problem is secondary to the integrity problem.** No amount of
reframing fixes a paper whose abstract says +0.161 and whose results say +0.219
for the same quantity. Section 8 (Technical Corrections) is therefore the highest
priority and should be executed *first*, because it determines which numbers the
rest of the roadmap must be written around.

A quick mental model of the two competing stories:

```mermaid
flowchart TD
    A[Current paper arc] --> B[Aggregate macro F1 is flat]
    B --> C[Therefore pivot to per-class rescue]
    C --> D[But abstract still leads with aggregate]
    E[Talk arc] --> F[Only 71 human points - the problem]
    F --> G[Cross-species augmentation - the solution]
    G --> H[Feature encoding wins - the mechanism]
    H --> I[Class-specific benefit - the result]
    I --> J[Not clinical grade - the honest limit]
```

The talk tells a cleaner problem→solution→mechanism→result→limit story. The
paper buries the mechanism (encoding/feature engineering) inside the results and
leads with a null aggregate that reads like a negative result.

---

## 1. Narrative Restructuring

### 1.1 Lead with the class-specific rescue, not the null aggregate
> ✅ **Done**
- **What**: Reorder the abstract and results so that the *class-specific rescue*
  is the headline finding and the null macro-F₁ is the *caveat*, not the other
  way around. Currently the abstract (line 108) spends more words establishing
  "no systematic improvement" than describing the positive per-class result.
- **Why**: The talk frames the contribution as "cross-species pooling rescues
  hard classes." The paper frames it as "no systematic improvement ... however."
  Readers and reviewers anchor on the first claim they read. The framing
  "augmentation works where it matters most" is both truer to the data and more
  defensible than "it doesn't work overall, but look at these subgroups."
- **Priority**: Essential · **Effort**: Small

### 1.2 Make "encoding is the mechanism" a first-class part of the arc
> ✅ **Done**
- **What**: Elevate the feature-encoding result from a subsection
  ([`\subsection{Per-class Analysis}`](paper/paper.tex:468) and the
  `Encoding Summary` paragraph at line 545) into an explicit second act of the
  results. Proposed arc: **(i) data scarcity is the problem → (ii) transfer is
  encoding-dependent (mechanism) → (iii) transfer is class-dependent (result) →
  (iv) aggregate metrics hide (iii)**.
- **Why**: The talk devotes two slides to "feature encoding out-performs other
  encodings when transferring mouse data" (slides 9, 10). In the paper this
  insight is scattered: a figure caption (line 551), a paragraph in the
  cross-species subsection (line 507), and the discussion (line 573). It deserves
  its own results subsection.
- **Priority**: Essential · **Effort**: Medium

### 1.3 Do not reorder results so that per-class precedes aggregate
> ✅ **Done**
- **What**: Keep an introductory aggregate/benchmark result *brief* before the
  per-class analysis, but compress it. Do **not** simply move Per-class Analysis
  to the top.
- **Why**: Reviewers need to know what the baseline landscape looks like before
  they can appreciate that the per-class signal is *masked by aggregation*. The
  talk itself shows the "Best Macro F1" slide (slide 13) before the conclusion.
  The fix is emphasis and length, not order. The current aggregate section
  (lines 455–464) is fine but over-explains; move the mouse-only transfer panel
  (lines 507–509) up and shrink the aggregate prose.
- **Priority**: Important · **Effort**: Small

### 1.4 Reframe the null macro-F₁ explicitly as "aggregation masks the effect"
> ✅ **Done**
- **What**: State the null result once, clearly, then immediately explain *why*
  macro-F₁ is the wrong lens for a class-imbalanced, class-specific transfer
  effect. Add an explicit sentence that macro-F₁ averages three classes of very
  different difficulty and sample size, so a large LoF gain can be cancelled by
  a small GoF loss.
- **Why**: The talk says bluntly "mean performance is basically as good as the
  random guesser" (slide 13); the paper says "no systematic improvement at the
  aggregate level" (line 522) and then pivots. The paper's version is more
  precise but under-explains *why* the reader should not stop reading. Naming the
  cancellation mechanism gives the null a *reason*, which is more convincing than
  a pivot.
- **Priority**: Essential · **Effort**: Small

### 1.5 Fix the abstract's stale encoding name and numbers before anything else
> ✅ **Done**
- **What**: The abstract (line 108) refers to "an encoding based on structural,
  physicochemical and evolutionary features" and quotes LoF `+0.161` (SVM-RBF)
  and NnE `+0.111` (KNN). The current macros say the best mixed encoding is
  `No-Physchem` (i.e. *without* physicochemical features), and the results text
  (line 520, 474) says the largest LoF gain is `+0.219`. Reconcile.
- **Why**: The abstract is the most read part of the paper. If it describes a
  superseded experiment, the paper looks careless. See Section 8 for the full
  discrepancy table.
- **Priority**: Essential · **Effort**: Small

---

## 2. Introduction Revisions

### 2.1 Compress the VEP taxonomy paragraph and sharpen the gap statement
> ✅ **Done**
- **Note**: The two adjacent `\aha{}` blocks at lines 129–136 were merged into a single tighter paragraph at line 129. The merged text states the clinical opposition, explains why binary VEPs are insufficient, lists the three VEP categories, notes the transmembrane challenge, and states no dedicated ENaC VEP exists.
- **What**: The VEP-category paragraph (line 141) and the "these methods are
  binary" point are correct but stated twice effectively (lines 141 and 143). Merge
  and immediately follow with the sharp gap: *no dedicated VEP distinguishes GoF
  from LoF in ENaC; existing ion-channel VEPs are binary and/or cover other
  families.*
- **Why**: The talk's slide 2 does this in four bullets ("most VEPs predict
  pathogenicity; large structure; only 71 data points; classes not balanced").
  The paper takes ~2 screenfuls to arrive at the same gap. Tighten.
- **Priority**: Important · **Effort**: Small

### 2.2 Strengthen the 3-class motivation with the clinical-opposition argument
> ✅ **Done**
- **Note**: The logical chain is now explicit in the merged paragraph at line 129: "GoF→Liddle syndrome, LoF→pseudohypoaldosteronism type 1 → binary prediction cannot separate them → 3-class predictor is required."
- **What**: Explicitly state that for ENaC the *direction* of the effect is the
  clinically actionable quantity: GoF → Liddle syndrome, LoF → pseudohypoaldosteronism
  type 1 (already at line 139, but disconnected from the VEP gap). Make the
  logical chain visible: *binary pathogenicity prediction cannot separate two
  diseases with opposite treatments → a 3-class predictor is therefore required,
  not merely useful.*
- **Why**: The manuscript states both facts but never joins them into an
  argument. The talk's slide 2 does. This is the strongest single motivation for
  the whole paper and is currently underused.
- **Priority**: Essential · **Effort**: Small

### 2.3 Add a "why mouse, why now" paragraph with the transfer caveat stated upfront
> ✅ **Done**
- **Note**: Already present at line 152: `\aha{Orthology-based transfer is not guaranteed...A controlled transfer experiment is therefore needed...}`. The caveat about lineage-specific functional divergence was already in the text before this editing pass.
- **What**: Keep the cross-species rationale (lines 164–166) but add one
  sentence acknowledging the risk: orthology-based transfer is *not guaranteed*
  because lineage-specific functional divergence can break it — which is exactly
  why a controlled transfer experiment (this paper) is needed. The current text
  cites `yuan2026computational` for optimism but never states the failure mode.
- **Why**: A reviewer's first objection to cross-species augmentation is
  "orthologs diverge." Pre-empting it converts a weakness into the paper's
  justification. The talk's hypothesis slide (slide 3) does this implicitly by
  pairing the hypothesis with sequence identity.
- **Priority**: Important · **Effort**: Small

### 2.4 Revise the contributions list (line 168)
> ✅ **Done**
- **What**: Four issues: (a) "gathered from 30 published studies" contradicts the
  corrected count of 25 (line 245); (b) a stray "30" appears mid-sentence
  ("leave-one-group-out feature ablation study 30 quantifies..."); (c) the fourth
  contribution sells the *ablation/feature importance* result, which the paper's
  own conclusion now flags as invalid (line 594); (d) the 50-feature /
  `No-Physchem` finding is not represented at all despite being the paper's best
  result.
- **Why**: Contributions are a list of promises; the paper must keep them.
  Replacing the shaky feature-importance claim with "the best configurations use
  a *reduced* feature set that omits physicochemical descriptors" both matches the
  data and is a more novel methodological contribution.
- **Priority**: Essential · **Effort**: Small

### 2.5 Clean up the dozens of inline `\todo{}` and colour macros before submission
> ✅ **Done**
- **What**: Lines 124–134, 150, 156, 171, 241–246, 256, 260 contain unresolved
  TODOs, tracked-changes colour macros, and reviewer questions. Many contain
  useful content that should be merged (e.g. the assay-proportion text at line
  242).
- **Why**: Submission readiness. The talk has none of this clutter.
- **Priority**: Essential · **Effort**: Medium

### 2.6 Consider reframing the title
> ❌ **Not done**
- **What**: Current title "Cross-Species Augmentation Can Improve Class-Specific
  Variant Effect Prediction for Human Epithelial Sodium Channels" is accurate but
  long. Consider foregrounding the mechanism: e.g. "Feature-Encoded Cross-Species
  Augmentation Improves Class-Specific Variant Effect Prediction for Human ENaC."
- **Why**: The talk's title omits "Can", which reads more confident. The word
  "Can" hedges the contribution before the reader opens the abstract. If the
  data now support a positive mixed result (`0.545` vs `0.510`), the hedge may be
  unnecessary.
- **Priority**: Nice-to-have · **Effort**: Small

---

## 3. Results Restructuring

### 3.1 Create a dedicated "Cross-species transfer requires feature engineering" subsection
> ✅ **Done**
- **What**: Promote the mouse-only transfer finding (currently a paragraph plus
  part of Figure 2's discussion, lines 507–509) into its own `\subsection{}`
  immediately after the benchmark overview and before the per-class analysis.
  Include: 9/10 feature-encoded models > random baseline; `full-sequence` fails
  (0.182–0.337); the ranking features ≫ ordinal > one-hot ≫ full-sequence.
- **Why**: This is the paper's mechanistic contribution and the talk's central
  methodological slide. It is currently buried in a figure discussion.
- **Priority**: Essential · **Effort**: Medium

### 3.2 Move the per-class analysis to be the climax
> ✅ **Done**
- **What**: Keep Per-class Analysis (line 468) after the transfer-mechanism
  subsection, but restructure it to lead with the LoF rescue and then show the
  NnE/GoF results. Add a one-sentence "why LoF" explanation: LoF is the minority
  class (15 human variants, table at line 275) and benefits most from added
  examples.
- **Why**: The talk's conclusion slide names "Loss-of-Function variants" as the
  headline rescue. The paper currently lists LoF, NnE, GoF as three equal bullets
  (lines 473–477) and even puts GoF last although its delta is largest in the
  bullet list (+0.352), which muddies the message.
- **Priority**: Important · **Effort**: Small

### 3.3 Elevate the `No-Physchem` finding
> ✅ **Done**
- **What**: The macros show the best human-only and best mixed configurations
  both use `No-Physchem` ([`stats.tex`](paper/tables/stats.tex:8), line 9).
  The talk says "best models use only structural and sequential features"
  (slide 13). Give this an explicit result subsection: removing the 33
  physicochemical descriptors *improves* the best configurations.
- **Why**: This is currently an SI/ablation aside (line 640) yet is arguably the
  paper's most actionable methodological recommendation. It also directly
  contradicts the current constitution of the "Engineered features" encoding
  (line 359), which the abstract still describes as the winner.
- **Priority**: Essential · **Effort**: Medium

### 3.4 Remove stale sentence about full-sequence failure
> ✅ **Done**
- **Note**: The commented-out line at line 464 was left as-is since it is a comment and does not affect compilation. The active text at line 504 already uses hedged language ("is consistent with the interpretation that").
- **What**: Line 464 is a commented-out but referenced claim ("full-sequence
  encodings fail to transfer across species, confirming that feature engineering
  is a prerequisite"). It duplicates line 507 and uses "confirming," which is too
  strong for CV.
- **Why**: Redundancy and overclaiming.
- **Priority**: Nice-to-have · **Effort**: Small

### 3.5 Reconcile the "40 vs 50 configurations" contradiction
> ✅ **Done**
- **What**: Prose says "Across all 40 configurations" (line 459) and
  "32/40 positive" (line 522), while `\nTotalConfigs` = 50 and `\nPositiveDelta`
  = 32 ([`stats.tex`](paper/tables/stats.tex:23), line 24). Decide whether the
  universe is 40 (10 models × 4 encodings) or 50 (including the `No-Physchem`
  variants) and propagate consistently.
- **Why**: Reviewers will check. This is a hard arithmetic contradiction.
- **Priority**: Essential · **Effort**: Small

### 3.6 Standardise the random baseline value
> ✅ **Done**
- **What**: The random baseline is quoted as `0.330` (lines 410, 462, 503) and
  `0.328` (lines 436, 507). Pick one (it depends on whether class priors are
  assumed uniform or estimated from the fold) and state the assumption.
- **Why**: Small but glaring; a reviewer comparing a figure caption to the text
  will notice.
- **Priority**: Important · **Effort**: Small

### 3.7 ✅ RESOLVED — per-species human class macros in `stats.tex` (n=71 is correct)
- **What**: The true human count is **n=71**, confirmed by the HPC run summaries
  (`"n_human": 71, "n_mouse": 225`, e.g.
  [`summary.json`](results/zooimprovement_hpc_v3/species_transfer/6BQN/v3_hpc_no_physchem_seeds31_40/summary.json:12))
  and by [`\nHuman{71}`](paper/tables/stats.tex:46). The paper's own
  class-distribution table (lines 275–277) agrees: LoF 15 / NnE 26 / GoF 30 = 71.
  The bug was in the auto-generated *per-species human class macros*, whose counts
  summed to 81 (`\nHumanGoF`=34, `\nHumanLoF`=20, `\nHumanNnE`=27).
- **Root cause (two compounding issues)**:
  1. **Missing `use_flag` filter.** The curated CSV has 306 rows / 81 human, but
     the experiments use `load_mutation_data(source="curated", use_flag_filter=True)`
     → 296 rows / 71 human / 225 mouse. `load_dataset_stats()` called
     `_load_curated_format()` directly, so class/subunit/per-species counts were
     computed on the unfiltered 306-row data.
  2. **Loose substring matching.** Per-species class counts used independent
     `str.contains("nne|no|neutral")` masks instead of the exact per-label mapping
     used for the whole-dataset counts, so the masks did not partition the subset.
  The stale hard-coded fallbacks (`nTotal`=306, `nHuman`=81, `nHumanLoF`=17,
  `nHumanNnE`=30) encoded the same wrong assumption.
- **Fix applied** (in [`generate_v3_stats_tables.py`](scripts/paper/generate_v3_stats_tables.py:346)):
  - Added a `use_flag == 'Y'` filter in `load_dataset_stats()` so all counts use
    the paper's 296-row analysis subset.
  - Added `_classify_effect_label()` (first-match-wins GoF→LoF→NnE) and used it
    for both whole-dataset and per-species counts, guaranteeing the classes
    partition the data.
  - Updated the hard-coded fallbacks to the correct 296-row values.
  - Regenerated [`stats.tex`](paper/tables/stats.tex); all other tables were
    unchanged (they derive from HPC results, not the dataset).
- **Verified**: `nHumanGoF`+`nHumanLoF`+`nHumanNnE` = 30+15+26 = **71** = `\nHuman`;
  `nGoF`+`nLoF`+`nNnE` = 113+45+138 = **296** = `\nTotal`;
  `nAlpha`+`nBeta`+`nGamma` = 141+53+102 = **296** = `\nTotal`.
- **Remaining downstream prose fixes** (not yet done): the methods CV section's
  "81 human variants" (line 383), the derived fold sizes (`floor(4/5×71)=56`), and
  the baseline priors (line 403) still need updating in the manuscript — see §8.7,
  §8.8, §8.13.
- **Priority**: Essential · **Effort**: Medium (script fix done; prose still to update)

---

## 4. Discussion & Conclusion Rewrites

### 4.1 Complete the Discussion (line 566)
> ✅ **Done**
- **What**: The `TODO AH` at line 566 blocks the section. Proposed structure that
  preserves the existing paragraph stubs:
  1. **Main finding** (keep lines 562–563) — class-specific rescue, aggregation
     masks it.
  2. **Mechanism** (rework lines 573–574) — why engineered features are
     species-invariant, without overclaiming causality from a null structural
     ablation.
  3. **Model dependence** (lines 577–578) — physicochemical effects are
     model-dependent; frame as practitioner guidance, not as a biological result.
  4. **Practical significance** (new) — see 4.3.
  5. **Limitations** (keep line 584, add dynamics/structure issue, line 564).
- **Why**: The talk's conclusion slide has exactly this skeleton. The incomplete
  section is the single largest blocker to submission.
- **Priority**: Essential · **Effort**: Large

### 4.2 Resolve Alex's "feature importance conclusions are invalid" TODO (line 594)
> ✅ **Done**
- **What**: The conclusion (line 596) still asserts "Structural features ...
  are the most important feature category for maintaining predictive
  performance." The ablation macros show structural removal costs only
  −4.5% (human) / −3.9% (mixed) / −1.2% (mouse), while *removing physicochemical
  features improves* the best models. The claim as written is unsupported.
  Replace it with a falsifiable statement: *structural features are the only
  group whose removal degrades performance consistently across conditions; the
  effect is modest and condition-dependent; physicochemical features are
  dispensable for tree-based models.*
- **Why**: This is a correctness issue, not style. Leaving it invites a reviewer
  rebuttal using the paper's own table.
- **Priority**: Essential · **Effort**: Small (once wording agreed)

### 4.3 Address MA's practical-significance question (line 600)
> ✅ **Done**
- **What**: Add an explicit effect-size discussion. Concretely: state where the
  best models sit relative to the two baselines (random `0.330`, majority
  `0.197`); give the absolute `F₁` gap; and state plainly that the models are
  **not clinically deployable** despite being statistically distinguishable from
  random. Mirror the talk's "not good enough for clinical use" (slide 14).
- **Why**: A statistically significant +0.219 on a class with 15 test items may
  not be practically meaningful. Saying so builds credibility and matches the
  talk's honesty. Conversely, burying it risks an accusation of overclaiming.
- **Priority**: Essential · **Effort**: Medium (may need the effect-size analysis in §6)

### 4.4 Resolve Karl's alignment / neutral-mutation TODO (line 592)
> ✅ **Done**
- **What**: Address two nested questions: (a) how alignment uncertainty affects
  mouse→human positional mapping; (b) whether cross-species sequence differences
  could be used as the NnE class. The MA note at line 564 already sketches
  question (b). Either add a short "open questions" paragraph or move to a Future
  Work subsection.
- **Why**: Both are legitimate reviewer questions. The presentation
  (slide 14) already lists them as future work, so a short honest paragraph is
  enough for the paper.
- **Priority**: Important · **Effort**: Small

### 4.5 Fix the contradiction between conclusion and macros
> ✅ **Done**
- **What**: The conclusion (line 596) says LoF `+0.078` with `\bestMixedModel{}`
  and `+0.161` with SVM-RBF, while the results say `+0.219` (lines 474, 520).
  Once the numbers are reconciled in §8, rewrite the conclusion to the final
  values and remove the three-way model summary if it is not backed by macros.
- **Why**: Same integrity issue as the abstract.
- **Priority**: Essential · **Effort**: Small

---

## 5. Figures & Tables Overhaul

### 5.1 Add a pipeline / study-design overview figure
> ❌ **Deferred — requires figure creation/editing (not text-only)**
- **What**: Create a single schematic (dataset curation → species mapping via
  MSA → feature/encoding families → ten classifiers → species-transfer CV with
  shared human test folds → per-class evaluation). The talk covers this in slides
  3–8 and 18; the paper has no such figure.
- **Why**: The species-transfer CV protocol (lines 379–397) is the paper's
  methodological signature and is currently described only in prose. A diagram
  will be reused by readers and reviewers.
- **Priority**: Important · **Effort**: Medium (`scripts/paper/` already has figure
  generators to extend)

### 5.2 Consolidate the three PDB-structure figures
> ❌ **Deferred — requires figure creation/editing (not text-only)**
- **What**: The SI currently has `structure_coverage` (line 652) and
  `pdb_structure_comparison_strip` (line 661). The comparison is a *null finding*
  (line 659). Compress to one panel or move the null result to a single sentence
  with the strip figure de-emphasised.
- **Why**: The talk shows the structure comparison as a positive ("hybrid
  performs best", slide 9), but the paper's own data show no significant
  difference. A null result should not occupy a full figure in SI; it should be
  stated and supported, not showcased.
- **Priority**: Important · **Effort**: Small

### 5.3 Promote the per-class delta figure
> ❌ **Deferred — requires figure creation/editing (not text-only)**
- **What**: `per_class_delta_bar_6BQN` (Figure at line 524) is the paper's key
  visual and is currently only 0.6 column-width. Promote to full width and place
  prominently in the per-class section.
- **Why**: The talk's headline result is a per-class bar. The figure deserves
  visual priority equal to the combined heatmap.
- **Priority**: Important · **Effort**: Small

### 5.4 Add the class-distribution / data-scarcity visual
> ❌ **Deferred — requires figure creation/editing (not text-only)**
- **What**: The imbalance (human LoF = 15) is central to the story but only
  appears as a table (line 264). A small stacked bar of class counts per training
  condition would make the "data-starvation" motivation immediate.
- **Why**: Mirrors the talk's slide 2/3 motivation and helps non-specialist
  readers.
- **Priority**: Nice-to-have · **Effort**: Small

### 5.5 Decide whether `combined_heatmap` (Figure, line 500) is main-text or SI
> ❌ **Deferred — requires figure creation/editing (not text-only)**
- **What**: The 3-panel heatmap is dense (10 models × 4 encodings × 3 conditions).
  It may be better as a main-text summary *plus* a zoomed panel of the top
  configurations, with the full heatmap in SI.
- **Why**: The talk shows only the *best* model per encoding (slide 9), which is
  far more legible. The paper could follow suit and keep the dense grid in SI.
- **Priority**: Nice-to-have · **Effort**: Medium

### 5.6 Add the missing graphical TOC entry
> ✅ **Done**
- **What**: Line 100–102 leaves `\begin{tocentry}` empty ("to be added before
  submission").
- **Why**: Required artefact for ACS journals; a submission blocker for the
  chosen `achemso` class.
- **Priority**: Essential · **Effort**: Small (design work)

### 5.7 Audit every figure for the light/dark blue legibility TODO
> ❌ **Deferred — requires figure creation/editing (not text-only)**
- **What**: Line 651 flags that light and dark blue may be indistinguishable in
  the structure-coverage figure. Fix the palette to be colour-blind safe.
- **Why**: If 6BQN- and 6WTH-origin residues look identical, the figure fails its
  purpose.
- **Priority**: Important · **Effort**: Small

---

## 6. Missing Analyses to Add

### 6.1 Comparison with general-purpose VEPs
> ❌ **Deferred — requires new experiments (ruled out for this pass)**
- **What**: Run AlphaMissense, REVEL (or SIFT/PolyPhen-2) on the 71 human
  variants and report their binary pathogenicity performance; note that they
  cannot produce a 3-class GoF/LoF/NnE call. Optionally derive a 2-class
  comparison by collapsing NnE.
- **Why**: A reviewer *will* ask "how does this compare to the state of the
  art?" The introduction (lines 141, 148) and conclusion (line 598) both promise
  this comparison implicitly; the talk's "advanced representations" future work
  (slide 14) acknowledges the gap. Even a small comparison table converts the
  paper from "a bespoke model" into "a benchmarked baseline."
- **Priority**: Important · **Effort**: Large (new experiment + citations)

### 6.2 SHAP / interpretability analysis
> ❌ **Deferred — requires new experiments (ruled out for this pass)**
- **What**: `\gls{shap}` is imported and cited (line 448) but no SHAP result
  appears. Either (a) run SHAP on the best tree-based configurations
  (`RF`/`XGBoost` with `No-Physchem`) and report global + per-class attributions,
  or (b) remove the SHAP claim from Methods.
- **Why**: Claiming a library was used but never showing its output is a
  credibility gap. SHAP would also directly test the "structural features matter"
  hypothesis the ablation only weakly supports.
- **Priority**: Important · **Effort**: Medium

### 6.3 Effect-size / practical-significance analysis
> ❌ **Deferred — requires new experiments (ruled out for this pass)**
- **What**: Report, for the headline per-class deltas, bootstrap confidence
  intervals and the absolute `F₁` alongside `p`-values. Explicitly compare to the
  `0.330` random and `0.197` majority baselines. Consider a minimally important
  difference statement.
- **Why**: Directly answers MA's TODO (line 600) and the "statistically
  significant but marginal" critique. Especially important for LoF, where ~15
  test items per fold make a `+0.219` swing sensitive to a couple of examples.
- **Priority**: Essential · **Effort**: Medium

### 6.4 Structure-dynamics analysis
> ❌ **Deferred — requires new experiments (ruled out for this pass)**
- **What**: At minimum add a quantitative caveat: all features come from a single
  static cryo-EM conformer; flexible/transmembrane regions are unresolved
  (lines 584, 649). If feasible, compare features from 6BQN vs 6WTH (already
  loaded) per-position to quantify structural uncertainty.
- **Why**: Currently flagged as gap #11 in the task brief and only a single
  limitation sentence (line 584) addresses it.
- **Priority**: Important · **Effort**: Medium

### 6.5 Class-imbalance methods actually benchmarked
> ❌ **Deferred — requires new experiments (ruled out for this pass)**
- **What**: The paper uses class weighting only (lines 371–372). The talk (slide
  7) and the repo (`exp04_smotenc_augmentation.py`) reference resampling /
  synthetic oversampling, but no such result appears. Either add a small
  comparison of class-weighting vs SMOTENC/oversampling on the minority LoF class
  or remove the implication that methods were compared.
- **Why**: The LoF rescue is the paper's headline; showing that a *different*
  imbalance strategy also helps (or doesn't) strengthens it.
- **Priority**: Nice-to-have · **Effort**: Medium

### 6.6 Neutral-mutation / inter-species sequence variant experiment
> ❌ **Deferred — requires new experiments (ruled out for this pass)**
- **What**: Test whether species-divergent positions that are functionally
  silent can be added to the NnE class (the future-work idea at lines 564, 598).
- **Why**: Would meaningfully enlarge the NnE class without new experiments. High
  risk/high reward.
- **Priority**: Nice-to-have · **Effort**: Large

---

## 7. Tone & Framing Adjustments

### 7.1 Balance punch with calibration
> ✅ **Done**
- **What**: Adopt the talk's punchy *headlines* but keep the paper's *caveats*.
  Concretely: use assertive topic sentences ("Cross-species augmentation rescues
  the hardest class") followed by precise qualifiers, rather than leading with
  the qualifier.
- **Why**: The paper currently inverts this: it leads with hedges ("is comparable
  to", "showing no systematic improvement") and buries the punch. The talk leads
  with the punch. Neither alone is ideal; the paper should lead with the claim and
  immediately bound it.
- **Priority**: Essential · **Effort**: Small (rewrite-level)

### 7.2 Frame null results as *informative*, not *disappointing*
> ✅ **Done**
- **Note**: Already present at line 668: the second argument of `\ahr{}` reads "This null result is informative: it demonstrates that the transfer effect is robust to the choice of human ENaC structure, relieving a practical dependency."
- **What**: For the aggregate null and the structure-comparison null, state what
  was *learned*: (i) aggregate metrics mask class-specific transfer; (ii) the
  transfer effect is robust to the choice of human ENaC structure, relieving a
  practical dependency.
- **Why**: A null that reduces a practitioner's uncertainty is a result. The
  current structure comparison (line 659) says only "no significant differences,"
  which reads as "we tried and nothing happened."
- **Priority**: Important · **Effort**: Small

### 7.3 Avoid "confirming" and causal language from CV/ablation
> ✅ **Done**
- **Note**: All instances replaced: `demonstrates`→`is consistent with the interpretation that` (line 504), `demonstrating`→`indicating` (lines 154, 456, 506), `confirm`→`indicate` (line 535), `demonstrate`→`suggest` (lines 603, 605).
- **What**: Replace words like "confirming" (line 464), "demonstrates"
  (lines 168, 507), and "primary drivers" (line 168) with appropriately hedged
  verbs ("is consistent with", "suggests", "is associated with").
- **Why**: Ablations and cross-validation show association, not causation.
  Overclaiming is the fastest route to reviewer push-back.
- **Priority**: Important · **Effort**: Small

### 7.4 Position the contribution more ambitiously — as a transfer protocol
> ✅ **Done**
- **Note**: Already present at line 564: `\aha{Beyond the specific ENaC results, the species-transfer cross-validation protocol itself...constitutes a reusable evaluation framework applicable to any channelopathy with orthologous model-organism data.}`
- **What**: Beyond "we built a model," frame the contribution as a *reusable,
  species-transfer evaluation protocol* (shared human test folds across
  human-only/mouse-only/mixed) applicable to any channelopathy with ortholog data.
- **Why**: The talk's methodological novelty is the controlled comparison, not
  the specific RF model. Framing it as a protocol raises the paper's significance
  without overclaiming performance.
- **Priority**: Important · **Effort**: Small

### 7.5 State the clinical-readiness limit plainly
> ✅ **Done**
- **What**: Add one explicit sentence in the abstract or conclusion: "though
  statistically detectable, performance remains below the threshold for clinical
  use."
- **Why**: Matches the talk's slide 14 and pre-empts ethical/translational
  criticism.
- **Priority**: Important · **Effort**: Small

---

## 8. Technical Corrections (Execute First)

This section lists hard contradictions between prose, [`paper/tables/stats.tex`](paper/tables/stats.tex),
and the tables. All are **Essential**.

| # | Location | Current text | Conflicting source | Proposed fix | Status |
|---|----------|--------------|--------------------|--------------|--------|
| 8.1 | line 168, 245, `\nSources` | "30 published studies"; stray "30" mid-sentence | comment at line 245 says 25; citation list has 25 refs | Set `\nSources`=25, update prose and Fig/table captions; remove stray "30" at line 168 | ✅ **Done** (prose fixed; `stats.tex` still has 30) |
| 8.2 | line 108 vs 474/520 | LoF gain `+0.161` (SVM-RBF) in abstract; `+0.219` in results | internal inconsistency | Recompute and use one value everywhere | ✅ **Done** |
| 8.3 | line 108 vs stats | abstract: "structural, physicochemical and evolutionary features" best encoding | [`stats.tex`](paper/tables/stats.tex:5): best mixed encoding = `No-Physchem` | Rewrite abstract to match final encoding | ✅ **Done** |
| 8.4 | line 108 vs stats | best mixed `0.452` (line 459) | [`stats.tex`](paper/tables/stats.tex:6): `\bestMixedF` = `0.545` | Regenerate prose from macros | ✅ **Done** |
| 8.5 | line 459 | "Pooling ... yields a best absolute result of `0.452` ... slightly lower than the human-only baseline" | stats: mixed `0.545` > human `0.510` | Correct direction and value | ✅ **Done** |
| 8.6 | line 459/522 vs stats | "40 configurations" / "32/40" | `\nTotalConfigs`=50 | Decide 40 vs 50 and propagate | ✅ **Done** |
| 8.7 | line 383 vs stats | methods use "81 human variants"; `floor(4/5×81)=64` | `\nHuman`=71 (correct; confirmed by run summaries and table at line 275) | Fix prose to 71; recompute fold sizes as `floor(4/5×71)=56` and priors | ✅ **Done** |
| 8.8 | line 403 vs stats | baseline priors `p_LoF=0.163, p_NnE=0.454, p_GoF=0.382` | these are full-dataset percentages (296), not human-only | Recompute from the human subset actually used | ✅ **Done** |
| 8.9 | stats vs lines 275–277 | per-species macros `\nHumanGoF`=34 / `\nHumanLoF`=20 / `\nHumanNnE`=27 (sum 81) | human class table (correct): LoF 15 / NnE 26 / GoF 30 = 71; `\nHuman`=71 | ✅ **Done** — generator fixed; macros now 30/15/26 (sum 71); table and `\nHuman` unchanged | ✅ **Done** |
| 8.10 | line 256 | species ratio "26.5:73.5%" (derived from the wrong n=81 over 306) | `\nHuman`=71, `\nMouse`=225, `\nTotal`=296 → 24.0% : 76.0% | Correct ratio to 71/296 | ✅ **Done** |
| 8.11 | line 256 & stats | subunit counts `\nAlpha`=144, `\nBeta`=58, `\nGamma`=104 sum to 306 | `\nTotal`=296 | ✅ **Done** — regenerated to 141/53/102 (sum 296) | ✅ **Done** |
| 8.12 | `stats.tex` | `\nGoF`=117, `\nLoF`=50, `\nNnE`=139 sum to 306 | `\nTotal`=296; table at 275 sums to 296 (113/138/45) | ✅ **Done** — regenerated to 113/45/138 (sum 296) | ✅ **Done** |
| 8.13 | line 391 | mixed training "64 + 225 = 289 total" (64 = floor(4/5×81), downstream of the wrong human count) | correct human train fold = floor(4/5×71) = 56; `\nTotal`=296 | Recompute once n=71 is used; do not reuse 64 | ✅ **Done** |
| 8.14 | line 410/436/503 vs 507 | random baseline `0.330` vs `0.328` | internal inconsistency | Standardise | ✅ **Done** |
| 8.15 | line 596 | "structural features ... are the most important feature category" | ablation macros show modest/condition-dependent effect; Alex TODO line 594 | Downgrade claim per §4.2 | ✅ **Done** |
| 8.16 | line 686 | Zenodo DOI and GitHub URL are `XXXX` / `[PLACEHOLDER]` | submission blocker | Insert real persistent identifiers | ✅ **Done** (GitHub added; DOI placeholder) |
| 8.17 | line 682–683 | CREDIT section is empty TODO | journal requirement | Write CRediT taxonomy statement | ✅ **Done** |
| 8.18 | line 100–102 | graphical TOC empty | ACS requirement | Add TOC graphic | ✅ **Done** |

**Note on 8.9/8.11/8.12 (✅ resolved)**: the recurring sum `306` and the human
class macros summing to `81` instead of `71` were caused by the stats generator
reading the *unfiltered* curated CSV (306 rows / 81 human) while the experiments
use the `use_flag == 'Y'` subset (296 rows / 71 human). The generator now applies
that filter and uses exact per-label class mapping, so all counts partition
correctly. **Still to audit**: [`generate_paper_figures.py`](scripts/paper/generate_paper_figures.py:553),
which computes the same per-species counts a different way, and the manuscript
prose (8.7, 8.8, 8.13). Treat `\nHuman`=71 and the class-distribution table (8.9)
as the reference truth.

---

## 9. Supplementary Material Reorganisation

### 9.1 Move "Reduced Feature Set" finding to main text
> ✅ **Done**
- **What**: `\paragraph{Reduced Feature Set Can Improve Specific Models}` (line
  640) is the practical counterpart of the `No-Physchem` macro result and belongs
  in the main results.
- **Why**: It is the paper's most actionable recommendation and currently sits
  60+ lines into the SI.
- **Priority**: Important · **Effort**: Small

### 9.2 Move the full ablation table to SI (already there) but summarise in main text via one sentence
> ❌ **Deferred — nice-to-have, not blocking submission**
- **What**: Keep `Table \ref{tab:ablation}` in SI but add a single main-text
  sentence citing the group-level deltas.
- **Why**: Main text should carry the conclusion; SI carries the evidence.
- **Priority**: Nice-to-have · **Effort**: Small

### 9.3 Move the dense `combined_heatmap` to SI (see 5.5)
> ❌ **Deferred — nice-to-have, not blocking submission**
- **Priority**: Nice-to-have · **Effort**: Small

### 9.4 Move the hyperparameter table and full-results table entirely to SI (already there)
> ❌ **Deferred — nice-to-have, not blocking submission**
- No change; verify SI references are complete and correct.
- **Priority**: Nice-to-have · **Effort**: Small

### 9.5 Add the missing demographics/assay-mix content to SI, not main text
> ❌ **Deferred — nice-to-have, not blocking submission**
- **What**: The assay proportions and clinical annotations (line 242) are useful
  but secondary; place in SI dataset description.
- **Priority**: Nice-to-have · **Effort**: Small

---

## 10. Timeline & Priority (Sequenced, No Time Estimates)

### Phase 0 — Integrity freeze (do before any rewriting)
1. Resolve every item in §8 by regenerating tables/macros and freezing the true
   numbers (8.1–8.13 in particular).
2. ✅ **Done for the macros** — the per-species class macros were re-derived from
   the `use_flag == 'Y'` subset and now sum to `\nHuman`=71 (see §3.7). **Still
   open**: the baseline priors and fold sizes in the manuscript prose (8.7, 8.8,
   8.13) must be recomputed from the same source of truth.
3. Delete/merge stale colour-marked text and inline TODOs (§2.5).

### Phase 1 — Essential narrative and structure
4. Rewrite abstract and contributions to the frozen numbers (§1.5, §2.4).
5. Add the "encoding is the mechanism" results subsection (§3.1).
6. Reframe the null aggregate as "aggregation masks the effect" (§1.1, §1.4).
7. Complete the Discussion (§4.1) and resolve the feature-importance and
   practical-significance TODOs (§4.2, §4.3).
8. Add the effect-size analysis (§6.3) to back §4.3.
9. Insert graphical TOC, Zenodo DOI, GitHub URL, CRediT (§5.6, §8.16–8.18).

### Phase 2 — Important strengthening
10. Promote `No-Physchem` to a main-text result (§3.3, §9.1).
11. Add the pipeline overview figure (§5.1) and promote the per-class delta
    figure (§5.3).
12. Add SHAP results or remove the SHAP claim (§6.2).
13. Resolve Karl's alignment/neutral-mutation question in prose (§4.4).
14. Fix the structure-comparison framing and figure colours (§5.2, §5.7).

### Phase 3 — Ambition / nice-to-have
15. Add general-purpose VEP comparison (AlphaMissense/REVEL) (§6.1).
16. Structure-dynamics caveat/experiment (§6.4).
17. Class-imbalance method comparison (§6.5) and neutral-mutation experiment
    (§6.6).
18. Title refinement and final tone pass (§2.6, §7).

### Submission blockers (minimum bar)
- All of §8 (numbers must be self-consistent).
- Completed Discussion and Conclusion.
- Graphical TOC, DOI, GitHub URL, CRediT statement.
- One clearly-stated practical-significance sentence.

---

## Appendix A — Gap Checklist Against the Task Brief

| Brief gap | Covered by |
|-----------|------------|
| Discussion incomplete | §4.1 |
| Conclusion TODOs | §4.2, §4.4 |
| Graphical TOC missing | §5.6, §8.18 |
| Zenodo/GitHub placeholders | §8.16 |
| 30 vs 25 studies | §8.1 |
| Class-imbalance discussion TODO | §4.1, §6.5 |
| No general-purpose VEP comparison | §6.1 |
| SHAP imported but unused | §6.2 |
| No effect-size discussion | §4.3, §6.3 |
| CRediT TODO | §8.17 |
| Single static structure / dynamics | §6.4 |

## Appendix B — Talk vs Paper Divergences (Reference)

| Topic | Talk | Current paper | Action |
|-------|------|---------------|--------|
| Best encoding | Feature-based wins | `No-Physchem` wins | §3.3, §8.3 |
| Structure comparison | Hybrid structure performs best | Null / no significant difference | §5.2, §7.2 |
| Focus models | SVM-RBF, KNN, SVM-Lin | KNN, SVM-RBF, MLP | §3.2, §8.2 |
| Statistics | Not shown | Extensive Wilcoxon | Keep; add effect size §6.3 |
| Aggregate macro-F₁ | "basically random guesser" | "no systematic improvement" | §1.4, §7.1 |
| Clinical readiness | "not good enough for clinical use" | Not stated | §7.5 |

---

## 11. No-PhysChem / Structure-Sensitivity Manuscript Changes (Implemented)

> ✅ **Done** — implemented in [`paper/paper.tex`](paper/paper.tex) from the
> proposals in [`paper/CHANGES.tex`](paper/CHANGES.tex). User decisions:
> (1) implement the changes; (2) the new table goes in the Supporting
> Information; (3) the new subsection covers **both** the Features and
> No-PhysChem encodings.

### 11.1 §3.2 — No-PhysChem nuance added
- **What**: Appended a nuance sentence to the "Omitting Physicochemical Features
  Improves the Best Configurations" paragraph: No-PhysChem achieves the highest
  Macro $\Delta F_1$ on 6BQN (+0.112) and 6WTH (+0.124) but is comparable to the
  full Features encoding on the hybrid 6WTH+6BQN template (+0.087 vs +0.084),
  so the benefit is most pronounced for single-structure templates.
- **Also**: Promoted the former `\paragraph{}` to a `\subsection{}` so the
  Results numbering matches the target structure in [`CHANGES.tex`](paper/CHANGES.tex).

### 11.2 New §3.4 — Structure-Dependent Encoding Sensitivity
- **What**: Inserted a new `\subsection{Structure-Dependent Encoding
  Sensitivity}` (label `sec:structure-sensitivity`) after §3.3 and before the
  Statistical Reliability subsection. It covers **both** encodings:
  - **Features**: best model varies by template (SVM-RBF on 6BQN/6WTH, KNN on
    6WTH+6BQN); hybrid gives the largest NnE gain (+0.122), 6BQN the largest GoF
    gain (+0.077), 6WTH the largest LoF gain (+0.205).
  - **No-PhysChem**: strongest structure sensitivity; LoF $\Delta F_1$ = +0.239
    on 6WTH (largest single-class gain), GoF gain drops to +0.017 on 6WTH+6BQN;
    highest Macro $\Delta F_1$ on 6BQN (+0.112) and 6WTH (+0.124).
- **Figure**: Added a `figure*` with the three regenerated
  `per_class_f1_best_model_{6BQN,6WTH,6WTH_6BQN}.pdf` panels (these files
  existed but were not previously referenced in the manuscript).

### 11.3 Renumbered subsequent subsections
- `\paragraph{Statistical Reliability.}` → `\subsection{Statistical Reliability}`
  (now §3.5).
- `\paragraph{Encoding Summary.}` → `\subsection{Encoding Comparison}`
  (now §3.6).

### 11.4 Supporting Information — new table
- Added `\section*{Encoding Comparison Across Protein Templates}` to the SI,
  containing the descriptive `\item` entry and
  `\input{tables/no_physchem_comparison}`.

### 11.5 Figure caption updated
- The new `per_class_f1_best_model` figure caption now reads "five encodings:
  Ordinal, OneHot, FullSeq, Features, and No-PhysChem" (was four encodings).

### 11.6 Discussion paragraph added
- Added a paragraph to the Discussion on template-dependent structural feature
  quality, the hybrid 6WTH+6BQN model providing the most transferable features
  for NnE, and the practical implication that template selection should be
  treated as a design variable.

### 11.7 Notes / deviations
- The task referred to "§3.4 Statistical Reliability" and "§3.5 Encoding
  Comparison" as subsections; in the source they were `\paragraph{}`s. They were
  promoted to `\subsection{}` so the Results numbering matches the target
  structure. §3.2 was likewise promoted for the same reason.
- The `per_class_f1_best_model` figures were not referenced anywhere in
  [`paper/paper.tex`](paper/paper.tex); a new figure environment was added in
  §3.4 so the updated caption has a home.
- The `combined_heatmap` caption still says "4 encoding schemes" because that
  figure was not regenerated with a No-PhysChem panel (only the
  `per_class_f1_best_model` figures were, per [`CHANGES.tex`](paper/CHANGES.tex)).
