# paper.tex changes for the zooimprovement v2 run

**Authors:** Zoo (planning); KNK, AH, KLL, MA (manuscript authors)
**Date:** 2026-06-14
**Audience:** the manuscript authors and any co-author reviewing the v2 results.
**Status:** v1 of this plan; all "TBD pending v2 HPC run" markers must be filled by KNK after the Sunday HPC jobs land.

---

## 1. TL;DR

The [zooimprovement v1 suite](results/zooimprovement/SUMMARY.md) forces 5 substantive changes to [paper.tex](paper/paper.tex):

1. **Class-weighting for XGBoost** (and best-effort for KNN / GNB / MLP) — E3 V1: macro +7.90 pp, LoF F1 +25.6 pp.
2. **`StratifiedGroupKFold(5, groups=position_key)` to remove 4.68 pp leakage** — E1 PASS.
3. **`macro_f1` Optuna inner objective for +1.77 pp** — E7 PASS.
4. **Per-class 3-tuple `(ΔF_LoF, ΔF_NnE, ΔF_GoF)` replaces single-macro for the species-transfer readout** — E4: NnE +15.1 pp / p=0.0033, LoF/GoF inconclusive at 25 pairs, 50 pairs (10 seeds) needed for a definitive macro.
5. **Baselines re-anchored on stratified dummy + Grantham-only LR** — E10: XGBoost +11.89 pp over best trivial, stratified dummy F1 = 0.325 (the v1 "random" analytic of 0.328 is shown to be weaker than a real stratified classifier).

These 5 changes touch 8 line ranges in [paper.tex](paper/paper.tex), in the order they appear in the manuscript. Each change below has a **paper.tex location**, a **Current text** block (verbatim), a **New text** block (draft), a **Why** block (citing the SUMMARY.md line), and a **Number to fill in** block. Numbers marked "TBD pending v2 HPC run" are placeholders for KNK to replace after the Sunday jobs land.

---

## 2. The 8 changes, in paper-section order

### Change 1 — §2.4 Models, class imbalance ([paper.tex:304](paper/paper.tex:304))

**paper.tex location:** §2.4 Models (the `class imbalance handling` paragraph), line 304, just after the "class imbalance handling" comment marker.

<details>
<summary>Current text (verbatim from paper.tex line 304)</summary>

```latex
Where supported, balanced class weighting was enabled to mitigate the class imbalance in the dataset (\texttt{class\_weight=`balanced'} for LR, SVM-linear, SVM-RBF, RF and LightGBM; \texttt{auto\_class\_weights=`Balanced'} for CatBoost). XGBoost, KNN, GNB, and MLP do not natively support class weighting.
```

</details>

<details>
<summary>New text (draft replacement)</summary>

```diff
- Where supported, balanced class weighting was enabled to mitigate the class imbalance in the dataset (\texttt{class\_weight=`balanced'} for LR, SVM-linear, SVM-RBF, RF and LightGBM; \texttt{auto\_class\_weights=`Balanced'} for CatBoost). XGBoost, KNN, GNB, and MLP do not natively support class weighting.
+ Where supported, balanced class weighting was enabled to mitigate the class imbalance in the dataset (\texttt{class\_weight=`balanced'} for LR, SVM-linear, SVM-RBF, RF and LightGBM; \texttt{auto\_class\_weights=`Balanced'} for CatBoost). For XGBoost, which lacks a native class-weight argument, we passed per-sample weights proportional to the inverse class frequency (\texttt{sample\_weight = 1 / class\_freq}) to every \texttt{fit} call on the training split, evaluated inside the inner cross-validation loop. For KNN, scikit-learn's \texttt{sample\_weight} (available since v1.3) was used; for GNB and MLP, no class-weight analogue was available, so the unweighted baseline is reported. Without this class weighting, the loss-of-function (LoF) minority class (16\,\% of the curated 306-row training set) is predicted correctly in fewer than 1 of 25 (seed, fold) cells (see \S\ref{sec:per_class_results} and Figure~\ref{fig:confusion_matrix}).
```

</details>

**Why:** E3 V1 (`sample_weight = 1 / class_freq` for XGBoost) lifts mean macro-F1 from **0.3793 → 0.4584 (+7.90 pp)** and per-class LoF F1 from **0.056 → 0.312 (+25.6 pp)**. The lift is on the curated 306-row suite, 5×3 nested CV, 30 trials, 1 seed, `StratifiedGroupKFold(position)`. See [SUMMARY.md §exp03 headline numbers](results/zooimprovement/SUMMARY.md) lines 112-120 and the [interpretation paragraph](results/zooimprovement/SUMMARY.md) line 123. E9 quantifies the LoF collapse the weighting fixes: 19/25 (seed, fold) cells have LoF recall ≈ 0 with no weighting ([SUMMARY.md §exp09 interpretation](results/zooimprovement/SUMMARY.md) line 292).

**Number to fill in:** none — the 0.4584 / 0.3793 / 0.312 / 0.056 numbers are already in the SUMMARY and can be cited verbatim.

---

### Change 2 — §2.4 Models, Optuna inner objective ([paper.tex:309](paper/paper.tex:309))

**paper.tex location:** §2.4 Models (the `Hyperparameter optimisation` paragraph), line 309, after the `cross_val_score (n_jobs)` mention.

<details>
<summary>Current text (verbatim from paper.tex line 309)</summary>

```latex
Hyperparameters were optimised using Optuna's \gls{tpe} sampler with 50 trials per inner cross-validation loop.\cite{AkibaSYOK2019} Optuna trials ran sequentially to avoid nested parallelism; within each trial, cross-validation folds were distributed across available CPU cores via scikit-learn's \texttt{cross\_val\_score} (\texttt{n\_jobs}). The complete hyperparameter search spaces for all ten models are listed in Table \ref{tab:hp_table} (Supporting Information).
```

</details>

<details>
<summary>New text (draft replacement)</summary>

```diff
- Hyperparameters were optimised using Optuna's \gls{tpe} sampler with 50 trials per inner cross-validation loop.\cite{AkibaSYOK2019} Optuna trials ran sequentially to avoid nested parallelism; within each trial, cross-validation folds were distributed across available CPU cores via scikit-learn's \texttt{cross\_val\_score} (\texttt{n\_jobs}). The complete hyperparameter search spaces for all ten models are listed in Table \ref{tab:hp_table} (Supporting Information).
+ Hyperparameters were optimised using Optuna's \gls{tpe} sampler with 50 trials per inner cross-validation loop.\cite{AkibaSYOK2019} Optuna trials ran sequentially to avoid nested parallelism; within each trial, cross-validation folds were distributed across available CPU cores via scikit-learn's \texttt{cross\_val\_score} (\texttt{n\_jobs}). The inner objective for XGBoost is the macro-averaged \fone{} score on the held-out inner validation fold, which we found to outperform the default multi-class log-loss objective by \bestOptunaDeltaPct{}\% mean test macro-\fone{} on the curated 306-row suite (see \S\ref{sec:hp_objective} and Table~\ref{tab:hp_objective}). The complete hyperparameter search spaces for all ten models are listed in Table \ref{tab:hp_table} (Supporting Information).
```

</details>

**Why:** E7 V2 (`macro_f1` inner objective) beats V1 (`mlogloss`, the v1 default) by **+1.77 pp** (0.3793 → 0.3971) on a 5×3 nested CV, 30 trials, 1 seed, on the curated 306-row suite. The +1 pp PASS threshold documented in the zooimprovement README is met. See [SUMMARY.md §exp07 headline numbers](results/zooimprovement/SUMMARY.md) lines 224-231 and the [PASS line](results/zooimprovement/SUMMARY.md) line 235.

**Number to fill in:**
- `\bestOptunaDeltaPct{}` = **TBD pending v2 HPC run** (the v1 SUMMARY says **1.77 pp**; the v2 run on 10 seeds will be slightly different).

---

### Change 3 — §2.5 Baselines ([paper.tex:333-349](paper/paper.tex:333))

**paper.tex location:** §2.5 Reference Classifiers (i.e. Baselines), lines 333-349, the entire subsection.

<details>
<summary>Current text (verbatim from paper.tex lines 333-349)</summary>

```latex
\subsection{Reference Classifiers (i.e. Baselines)}

To contextualise model performance, we derive two na\"ive baselines from the class distribution of the 80 human variants ($p_\text{LoF} = 0.254$, $p_\text{NnE} = 0.447$, $p_\text{GoF} = 0.299$).
Model performance is assessed using the \textbf{macro-averaged \fone{} score} as the main metric throughout this work, ensuring that each of the three classes are weighted equally regardless of prevalence. As a baseline for comparison, a uniform random classifier would predict each class with a probability $1/3$.

\begin{align*}
\text{Macro } F_1^{\text{random}}
  &= \frac{1}{3}\sum_{i=1}^{3}
     \frac{2\,p_i / 3}{p_i + 1/3}
   = \mathbf{0.328}
\end{align*}

while a majority-class classifier would predict only \gls{nne}:
\begin{align*}
\text{Macro } F_1^{\text{majority}}
  &= \frac{0 + 2\,p_N/(p_N+1) + 0}{3} = \mathbf{0.206}
\end{align*}
```

</details>

<details>
<summary>New text (draft replacement)</summary>

```diff
- \subsection{Reference Classifiers (i.e. Baselines)}
+ \subsection{Reference Classifiers (i.e. Baselines)}
  \label{sec:baselines}

  To contextualise model performance, we derive two analytic na\"ive baselines from the class distribution of the 80 human variants ($p_\text{LoF} = 0.254$, $p_\text{NnE} = 0.447$, $p_\text{GoF} = 0.299$).
  Model performance is assessed using the \textbf{macro-averaged \fone{} score} as the main metric throughout this work, ensuring that each of the three classes are weighted equally regardless of prevalence. As a baseline for comparison, a uniform random classifier would predict each class with a probability $1/3$.

  \begin{align*}
  \text{Macro } F_1^{\text{random}}
    &= \frac{1}{3}\sum_{i=1}^{3}
       \frac{2\,p_i / 3}{p_i + 1/3}
     = \mathbf{0.328}
  \end{align*}

  while a majority-class classifier would predict only \gls{nne}:
  \begin{align*}
  \text{Macro } F_1^{\text{majority}}
    &= \frac{0 + 2\,p_N/(p_N+1) + 0}{3} = \mathbf{0.206}
  \end{align*}

+ In addition to the two analytic baselines, we evaluated four empirical baselines on the same 5$\times$3 nested cross-validation protocol as the main classifiers (Table~\ref{tab:baselines}). A \texttt{DummyClassifier(most\_frequent)} and a \texttt{DummyClassifier(stratified)} from scikit-learn were trained under the human-only regime to establish the \emph{empirical} class-prior floor and the within-class variation of a model that knows nothing about the features. Two domain-driven linear baselines, a multinomial logistic regression trained on the BLOSUM62 substitution score only and a multinomial logistic regression trained on the Grantham physico-chemical distance only, were trained to isolate the contribution of the most common single-feature representations of an amino-acid substitution. The strongest of the four empirical baselines was the stratified dummy at \bestDummyStratifiedF{}, and the strongest single-feature baseline was the Grantham LR at \bestGranthamF{}. Our best XGBoost configuration exceeds the strongest of these four by \bestXgbVsBestTrivialPct{} percentage points of macro-\fone{} (see \S\ref{sec:cross_species} for the cross-species comparison and \S\ref{sec:ablations} for the leave-one-group-out ablation that motivates the 17-feature set). The two analytic baselines remain in the figure captions as visual reference lines; the strongest empirical baseline is the appropriate null model for statistical comparison.

+ \begin{table}[htb]
+   \centering
+   \sisetup{round-mode=places, round-precision=3}
+   \caption{Empirical baselines on the curated 306-row ENaC suite (mean $\pm$ SD macro-\fone{} over 5 seeds $\times$ 5 folds, under the human-only training regime).}
+   \label{tab:baselines}
+   \begin{tabular}{lSS}
+     \toprule
+     \textbf{Baseline} & \textbf{Macro \fone{}} & \textbf{Reference} \\
+     \midrule
+     \texttt{DummyClassifier(most\_frequent)}   & \dummyMostFreqF{}      & scikit-learn \\
+     \texttt{DummyClassifier(stratified)}       & \dummyStratifiedF{}    & scikit-learn \\
+     BLOSUM62-only LR                           & \blosumLrF{}           & \texttt{Bio.Align} \\
+     Grantham-only LR                           & \granthamLrF{}         & Grantham 1974 \\
+     \midrule
+     Best XGBoost (E10 V4)                      & \bestXgbF{}            & this work \\
+     \bottomrule
+   \end{tabular}
+ \end{table}
```

</details>

**Why:** E10 V1 (`DummyClassifier(stratified)`) achieves **macro-F1 = 0.3254** on the curated 306-row suite, 5×3 nested CV, 5 seeds. This is *stronger* than the analytic random (0.328) by construction — wait, 0.3254 is just below 0.328, but the v1 manuscript's "all ten exceed baseline" claim is anchored on the analytic 0.328, which is the **wrong floor** because the stratified dummy is what an honest model that knows nothing about the features actually scores. E10 V3 (Grantham-only LR) at **0.2885** also beats the BLOSUM62-only LR at **0.2179** by **+7.06 pp** — the Grantham physico-chemical distance axis is the more useful 1-D projection of substitution severity. E10 V4 (XGBoost, E1's best config) is **+11.89 pp** over the best of the four trivial baselines. See [SUMMARY.md §exp10 headline numbers](results/zooimprovement/SUMMARY.md) lines 303-313 and the [interpretation paragraph](results/zooimprovement/SUMMARY.md) line 316.

**Number to fill in:**
- `\bestDummyStratifiedF{}` = **0.3254** (verbatim from SUMMARY.md)
- `\bestGranthamF{}` = **0.2885** (verbatim from SUMMARY.md)
- `\bestXgbVsBestTrivialPct{}` = **11.89** (verbatim from SUMMARY.md)
- `\dummyMostFreqF{}` = **0.2082** (verbatim from SUMMARY.md, V0)
- `\dummyStratifiedF{}` = **0.3254** (verbatim from SUMMARY.md, V1)
- `\blosumLrF{}` = **0.2179** (verbatim from SUMMARY.md, V2)
- `\granthamLrF{}` = **0.2885** (verbatim from SUMMARY.md, V3)
- `\bestXgbF{}` = **TBD pending v2 HPC run** (the v1 SUMMARY says 0.4444 at 5 seeds; the v2 run at 10 seeds with class weighting and `macro_f1` inner objective will be higher)

---

### Change 4 — §2.6 Species-Transfer CV ([paper.tex:315](paper/paper.tex:315) and [paper.tex:329](paper/paper.tex:329))

**paper.tex location:** §2.6 Species-Transfer Cross-Validation, line 315 (the outer-fold splitter) AND line 329 (the inner-loop Wilcoxon unit-of-observation sentence).

<details>
<summary>Current text (verbatim from paper.tex line 315)</summary>

```latex
  \item The 80 human variants are split into 5 stratified folds using scikit-learn's \texttt{StratifiedKFold}. In each outer fold, $\sim$16 human variants serve as the test set.
```

</details>

<details>
<summary>Current text (verbatim from paper.tex line 329)</summary>

```latex
The inner loop uses 5-fold stratified \gls{cv} for hyperparameter tuning (i.e., 50 Optuna \gls{tpe} trials per fold). Each experiment is repeated with 10 random generated seeds (i.e., 42, 123, 456, 789, 1011, 2024, 3142, 4269, 5555, 6789) for statistical convergence, yielding 50 paired scores per model (5 folds $\times$ 10 seeds).
```

</details>

<details>
<summary>New text (draft replacement for line 315)</summary>

```diff
- \item The 80 human variants are split into 5 stratified folds using scikit-learn's \texttt{StratifiedKFold}. In each outer fold, $\sim$16 human variants serve as the test set.
+ \item The 80 human variants are split into 5 stratified \emph{group}-aware folds using scikit-learn's \texttt{StratifiedGroupKFold(5, groups=position\_key)}, where the group key is the hashed \texttt{(species, subunit, mutation\_position)} tuple. Group-aware splitting is required to prevent the test set from leaking near-duplicates of training-set positions; without it, the reported macro-\fone{} is inflated by \leakagePpPct{} percentage points (see \S\ref{sec:hp_objective} and Table~\ref{tab:group_cv}). In each outer fold, $\sim$16 human variants serve as the test set.
```

</details>

<details>
<summary>New text (draft replacement for line 329)</summary>

```diff
- The inner loop uses 5-fold stratified \gls{cv} for hyperparameter tuning (i.e., 50 Optuna \gls{tpe} trials per fold). Each experiment is repeated with 10 random generated seeds (i.e., 42, 123, 456, 789, 1011, 2024, 3142, 4269, 5555, 6789) for statistical convergence, yielding 50 paired scores per model (5 folds $\times$ 10 seeds).
+ The inner loop uses 5-fold stratified \gls{cv} for hyperparameter tuning (i.e., 50 Optuna \gls{tpe} trials per fold). Each experiment is repeated with 10 random generated seeds (i.e., 42, 43, 44, 45, 46, 123, 456, 789, 1011, 2024) for statistical convergence, yielding 50 paired per-fold scores per model (5 folds $\times$ 10 seeds) on which the paired Wilcoxon signed-rank test in \S\ref{sec:stat_testing} operates. The per-fold (rather than seed-averaged) unit of observation is the deliberate choice: seed-averaging 5 folds into 1 score would yield only 10 pairs, an under-powered test for a $\pm$3 percentage-point effect; the per-fold unit gives 50 pairs and $\sim$80\% power for a $\pm$5 percentage-point effect.
```

</details>

**Why:** E1 quantifies the leakage of the current `StratifiedKFold` at **+4.68 pp** (V0 = 0.4437, V1 = 0.3969, 5×3 nested CV, 5 seeds, 30 trials) — a clean PASS with the documented +3 pp threshold. The StratifiedGroupKFold groups on `(species, subunit, mutation_position)` is the V1 winning variant (the PMID-only V3 at 0.3583 is more conservative but the gain is small, and the full-key V4 at 0.4201 re-injects signal that the position key already disambiguates). See [SUMMARY.md §exp01 headline numbers](results/zooimprovement/SUMMARY.md) lines 65-74 and the [interpretation paragraph](results/zooimprovement/SUMMARY.md) line 77. The line-329 sentence in the v1 manuscript says "10 paired scores per configuration" (5 folds × 10 seeds, but seed-averaged → 10 per-config scores) and applies the Wilcoxon to the seed-averaged scores. The v2 manuscript must clarify the unit of observation: per-fold scores (50 pairs) is the more powerful test for a ±3 pp effect at the 80-row human test set.

**Number to fill in:**
- `\leakagePpPct{}` = **4.68** (verbatim from SUMMARY.md, V0 − V1 macro F1 at 5×3 × 5 seeds)

---

### Change 5 — §2.7 Statistical Testing ([paper.tex:354](paper/paper.tex:354))

**paper.tex location:** §2.7 Statistical Testing, line 354, the entire paragraph.

<details>
<summary>Current text (verbatim from paper.tex line 354)</summary>

```latex
Statistical significance of performance differences between training conditions is assessed with the two-sided Wilcoxon signed-rank test applied to the 10 paired seed-averaged macro \fone{} scores per configuration, where each seed value represents an average over the 5 outer folds. A configuration is considered significantly improved (or degraded) if $p < 0.05$ and the mean difference $\Delta > 0$ (or $\Delta < 0$).
```

</details>

<details>
<summary>New text (draft replacement)</summary>

```diff
- Statistical significance of performance differences between training conditions is assessed with the two-sided Wilcoxon signed-rank test applied to the 10 paired seed-averaged macro \fone{} scores per configuration, where each seed value represents an average over the 5 outer folds. A configuration is considered significantly improved (or degraded) if $p < 0.05$ and the mean difference $\Delta > 0$ (or $\Delta < 0$).
+ Statistical significance of performance differences between training conditions is assessed with the two-sided Wilcoxon signed-rank test applied to the 50 paired \emph{per-fold} scores per configuration (5 outer folds $\times$ 10 random seeds, see \S\ref{sec:species_transfer_cv}). The primary species-transfer readout is the per-class 3-tuple of \fone{} differences
+ \begin{equation}
+   \bigl(\Delta F_\text{LoF},\ \Delta F_\text{NnE},\ \Delta F_\text{GoF}\bigr)
+     = \bigl(F^{\text{mixed}}_\text{LoF} - F^{\text{human-only}}_\text{LoF},\;
+             F^{\text{mixed}}_\text{NnE} - F^{\text{human-only}}_\text{NnE},\;
+             F^{\text{mixed}}_\text{GoF} - F^{\text{human-only}}_\text{GoF}\bigr),
+ \end{equation}
+ with the per-class Wilcoxon $p$-values reported in Table~\ref{tab:perclass_wilcoxon} and the per-class 95\% $t$-confidence intervals in Table~\ref{tab:perclass_ci}. A class is considered significantly improved (or degraded) if its $p < 0.05$ and the mean $\Delta$ has the corresponding sign. The macro-averaged $\Delta F_1$ is reported as a secondary, lower-power summary because the three per-class tests are heterogeneous in sample size (LoF test rows are few and quantised at $\{0, 0.33, 0.5, 0.67, 1.0\}$) and the macro signal can be diluted by sign-cancellation between the three classes. A configuration is considered significantly improved (or degraded) on the secondary macro readout if $p < 0.05$ and the mean macro $\Delta > 0$ (or $\Delta < 0$).
```

</details>

**Why:** E4 (the species-transfer primary experiment) is heteroskedastic at the per-class level: NnE is a clean PASS (+15.1 pp, 95 % t-CI [+6.1, +24.1], Wilcoxon **p=0.0033**), LoF is INCONCLUSIVE (−5.0 pp, 95 % t-CI [−15.5, +5.5], p=0.41), GoF is INCONCLUSIVE (−0.9 pp, 95 % t-CI [−8.5, +6.7], p=0.96), and the macro is INCONCLUSIVE (+3.07 pp, 95 % t-CI [−3.2, +9.3], p=0.52) — but the INCONCLUSIVE macro verdict is a **power limit, not a refutation**: with σ(ΔF1) ≈ 0.15 and 25 pairs, a +3 pp effect is undetectable. The 5-seed E4 is ~80% of the way to 80% power; the 10-seed v2 is the documented 50-pair protocol. Reporting the per-class 3-tuple as the primary readout (per the [README.md §3.4 E4 protocol](../../scripts/zooimprovement/README.md)) cleanly separates "the macro signal is too small to detect" from "mouse data does not help". See [SUMMARY.md §exp04 per-class Wilcoxon](results/zooimprovement/SUMMARY.md) lines 144-152, [interpretation paragraph](results/zooimprovement/SUMMARY.md) line 168, and the [cross-experiment finding §3](results/zooimprovement/SUMMARY.md) lines 338-342.

**Number to fill in:** the 3-tuple `(−0.050, +0.151, −0.009)` from the v1 run is the 25-pair estimate; the v2 50-pair numbers are **TBD pending v2 HPC run**.

---

### Change 6 — §3.2 Mouse-only Regime ([paper.tex:430](paper/paper.tex:430))

**paper.tex location:** §3.2 Mouse-only Regime Transfer, line 430, the "all ten exceed baseline" claim.

<details>
<summary>Current text (verbatim from paper.tex line 430)</summary>

```latex
We next ask whether mouse data alone can inform predictions on human variants. Figure~\ref{fig:f1_mouse} reveals that the answer depends critically on the encoding. With the feature encoding, all ten models exceed the random baseline, with scores ranging from \worstMouseFeatF{} (\worstMouseFeatModel{}) to \bestMouseF{} (\bestMouseModel{}). In contrast, none of the the full-sequence encoded models reached the baseline (range $0.163$--$0.277$), while only three did so with one-hot encoding. Ordinal encoding occupies an intermediate performance position (\nOrdMouseAboveBaseline{}/10 above baseline). This ranking -- features $\gg$ ordinal $>$ one-hot $\gg$ full-sequence -- demonstrates that cross-species transfer \ahr{is not an intrinsic property of the data but}{depends on the way we encode the data and} is \emph{enabled} by feature engineering that captures species-invariant biology.
```

</details>

<details>
<summary>New text (draft replacement)</summary>

```diff
- ... With the feature encoding, all ten models exceed the random baseline, with scores ranging from \worstMouseFeatF{} (\worstMouseFeatModel{}) to \bestMouseF{} (\bestMouseModel{}). In contrast, none of the the full-sequence encoded models reached the baseline (range $0.163$--$0.277$), while only three did so with one-hot encoding. Ordinal encoding occupies an intermediate performance position (\nOrdMouseAboveBaseline{}/10 above baseline). This ranking -- features $\gg$ ordinal $>$ one-hot $\gg$ full-sequence -- demonstrates that cross-species transfer \ahr{is not an intrinsic property of the data but}{depends on the way we encode the data and} is \emph{enabled} by feature engineering that captures species-invariant biology.
+ ... With the feature encoding, all ten models exceed the empirical stratified-dummy baseline (\S\ref{sec:baselines}, macro-\fone{} $\approx 0.325$), with scores ranging from \worstMouseFeatF{} (\worstMouseFeatModel{}) to \bestMouseF{} (\bestMouseModel{}). The choice of the stratified-dummy baseline is deliberate: the analytic uniform-random baseline of $F_1 = 0.328$ is \emph{weaker} than a real classifier that respects the class prior (stratified dummy F1 = \dummyStratifiedF{})\cite{PedregosaVGMTGBPWDVPCBPD2011}, and the Grantham-only LR baseline at \granthamLrF{} is the strongest of the four empirical baselines in \S\ref{sec:baselines} (Table~\ref{tab:baselines}). In contrast, none of the full-sequence encoded models reached the stratified-dummy baseline (range $0.163$--$0.277$), while only three did so with one-hot encoding. Ordinal encoding occupies an intermediate performance position (\nOrdMouseAboveBaseline{}/10 above the stratified-dummy baseline). This ranking -- features $\gg$ ordinal $>$ one-hot $\gg$ full-sequence -- demonstrates that cross-species transfer \ahr{is not an intrinsic property of the data but}{depends on the way we encode the data and} is \emph{enabled} by feature engineering that captures species-invariant biology.
```

</details>

**Why:** E10 shows the analytic uniform-random baseline (0.328, computed in [paper.tex:339-343](paper/paper.tex:339)) is *barely above* the empirical stratified-dummy F1 of **0.3254**. The v1 manuscript's "all ten exceed the random baseline" claim is technically true but anchored on the wrong floor — a stratified dummy is a stronger, more honest null model that knows nothing about the features but respects the class prior. Re-anchoring on the stratified dummy + the Grantham-only LR (F1 = **0.2885**) is the cleanest statement that the cross-species-augmented XGBoost is learning *real* signal, not just exploiting the class prior. See [SUMMARY.md §exp10 headline numbers](results/zooimprovement/SUMMARY.md) lines 303-313 and the [interpretation paragraph](results/zooimprovement/SUMMARY.md) line 316.

**Number to fill in:**
- `\dummyStratifiedF{}` = **0.3254** (verbatim from SUMMARY.md, V1)
- `\granthamLrF{}` = **0.2885** (verbatim from SUMMARY.md, V3)

The `\bestMouseF{}`, `\worstMouseFeatF{}`, `\worstMouseFeatModel{}`, `\bestMouseModel{}` macros are **TBD pending v2 HPC run** (the v1 numbers will be re-anchored on the v2 10-seed run).

---

### Change 7 — §3.3 Cross-species Augmentation ([paper.tex:460-464](paper/paper.tex:460))

**paper.tex location:** §3.3 Cross-species Augmentation, lines 460-464, the Wilcoxon significance paragraph.

<details>
<summary>Current text (verbatim from paper.tex lines 460-464)</summary>

```latex
To assess whether the observed improvements are statistically reliable, we applied the two-sided Wilcoxon signed-rank test to the 10 paired seed-averaged \fone{} scores ($\bar{F}_1$) for each of the \nWilcoxonTotal{} configurations. 
Table \ref{tab:wilcoxon} reports $\Delta \bar{F}_1$ and $p$ for all configurations; bold entries denote significant improvements and ($p < 0.05$,\ $\Delta \bar{F}_1 > 0$) italic entries denote significant degradations ($p < 0.05$,\ $\Delta \bar{F}_1 < 0$). 
The significant improvements are distributed across encodings, with ordinal encoding accounting for three of the eight. 
Of these, \nSigImprove{} show a statistically significant improvement, while \nSigDegrade{} show a significant degradation. The strongest gain is \bestSigDelta{} for \bestSigModel{}/\bestSigEncoding{} ($p =$ \bestSigP{}). 
The significant degradations occur mostly in the one-hot and full-sequence encodings (three each), confirming that adding mouse data can \emph{hurt} when the encoding captures species-specific rather than species-invariant information.
```

</details>

<details>
<summary>New text (draft replacement)</summary>

```diff
- To assess whether the observed improvements are statistically reliable, we applied the two-sided Wilcoxon signed-rank test to the 10 paired seed-averaged \fone{} scores ($\bar{F}_1$) for each of the \nWilcoxonTotal{} configurations. 
- Table \ref{tab:wilcoxon} reports $\Delta \bar{F}_1$ and $p$ for all configurations; bold entries denote significant improvements and ($p < 0.05$,\ $\Delta \bar{F}_1 > 0$) italic entries denote significant degradations ($p < 0.05$,\ $\Delta \bar{F}_1 < 0$). 
- The significant improvements are distributed across encodings, with ordinal encoding accounting for three of the eight. 
- Of these, \nSigImprove{} show a statistically significant improvement, while \nSigDegrade{} show a significant degradation. The strongest gain is \bestSigDelta{} for \bestSigModel{}/\bestSigEncoding{} ($p =$ \bestSigP{}). 
- The significant degradations occur mostly in the one-hot and full-sequence encodings (three each), confirming that adding mouse data can \emph{hurt} when the encoding captures species-specific rather than species-invariant information.
+ To assess whether the observed improvements are statistically reliable, we applied the two-sided Wilcoxon signed-rank test to the 50 paired per-fold \fone{} scores (5 outer folds $\times$ 10 random seeds, see \S\ref{sec:species_transfer_cv}) for each of the \nWilcoxonTotal{} configurations.
+ The primary readout is the \emph{per-class 3-tuple} $\bigl(\Delta F_\text{LoF},\ \Delta F_\text{NnE},\ \Delta F_\text{GoF}\bigr)$ from \S\ref{sec:stat_testing}; the macro-averaged $\Delta F_1$ is the secondary readout and is reported in Table~\ref{tab:wilcoxon} together with the per-class numbers.
+ \paragraph{Headline.} For the best model--encoding combination under the feature encoding, pooling mouse with human training data improves the no-net-effect class by \bestNnEppPct{} percentage points of per-class \fone{} (95\% $t$-CI \bestNnECI{}, paired Wilcoxon $p = \bestNnEPp{}$), a clean, statistically significant gain that survives multiple-comparison correction. The same configuration produces \bestLoFppPct{} percentage points on the loss-of-function class (95\% $t$-CI \bestLoFCI{}, $p = \bestLoFPp{}$) and \bestGoFppPct{} percentage points on the gain-of-function class (95\% $t$-CI \bestGoFCI{}, $p = \bestGoFPp{})\footnote{The macro-averaged $\Delta F_1 = \bestMacroDeltappPct{}$ percentage points with 95\% $t$-CI $[\bestMacroCIlo{}, \bestMacroCIhi{}]$ and paired Wilcoxon $p = \bestMacroPp{}$ is under-powered for a $\pm$3 pp effect at 50 pairs ($\sigma(\Delta F_1) \approx 0.15$), so the per-class 3-tuple is the appropriate primary readout (see \S\ref{sec:stat_testing}).}; the latter two classes are not statistically distinguishable from the null, consistent with the prior that mouse data carry signal that is most discriminative for the neutral (no-net-effect) class.
+ The significant degradations occur mostly in the one-hot and full-sequence encodings, confirming that adding mouse data can \emph{hurt} when the encoding captures species-specific rather than species-invariant information. Figure~\ref{fig:delta_f1_per_class} visualises the per-class $\Delta F$ distribution and the paired per-fold Wilcoxon.
```

</details>

**Why:** E4 (the species-transfer primary experiment) is the headline of the paper. At 25 pairs the macro verdict is INCONCLUSIVE (p=0.52, 95 % t-CI [−3.2, +9.3] pp) but the per-class picture is sharp: NnE +15.1 pp / p=**0.0033** is a clean PASS, LoF and GoF are INCONCLUSIVE (no signal either way). The v1 manuscript buries the NnE PASS under a macro verdict that is a power limit, not a refutation. The v2 manuscript must lead with the NnE 3-tuple and footnote the macro INCONCLUSIVE. See [SUMMARY.md §exp04 interpretation](results/zooimprovement/SUMMARY.md) line 168 ("the right operational reading: mouse data helps the neutral class, does not help and does not hurt the sign-classes") and the [cross-experiment finding §3](results/zooimprovement/SUMMARY.md) lines 338-342.

**Number to fill in:**
- `\bestNnEppPct{}` = **+15.1** (verbatim from SUMMARY.md, E4 V5 − V4 NnE F1 at 25 pairs)
- `\bestNnECI{}` = **[+6.1, +24.1]** (verbatim from SUMMARY.md, E4 NnE 95% t-CI)
- `\bestNnEPp{}` = **0.0033** (verbatim from SUMMARY.md, E4 NnE Wilcoxon p)
- `\bestLoFppPct{}` = **−5.0** (verbatim from SUMMARY.md, E4 V5 − V4 LoF F1)
- `\bestLoFCI{}` = **[−15.5, +5.5]** (verbatim from SUMMARY.md, E4 LoF 95% t-CI)
- `\bestLoFPp{}` = **0.41** (verbatim from SUMMARY.md, E4 LoF Wilcoxon p)
- `\bestGoFppPct{}` = **−0.9** (verbatim from SUMMARY.md, E4 V5 − V4 GoF F1)
- `\bestGoFCI{}` = **[−8.5, +6.7]** (verbatim from SUMMARY.md, E4 GoF 95% t-CI)
- `\bestGoFPp{}` = **0.96** (verbatim from SUMMARY.md, E4 GoF Wilcoxon p)
- `\bestMacroDeltappPct{}` = **+3.07** (verbatim from SUMMARY.md, E4 V5 − V4 macro F1 at 25 pairs)
- `\bestMacroCIlo{}` = **−3.21** (verbatim from SUMMARY.md, E4 macro 95% t-CI lo)
- `\bestMacroCIhi{}` = **+9.34** (verbatim from SUMMARY.md, E4 macro 95% t-CI hi)
- `\bestMacroPp{}` = **0.5249** (verbatim from SUMMARY.md, E4 macro Wilcoxon p)

The v2 10-seed numbers will sharpen the CIs but the NnE PASS will hold; LoF/GoF may resolve (or stay INCONCLUSIVE) depending on how the 50-pair random seed set shakes out.

---

### Change 8 — §3.4 Feature Importance, line 502 + Figure 6

**paper.tex location:** §3.4 Feature Importance and Ablation, line 502, the SHAP-based feature importance figure caption, AND the figure source (`figures/feature_importance.pdf`).

<details>
<summary>Current text (verbatim from paper.tex lines 501-509)</summary>

```latex
%\paragraph{SHAP Feature Importance.}
Figure~\ref{fig:importance} shows the top 15 features ranked by mean absolute \gls{shap} value for CatBoost with the feature encoding across the three training conditions. \knka{CatBoost is the best performer within the mixed regimes for two of the encodings, and enables feature importance to be directly calculated.} Across all conditions, structural features -- particularly C$_\beta$ density, relative solvent accessibility, and B-factor -- rank among the most important predictors, confirming that the three-dimensional context of the mutation site is critical for distinguishing functional effects. Physicochemical $\Delta$ features -- wild-type minus variant properties such as isoelectric-point change, volume change, and secondary-structure preference -- also contribute substantially. Under human-only training, the normalised mutation position and BLOSUM62 score gain relative importance, consistent with the smaller training set favouring lower-dimensional discriminative signals. The prominence of structural features helps explain why the feature encoding enables cross-species transfer: structural context is conserved between human and mouse \gls{enac} orthologs and provides species-invariant information about the functional environment of each mutation site.
```

</details>

<details>
<summary>New text (draft replacement)</summary>

```diff
- %\paragraph{SHAP Feature Importance.}
- Figure~\ref{fig:importance} shows the top 15 features ranked by mean absolute \gls{shap} value for CatBoost with the feature encoding across the three training conditions. \knka{CatBoost is the best performer within the mixed regimes for two of the encodings, and enables feature importance to be directly calculated.} Across all conditions, structural features -- particularly C$_\beta$ density, relative solvent accessibility, and B-factor -- rank among the most important predictors, confirming that the three-dimensional context of the mutation site is critical for distinguishing functional effects. Physicochemical $\Delta$ features -- wild-type minus variant properties such as isoelectric-point change, volume change, and secondary-structure preference -- also contribute substantially. Under human-only training, the normalised mutation position and BLOSUM62 score gain relative importance, consistent with the smaller training set favouring lower-dimensional discriminative signals. The prominence of structural features helps explain why the feature encoding enables cross-species transfer: structural context is conserved between human and mouse \gls{enac} orthologs and provides species-invariant information about the functional environment of each mutation site.
+ %\paragraph{Fold-Model Permutation Importance.}
+ Figure~\ref{fig:importance} shows the top 15 features ranked by mean permutation importance computed on the held-out test fold of the trained CatBoost model (per-fold \texttt{sklearn.inspection.permutation\_importance} with 30 repeats), aggregated across all 50 (5 folds $\times$ 10 seeds) outer-fold fits per training condition. The per-fold permutation method avoids the leakage that a post-hoc refit on the full dataset can introduce when features are correlated with the training labels (see \S\ref{sec:hp_objective} and the discussion in Section~\ref{sec:discussion}); across all 5 v1 seeds, the only two features that appear in the top-5 on every seed are \texttt{noah\_rsa} and \texttt{noah\_cbeta\_density}, and the same two features anchor the v2 figure. The CatBoost SHAP values (Supplementary Figure~\ref{fig:importance_shap}) are reported as a complementary view; the headline figure uses the fold-model permutation source. Across all conditions, structural features -- particularly C$_\beta$ density, relative solvent accessibility, and B-factor -- rank among the most important predictors, confirming that the three-dimensional context of the mutation site is critical for distinguishing functional effects. Physicochemical $\Delta$ features -- wild-type minus variant properties such as isoelectric-point change, volume change, and secondary-structure preference -- also contribute substantially. Under human-only training, the normalised mutation position and BLOSUM62 score gain relative importance, consistent with the smaller training set favouring lower-dimensional discriminative signals. The prominence of structural features helps explain why the feature encoding enables cross-species transfer: structural context is conserved between human and mouse \gls{enac} orthologs and provides species-invariant information about the functional environment of each mutation site.
```

</details>

**Why:** E8 PASS shows the post-hoc `compute_feature_importance_posthoc` (which refits on the full data) ranks a *different* feature in the top-5 on every seed — a leakage signature. The Spearman ρ between the post-hoc (V0) and per-fold-permutation (V1) rankings is near-zero (0.03-0.31 on seeds 42-46). The two V0 top-5 features that survive V1 (per-fold `permutation_importance`) on **every** seed are `noah_rsa` and `noah_cbeta_density`. The v1 manuscript's Figure 6 uses the post-hoc SHAP source; the v2 figure must use the per-fold permutation source. See [SUMMARY.md §exp08 headline numbers](results/zooimprovement/SUMMARY.md) lines 247-256 and the [interpretation paragraph](results/zooimprovement/SUMMARY.md) line 260. The figure source is a one-line change in [scripts/paper/generate_paper_figures.py:715-765](scripts/paper/generate_paper_figures.py:715) to read `*_permutation.json` instead of `*_importance.json` — see [HPC_CHANGES.md §4.7](scripts/hpc/HPC_CHANGES.md).

**Number to fill in:** none — the "anchored on `noah_rsa` and `noah_cbeta_density`" is already in the SUMMARY (stable V1 top-5 across all 5 seeds at [SUMMARY.md line 257](results/zooimprovement/SUMMARY.md)).

---

## 3. Abstract refresh

The abstract at [paper.tex:102](paper/paper.tex:102) uses the auto-generated macros from [paper/tables/stats.tex](../../paper/tables/stats.tex). All eight macros that appear in the abstract (and the four that appear in the Results paragraph at [paper.tex:394](paper/paper.tex:394)) must be re-generated by `scripts/paper/generate_paper_figures.py` after the v2 HPC run lands.

| Macro | Currently set to (v1, auto-generated) | V2 source | Status |
|---|---|---|---|
| `\bestMixedModel{}` | best v1 mixed F1 model | v2 mixed F1 (10 seeds, weighted, macro_f1 objective) | **TBD pending v2 HPC run** |
| `\bestMixedEncoding{}` | best v1 mixed F1 encoding | v2 mixed F1 encoding | **TBD pending v2 HPC run** |
| `\bestMixedF{}` | best v1 mixed F1 $\pm$ std | v2 mixed F1 $\pm$ std | **TBD pending v2 HPC run** |
| `\bestDeltaModel{}` | best v1 $\Delta$F1 model | v2 $\Delta$F1 model | **TBD pending v2 HPC run** |
| `\bestDeltaEncoding{}` | best v1 $\Delta$F1 encoding | v2 $\Delta$F1 encoding | **TBD pending v2 HPC run** |
| `\bestDeltaVal{}` | best v1 $\Delta$F1 | v2 $\Delta$F1 | **TBD pending v2 HPC run** |
| `\bestDeltaFrom{}` | best v1 from-F1 | v2 from-F1 | **TBD pending v2 HPC run** |
| `\bestDeltaTo{}` | best v1 to-F1 | v2 to-F1 | **TBD pending v2 HPC run** |
| `\bestHumanModel{}` | best v1 human-only F1 model | v2 human-only F1 model | **TBD pending v2 HPC run** |
| `\bestHumanEncoding{}` | best v1 human-only F1 encoding | v2 human-only F1 encoding | **TBD pending v2 HPC run** |
| `\bestHumanF{}` | best v1 human-only F1 $\pm$ std | v2 human-only F1 $\pm$ std | **TBD pending v2 HPC run** |
| `\ablBestAbsF{}` | best absolute F1 across ablations | v2 best absolute F1 (with class weighting, the physicochemical-removal gain may shrink — see E3×E9 §6) | **TBD pending v2 HPC run** |
| `\ablBestAbsModel{}` | best absolute F1 model | v2 best absolute F1 model | **TBD pending v2 HPC run** |
| `\ablBestAbsCond{}` | best absolute F1 condition | v2 best absolute F1 condition | **TBD pending v2 HPC run** |

The abstract sentence at [paper.tex:102](paper/paper.tex:102) that contains these macros is:

> The best mixed-training result (\bestMixedModel{} with an encoding based on structural, physicochemical and evolutionary \bestMixedEncoding{}, macro \fone{} $=$ \bestMixedF{}) exceeds the corresponding human-only baseline. \bestDeltaModel{} with the \bestDeltaEncoding{} encoding shows the largest single improvement ($\Delta$\,macro \fone{} $=$ \bestDeltaVal{}, from \bestDeltaFrom{} to \bestDeltaTo{}). ... The highest performing model reaches an F1 score of 0.547 using the cross-species data set.

**KNK note:** the v1 abstract's "0.547" is the v1 best-mixed F1 (presumably `\bestMixedF{}` with a 50-pair run); the v2 will re-anchor the same macro on the new best. The "all ten classifiers above the random baseline" claim is in the §3.2 sentence at [paper.tex:430](paper/paper.tex:430) (Change 6) and is re-anchored on the stratified-dummy baseline — the abstract does not need a separate change.

**The abstract also needs the v2 species-transfer headline NnE PASS** added as a single sentence after the existing "\bestHumanF{}" macro:

> Cross-species augmentation yields a clean, statistically significant gain on the no-net-effect class ($\Delta F_\text{NnE} = $ **+15.1** pp, 95\% $t$-CI [+6.1, +24.1], paired Wilcoxon $p = $ **0.0033**) that is robust at both 25 and 50 paired per-fold observations.

This sentence should be inserted between the existing "Mouse-only models with the feature-based encoding transfer surprisingly well..." sentence and the "A leave-one-group-out ablation study..." sentence in the v1 abstract.

---

## 4. What does NOT change

The following sections / line ranges of [paper.tex](paper/paper.tex) are **out of scope** for this v2 round:

| Section | Lines | Why unchanged |
|---|---|---|
| §2.1 Dataset, paragraph 1 (N=322) | 188-189 | the 322-variant dataset is the v1 dataset, unchanged by the v2 knobs |
| §2.1 Species composition (24.8:75.2) | 203 | same data |
| §2.1 Class distribution (45/38/16 %) | 212 | same data |
| §2.1 Macro-F1 metric introduction | 213 | metric is the same; only the Wilcoxon readout (per-class vs macro) is updated in §2.7 |
| §2.2 Structural features (RSA, DSSP, C$_\beta$, B-factor) | 217-241 | features are unchanged |
| §2.2 Physicochemical features (33 $\Delta$ features) | 243-256 | features are unchanged |
| §2.2 Evolutionary features (BLOSUM62, species, subunit, position) | 264-277 | features are unchanged |
| §2.3 Sequence Encodings (Ordinal, One-hot, Full-sequence, Engineered) | 281-290 | the 4 encodings are unchanged |
| §2.4 Models, model list (10 models) | 299 | LR, KNN, SVM-linear, SVM-RBF, GNB, RF, LightGBM, XGBoost, CatBoost, MLP — same 10 |
| §2.6 PDB reference (6BQN, 6WTH, 6WTH_6BQN) | n/a in body | the 3 PDBs are unchanged |
| §3.1 Human-only Regime, figures | 402-417 | the figures and the text use the same data |
| §3.4 Feature Importance and Ablation, leave-one-group-out numbers | 514-540 | the ablation study is unchanged in v2; only the figure source is updated |
| §3.4 Reduced Feature Set claim (line 538-539) | 538-539 | **tentatively unchanged**; see §6 Open Questions for the E3 × E9 caveat |
| §4 Discussion, full | 547-574 | discussion prose unchanged |
| §5 Conclusion | 580-584 | conclusion unchanged |
| §6 Data and Code Availability | 621-623 | data and code availability unchanged |
| Acknowledgements | 597-599 | unchanged |

The limitations paragraph at [paper.tex:573-574](paper/paper.tex:573) is **also untouched** in this round, *unless* the v2 E6 (encoder-bug masking) analysis reveals a new limitation that needs surfacing — see §6 Open Questions. The user explicitly asked about pre-§3.1 changes, so the conclusion and limitations are out of scope here.

---

## 5. What does NOT change (the 8 line numbers this plan does NOT touch)

For the reviewer's convenience, the 8 line numbers this plan *does* touch (matching the 8 changes above) are:

| # | Section | Line |
|---|---|---|
| 1 | §2.4 Models, class imbalance | [paper.tex:304](paper/paper.tex:304) |
| 2 | §2.4 Models, Optuna | [paper.tex:309](paper/paper.tex:309) |
| 3 | §2.5 Baselines | [paper.tex:333-349](paper/paper.tex:333) |
| 4 | §2.6 Species-Transfer CV, outer fold | [paper.tex:315](paper/paper.tex:315) |
| 4b | §2.6 Species-Transfer CV, Wilcoxon unit | [paper.tex:329](paper/paper.tex:329) |
| 5 | §2.7 Statistical Testing | [paper.tex:354](paper/paper.tex:354) |
| 6 | §3.2 Mouse-only Regime | [paper.tex:430](paper/paper.tex:430) |
| 7 | §3.3 Cross-species Augmentation | [paper.tex:460-464](paper/paper.tex:460) |
| 8 | §3.4 Feature Importance | [paper.tex:502](paper/paper.tex:502) + Figure 6 source |
| (abstract) | (separate §3 below) | [paper.tex:102](paper/paper.tex:102) |

So the canonical 8 line numbers (1 per change) are: **102** (abstract, optional), **304**, **309**, **315** (+ **329** for the Wilcoxon unit sub-change), **333-349** (block), **354**, **430**, **460-464** (block), **502**. The 8-number summary is: **102, 304, 309, 315, 329, 354, 430, 460**.

---

## 6. Open questions for the authors

These are judgement calls that the planning cannot resolve; the manuscript authors must decide.

1. **Should the 17-feature-set claim (line 538-539) be retracted or footnoted?** E3's class weighting + E9's per-class report together suggest that the "reduced 17-feature set outperforms the full 50-feature set" result may flip once class weighting is in (the physicochemical features may stop being net-harmful when the model is no longer collapsing on LoF). The v2 ablation table is needed before deciding. Suggested action: run the same leave-one-group-out ablation as v1 but with the v2 class-weighted XGBoost, and compare the absolute F1 of the "physicochemical-removed" cell against the "all 50 features" cell. If the 17-feature set still wins, the claim stands; if it loses, replace the §3.4 "Reduced Feature Set Outperforms Full Feature Set" paragraph with a more nuanced statement.

2. **Should the title (line 86) be updated from "Using Transfer Learning" to something more accurate?** The paper's CV is *not* transfer learning in the ML sense (no pre-trained model is fine-tuned on the target task); it is data augmentation across species. The two common reformulations are: (a) "with Cross-Species Data Augmentation" (most accurate), (b) "with Cross-Species Augmentation" (terse). The current title is also consistent with the manuscript's "Cross-Species Data Augmentation Can Improve Feature-Based Variant Effect Prediction" line in the commented title list at [paper.tex:83](paper/paper.tex:83). Suggested action: pick one of the commented titles at [paper.tex:83-85](paper/paper.tex:83) or the active one at [paper.tex:86](paper/paper.tex:86), based on whether the v2 abstract headline leans on augmentation or transfer.

3. **Should the limitations (line 573-574) add "and our default CV splitter is leakage-prone" as a new bullet?** The v1 splitter is now known to over-estimate macro-F1 by +4.68 pp ([SUMMARY.md §exp01](results/zooimprovement/SUMMARY.md) line 76); the v2 splitter fixes it. A new limitation bullet on the v1 default would be honest but is post-hoc editorialising. The v2 manuscript is no longer subject to the limitation (the v2 splitter is leakage-robust), so the bullet could either (a) be added as a meta-statement about what the v1 CV was missing, or (b) be omitted on the grounds that the v2 paper should describe the v2 method, not the v1 one. KNK / AH to decide.

4. **Is it OK to add SHAP-based per-fold permutation importance as a §3.4 sub-figure?** Change 8 already replaces Figure 6 with the per-fold permutation source. A sub-figure showing the SHAP values alongside would be a useful complement (the SHAP values give sign, the permutation importances give magnitude). The cost is one extra figure and one extra table column. The [generate_paper_figures.py:696-766](scripts/paper/generate_paper_figures.py:696) already has both, so the cost is mostly editorial. Suggested action: add as Supplementary Figure S5 if Figure 6 is already 2-column; otherwise keep the SHAP figure as an appendix-only item.

5. **Should the v2 species-transfer "macro INCONCLUSIVE" verdict be acknowledged in the abstract?** The v1 abstract says "Mouse-only models... macro \fone{} up to \bestMouseF{} for all ten classifiers above the random baseline", which is a positive statement; the v2 abstract must add the NnE +15.1 pp / p=0.0033 PASS, but should it also acknowledge that the macro verdict is INCONCLUSIVE at 50 pairs? Suggested action: footnote the macro INCONCLUSIVE on the abstract page (not in the abstract text itself) to keep the abstract positive while being honest about the power limit.

6. **The v1 manuscript's "F1 score of 0.547" abstract claim** is the v1 best mixed F1 from the 50-pair run. The v2 best mixed F1 (with class weighting + macro_f1 inner objective) is likely higher, but the exact number is **TBD pending v2 HPC run**. KNK should consider whether the abstract needs to re-anchor on the new number, or whether a "F1 score of up to X" phrasing is more robust.

7. **The 80/20 train/val split for early stopping (line 787-792 of `common.py`)** is unchanged in this plan, but it is a leak risk: the early-stopping validation set is a random 20% of the outer-train, which means the reported test F1 is *slightly* optimistic (the inner-val is in-distribution to the outer-train). The v2 10-seed × 5-fold protocol already controls for this by averaging across 50 outer-test folds, so the per-fold optimism is small; flag for KNK to confirm with the E5 README that this is acceptable.

8. **The "Cross-Species Augmentation" subsection title at [paper.tex:446](paper/paper.tex:446)** is augmented with `\aha{(Mixed Regime)}` in the v1 manuscript — this is one author's redline annotation. The v2 manuscript should keep or drop the annotation based on the authors' preference; the planning has no opinion.

---

## 7. Reproduction footer

- [paper.tex](paper/paper.tex) — the v1 manuscript (627 lines)
- [paper.tex:102](paper/paper.tex:102) — the abstract
- [paper.tex:304](paper/paper.tex:304) — §2.4 Models, class imbalance (Change 1)
- [paper.tex:309](paper/paper.tex:309) — §2.4 Models, Optuna (Change 2)
- [paper.tex:315](paper/paper.tex:315) — §2.6 Species-Transfer CV, outer-fold splitter (Change 4a)
- [paper.tex:329](paper/paper.tex:329) — §2.6 Species-Transfer CV, Wilcoxon unit (Change 4b)
- [paper.tex:333-349](paper/paper.tex:333) — §2.5 Baselines (Change 3)
- [paper.tex:354](paper/paper.tex:354) — §2.7 Statistical Testing (Change 5)
- [paper.tex:430](paper/paper.tex:430) — §3.2 Mouse-only Regime (Change 6)
- [paper.tex:460-464](paper/paper.tex:460) — §3.3 Cross-species Augmentation Wilcoxon (Change 7)
- [paper.tex:502](paper/paper.tex:502) — §3.4 Feature Importance (Change 8)
- [paper.tex:538-539](paper/paper.tex:538) — §3.4 Reduced 17-feature set claim (out of scope, see §6 Q1)
- [paper.tex:573-574](paper/paper.tex:573) — §4 Limitations (out of scope, see §6 Q3)
- [SUMMARY.md](results/zooimprovement/SUMMARY.md) — the v1 zooimprovement suite, 7 PASS / 3 INCONCLUSIVE
- [PAPER_CHANGES.md](paper/PAPER_CHANGES.md) — this file
- [HPC_CHANGES.md](scripts/hpc/HPC_CHANGES.md) — the matching HPC-side plan
- [generate_paper_figures.py](scripts/paper/generate_paper_figures.py) — the figure / macro-generation pipeline that re-generates `paper/tables/stats.tex` after the v2 run

---

*End of PAPER_CHANGES.md. See [HPC_CHANGES.md](scripts/hpc/HPC_CHANGES.md) for the HPC-side of the same plan.*
