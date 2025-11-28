# Discussion: Key Questions and Answers

---

## 1. Mouse vs. Human Data: Balancing Dataset Size vs. Domain Shift

**The Trade-off:**
This is a classic bias-variance trade-off in cross-species data pooling.

**Why we included mouse data:**
- Human ENaC data alone would give us only ~100 samples (24% of 414), which is insufficient for robust ML training
- Mouse and human ENaC subunits share **~85-90% sequence identity**, particularly in functionally critical regions
- The ENaC channel mechanism is highly conserved—mutations in homologous positions tend to have similar functional effects across species

**How we mitigate the domain shift:**
- The code includes a `similarity_score` parameter in `generate_mutated_sequences()` that can weight samples by species similarity
- We use sequence alignment scores (via Biopython's `pairwise2.align.globaldx`) to calculate cross-species similarity
- This allows down-weighting mouse samples during training if desired

**Honest assessment:**
The 76% mouse / 24% human imbalance is a limitation. The model may perform better on mouse mutations than human ones. Ideally, we would:
1. Report species-stratified performance metrics
2. Use domain adaptation techniques
3. Collect more human-specific data

---

## 2. Are Complex Models Just Finding Linear Relationships?

**This is a great observation.** Looking at the results:

| Model | F1 (Full Sequence) |
|-------|-----|
| SVM | 0.59 |
| Regression | 0.53 |
| Neural Network | 0.50 |

**The convergence suggests:**
- With full sequence encoding (~700 features), the problem becomes more **linearly separable** in the high-dimensional feature space
- SVM with RBF kernel performs best, but logistic regression isn't far behind
- The neural network's underperformance (despite being the most complex) suggests we don't have enough data to learn non-linear patterns beyond what simpler models capture

**Evidence for "decomplexification":**
- The gap between models shrinks as encoding improves:
  - Ordinal: SVM=0.56, NN=0.27 (large gap)
  - Full Sequence: SVM=0.59, NN=0.50 (smaller gap)
- This suggests the encoding is doing the heavy lifting, not model complexity

**Interpretation:** 
The data + encoding combination may have **lifted the problem into a space where linear decision boundaries work well**. The SVM's advantage may come from its kernel trick and margin optimization rather than finding fundamentally non-linear patterns.

---

## 3. LightGBM on Small Datasets

*Note: The current codebase uses SVM, Regression, and Neural Networks—not LightGBM. However, if this was discussed in the presentation:*

**Why LightGBM might work here despite small data:**
1. **Feature engineering compensates**: Full sequence encoding creates ~700 features, giving the model rich information per sample
2. **Gradient boosting's regularization**: LightGBM has strong built-in regularization (max_depth, min_data_in_leaf, lambda) that prevents overfitting on small datasets
3. **Relative "small"**: 180-400 samples is small for deep learning, but not necessarily for tree-based methods when features are informative

**The counterintuitive result explained:**
- LightGBM struggles on small datasets when features are weak/noisy
- Here, the biological features (amino acid sequences, positions) are **highly informative**—mutations at specific positions have mechanistic effects
- It's not just "small data" that matters, but the **signal-to-noise ratio**

---

## 4. Specialization vs. Generalization

**This is a fundamental tension in VEP.**

**Our model is specialized by design:**
- Trained exclusively on ENaC mutations
- Uses ENaC-specific wildtype sequences
- Optimized for the three ENaC subunits

**Why specialization was chosen:**
1. **Biological justification**: ENaC has unique functional regions (selectivity filter, PY motif, transmembrane domains) where mutations have predictable effects
2. **Clinical focus**: ENaC mutations cause specific conditions (Liddle syndrome, PHA1) where accurate predictions have direct clinical value
3. **Data efficiency**: A specialized model can learn channel-specific patterns with less data than a general VEP model

**Generalization path:**
The architecture itself is generalizable:
```
Wildtype sequence + Mutation details → Encoded mutant sequence → Classification
```

To generalize, we would:
1. Expand `wildtype_sequences.json` to include other ion channels
2. Train on pooled multi-channel data
3. Add channel-type as a feature

**The trade-off acknowledged:**
Our model will likely fail on non-ENaC proteins. But for ENaC-specific clinical applications, specialization provides better performance than general-purpose tools like PolyPhen or SIFT that don't understand ion channel biology.

---

## 5. Significance Tests for Data Scope Experiments

**Current state of the code:**
The notebooks report mean ± standard deviation from 10-fold cross-validation, but **do not include formal statistical significance tests**.

**What should be added:**
1. **Paired t-test or Wilcoxon signed-rank test** between model pairs (e.g., SVM vs. Regression) on the same CV folds
2. **McNemar's test** for comparing classification disagreements
3. **Bootstrap confidence intervals** for F1 scores

**Example implementation:**
```python
from scipy.stats import wilcoxon

# Compare SVM vs Regression F1 scores across 10 folds
svm_f1_scores = [0.59, 0.62, 0.55, ...]  # 10 values
reg_f1_scores = [0.53, 0.51, 0.58, ...]  # 10 values

stat, p_value = wilcoxon(svm_f1_scores, reg_f1_scores)
print(f"Wilcoxon p-value: {p_value:.4f}")
```

**Honest assessment:**
Given the overlapping error bars visible in the box plots (from `evaluate_models.ipynb`), some performance differences may **not be statistically significant**. The SVM vs. Regression difference (~0.06 F1) with standard deviations of ~0.10-0.14 would likely require more folds or samples to achieve p < 0.05.

**This is a valid limitation of the current work.**
