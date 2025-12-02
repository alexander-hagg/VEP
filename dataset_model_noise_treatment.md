# Dataset Analysis & Noise Treatment Strategies

## 1. Dataset Quality Findings

### 1.1 Overview

The VEP dataset contains ENaC (Epithelial Sodium Channel) mutation data collected from **multiple published studies**. This multi-source nature introduces inherent label variability where the same mutation may be reported with different functional effects across different experimental contexts.

### 1.2 Encoding Summary

| Encoding | Features | Samples | Description |
|----------|----------|---------|-------------|
| **Ordinal** | 4 | 180 | Species, Initial AA, New AA, Position (integer encoded) |
| **One-Hot** | 43 | 180 | Species, Initial AA, New AA (one-hot), Position |
| **Full Sequence** | 699 | 210 | Complete mutated sequence (integer encoded amino acids) |

### 1.3 Label Distribution

Three classes:
- `gain-of-function`: Increased Na+ absorption (e.g., hypertension)
- `loss-of-function`: Decreased Na+ absorption (e.g., salt-wasting)
- `no-net-effect`: No significant functional change

### 1.4 Critical Finding: Label Conflicts

**The dataset contains significant label noise from real biological variability:**

| Encoding | Exact Duplicates | Near-Duplicates (5th %ile) | Conflicting Labels | % Conflicts |
|----------|------------------|---------------------------|-------------------|-------------|
| Ordinal | 43 | 806 | **447** | 55% |
| One-Hot | 43 | 807 | **485** | 60% |
| Full Sequence | 74 | 1098 | **635** | 58% |

### 1.5 Examples of Exact Duplicate Conflicts

These are **identical mutations** (same species, position, amino acid change) with **opposite reported effects**:

#### Ordinal/One-Hot Encoding (17 exact duplicates with conflicts)

| Mutation | Species | Effect 1 | Effect 2 | OIDs |
|----------|---------|----------|----------|------|
| N510C | mouse | no-net-effect | loss-of-function | 1, 402 |
| A334T | human | no-net-effect | loss-of-function | 9, 38 |
| T663A | human | no-net-effect | loss-of-function | 10, 12, 40, 386 |
| S136C | mouse | no-net-effect | gain-of-function | 145, 173 |
| Y137C | mouse | no-net-effect | gain-of-function | 146, 174 |
| L414A | mouse | gain-of-function | no-net-effect | 214, 242 |
| L414W | mouse | gain-of-function | no-net-effect | 215, 243 |
| G415W | mouse | gain-of-function | no-net-effect | 217, 245 |
| G416W | mouse | gain-of-function | no-net-effect | 219, 247 |
| Y418A | mouse | gain-of-function | no-net-effect | 222, 250 |
| Y418C | mouse | gain-of-function | no-net-effect | 223, 251 |
| Y418W | mouse | gain-of-function | no-net-effect | 224, 252 |

#### Full Sequence Encoding (34 exact duplicates with conflicts)

Additional conflicts arise because different mutations can produce identical encoded sequences:
- **N510C** (OID 1) and **Y511C** (OID 401): Both encode to identical 699-dim sequences but have opposite effects
- **Q441C** (OID 4, 5): Same mutation, loss-of-function vs gain-of-function

### 1.6 Implications

1. **Perfect classification is impossible** - identical feature vectors have different labels
2. **Models will plateau** - theoretical maximum accuracy is limited by label conflicts
3. **GP convergence warnings explained** - the `alpha` parameter hitting upper bounds is the model trying to handle contradictory data points
4. **Noise-robust methods essential** - standard training will overfit to noise

---

## 2. Model Hyperparameters

### 2.1 Encoding-Specific Hyperparameter Ranges

Hyperparameter bounds are adapted per encoding based on:
- Feature dimensionality (4 → 43 → 699)
- Pairwise distance distributions
- Sample size constraints (180-210 samples)

#### Ordinal Encoding (4 features, low-dim)

| Parameter | Range | Notes |
|-----------|-------|-------|
| `logistic_C` | 1e-3 – 50 | Lower regularization needed |
| `ridge_alpha` | 1e-2 – 100 | |
| `svm_rbf_C` | 0.1 – 500 | |
| `svm_rbf_gamma` | 1e-4 – 5 | |
| `svm_linear_C` | 1e-3 – 50 | |
| `rf_max_depth` | 3 – 15 | |
| `rf_n_estimators` | 50 – 300 | |
| `lgbm_max_depth` | 2 – 10 | |
| `lgbm_num_leaves` | 5 – 50 | |
| `knn_n_neighbors` | 5 – 30 | k=1 distance ~0.01 |
| `gp_length_scale` | 0.5 – 5.0 | Median distance ~2.7 |
| `nn_hidden_max` | 64 | Small network |
| `nn_layers_max` | 2 | |

#### One-Hot Encoding (43 features, medium-dim)

| Parameter | Range | Notes |
|-----------|-------|-------|
| `logistic_C` | 1e-3 – 20 | |
| `ridge_alpha` | 0.1 – 100 | |
| `svm_rbf_C` | 0.1 – 200 | |
| `svm_rbf_gamma` | 1e-4 – 1 | |
| `svm_linear_C` | 1e-3 – 20 | |
| `rf_max_depth` | 3 – 12 | |
| `rf_n_estimators` | 50 – 300 | |
| `lgbm_max_depth` | 2 – 8 | |
| `lgbm_num_leaves` | 5 – 40 | |
| `knn_n_neighbors` | 5 – 25 | k=5 distance ~3.5-4.5 |
| `gp_length_scale` | 2.0 – 15.0 | Median distance ~7.8 |
| `nn_hidden_max` | 64 | Moderate network |
| `nn_layers_max` | 2 | |

#### Full Sequence Encoding (699 features, high-dim)

| Parameter | Range | Notes |
|-----------|-------|-------|
| `logistic_C` | 1e-4 – 5 | Strong regularization |
| `ridge_alpha` | 1.0 – 500 | |
| `svm_rbf_C` | 0.01 – 100 | |
| `svm_rbf_gamma` | 1e-5 – 0.1 | |
| `svm_linear_C` | 1e-4 – 5 | |
| `rf_max_depth` | 2 – 10 | |
| `rf_n_estimators` | 50 – 200 | |
| `lgbm_max_depth` | 2 – 6 | |
| `lgbm_num_leaves` | 5 – 30 | |
| `knn_n_neighbors` | 5 – 20 | k=5 distance ~2.6-5.3 |
| `gp_length_scale` | 3.0 – 60.0 | Median ~9.2, high variance |
| `nn_hidden_max` | 128 | Larger but constrained |
| `nn_layers_max` | 2 | |

---

## 3. Noise Treatment Strategies

### 3.1 Neural Network

**Strategy: Label Smoothing**

```python
criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
```

| Parameter | Range | Purpose |
|-----------|-------|---------|
| `label_smoothing` | 0.0 – 0.3 (step 0.05) | Softens hard labels to prevent overconfident predictions |

**How it works:**
- Instead of target `[0, 0, 1]` for class 2, uses `[0.05, 0.05, 0.9]` (with smoothing=0.1)
- Prevents the network from becoming too confident on potentially mislabeled samples
- Higher smoothing = more tolerance for label noise

### 3.2 LightGBM

**Strategy: Strong Regularization + Large Leaf Constraints**

| Parameter | Range | Purpose |
|-----------|-------|---------|
| `reg_alpha` | 0.1 – 50 (log scale) | L1 regularization prevents overfitting to noise |
| `reg_lambda` | 0.1 – 50 (log scale) | L2 regularization for smoother predictions |
| `min_child_samples` | 10 – 100 | Forces more samples per leaf, averaging out noise |

**How it works:**
- Regularization penalizes complex models that memorize noisy labels
- Higher `min_child_samples` ensures each leaf prediction is based on multiple samples, reducing impact of individual noisy labels

### 3.3 Random Forest

**Strategy: Bootstrap Aggregation + Leaf Constraints**

| Parameter | Range | Purpose |
|-----------|-------|---------|
| `min_samples_leaf` | 2 – 15 | Each leaf must have multiple samples |
| `n_estimators` | 50 – 300 | More trees = better noise averaging |
| `max_depth` | encoding-specific | Prevents overfitting to noise |

**How it works:**
- Bootstrap sampling (bagging) creates diverse trees that average out noise
- Limited depth prevents memorizing noisy training examples
- Each leaf represents multiple samples, smoothing predictions

### 3.4 Gaussian Process Classifier

**Strategy: Explicit Noise Kernel (WhiteKernel)**

| Parameter | Range | Purpose |
|-----------|-------|---------|
| `add_noise_kernel` | True/False | Whether to add WhiteKernel |
| `noise_level` | 0.1 – 2.0 (log scale) | Amount of observation noise |

**Kernel construction:**
```python
kernel = base_kernel + WhiteKernel(noise_level=noise_level)
```

**How it works:**
- WhiteKernel explicitly models observation noise in the GP
- This prevents the internal `alpha` parameter from hitting upper bounds
- The noise level is optimized during training to match the actual label noise in data
- Particularly important given ~55-60% label conflicts in near-duplicates

### 3.5 K-Nearest Neighbors

**Strategy: Larger k + Distance Weighting**

| Parameter | Range | Purpose |
|-----------|-------|---------|
| `n_neighbors` | 5 – k_max | Larger k averages out noisy neighbors |
| `weights` | 'uniform' / 'distance' | Distance weighting reduces far (noisy) neighbor impact |

**How it works:**
- Larger k means prediction is based on more neighbors, averaging out individual noisy labels
- Distance weighting gives closer (more similar) samples higher influence
- Particularly important when ~55% of near-duplicates have conflicting labels

### 3.6 SVM (RBF and Linear)

**Strategy: Soft Margin + Class Balancing**

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `class_weight` | 'balanced' | Handles class imbalance |
| `C` | encoding-specific | Controls margin softness |

**How it works:**
- Soft margin SVM allows some misclassification, which is appropriate for noisy labels
- Lower C = softer margin = more tolerance for noise
- Class balancing prevents majority class from dominating

### 3.7 Logistic Regression / Ridge Classifier

**Strategy: Regularization + Class Balancing**

| Parameter | Range | Purpose |
|-----------|-------|---------|
| `C` (Logistic) | encoding-specific | Inverse regularization strength |
| `alpha` (Ridge) | encoding-specific | Regularization strength |
| `class_weight` | 'balanced' | Handles class imbalance |

**How it works:**
- Regularization prevents overfitting to noisy labels
- Simple models are inherently more robust to noise than complex ones

---

## 4. Optimization Configuration

### 4.1 Cross-Validation

| Parameter | Value |
|-----------|-------|
| Folds | 5 (Stratified) |
| Metric | F1 macro |
| Seeds | [42, 123, 456, 789, 1011] |

### 4.2 Bayesian Optimization

| Parameter | Value |
|-----------|-------|
| Sampler | TPE (Tree-structured Parzen Estimator) |
| Trials | 20-50 per model |
| Pruner | MedianPruner (Neural Networks only) |

---

## 5. Expected Performance Ceiling

Given the label noise characteristics:
- **~17 exact duplicates** with conflicting labels (Ordinal/One-Hot)
- **~34 exact duplicates** with conflicting labels (Full Sequence)
- **55-60% of near-duplicates** have label conflicts

**Theoretical maximum accuracy is limited.** Even a perfect model cannot correctly classify samples that have identical features but different labels. The noise treatment strategies aim to:

1. **Prevent overfitting** to noisy individual samples
2. **Smooth predictions** by averaging over multiple samples
3. **Explicitly model uncertainty** (GP with WhiteKernel)
4. **Avoid overconfidence** (label smoothing for NN)

Performance should be evaluated relative to this inherent noise floor, not absolute accuracy targets.
