# Noah-VEP Analysis Summary

## Project Goal
Train machine learning models to predict the functional effects (gain-of-function, loss-of-function, no-net-effect) of mutations in ENaC (Epithelial Sodium Channel) subunits.

---

## Dataset Overview

| Metric | Value |
|--------|-------|
| Unique mutations (OIDs) | 414 |
| Total rows (after splitting ranges) | 764 |
| Species | Mouse (76%), Human (24%) |
| Subunits | Alpha (50%), Gamma (31%), Beta (19%) |

### Class Distribution (Imbalanced)
- **no-net-effect**: 47.1%
- **gain-of-function**: 30.7%
- **loss-of-function**: 22.2%

### Data Quality
- 163 missing values in `New AA` column (expected for deletions/stops)
- 0 true duplicate entries
- 7 entries differ from expected wildtype sequence at specified positions

---

## Model Performance Comparison

All models evaluated using **10-fold stratified cross-validation** on the **alpha subunit** data.

### Encoding Strategy Comparison

#### Ordinal Encoding (Position + Encoded AAs)
| Model | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| SVM | 0.61 | 0.55 | 0.56 |
| Regression | 0.44 | 0.42 | 0.40 |
| Neural Network | 0.27 | 0.32 | 0.27 |

#### One-Hot Encoding
| Model | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| SVM | 0.57 | 0.56 | 0.55 |
| Regression | 0.52 | 0.46 | 0.46 |
| Neural Network | 0.48 | 0.43 | 0.41 |

#### Full Sequence Encoding (Best)
| Model | Precision | Recall | F1 |
|-------|-----------|--------|-----|
| **SVM** | **0.62** | **0.59** | **0.59** |
| Regression | 0.61 | 0.53 | 0.53 |
| Neural Network | 0.59 | 0.51 | 0.50 |

---

## Key Findings

1. **Best Model**: SVM with full sequence encoding achieves the highest F1 score (~0.59)

2. **Encoding Matters**: Full sequence encoding consistently outperforms simpler encodings across all models

3. **Neural Networks Struggle**: With limited data (~180 single-point mutations in alpha), neural networks underperform compared to SVM and regression

4. **Class Imbalance Impact**: The underrepresentation of `loss-of-function` mutations likely affects model performance on this class

5. **Comparison to Literature**: The SVM model (F1 ~0.59) approaches the performance of Boßelmann et al.'s single models (F1 ~0.66), despite using a smaller, ENaC-specific dataset

---

## Mutation Hotspots

| Subunit | Key Regions |
|---------|-------------|
| Alpha | Positions 420, 500-600, 660-680 |
| Beta | C-terminus (~350, 560-580) |
| Gamma | Positions 220-260, 420-440, 500+ |

---

## Limitations

- Training limited to **alpha subunit only** (code defaults to alpha regardless of CSV specification)
- Small dataset size constrains neural network performance
- Majority of data from mouse (76%) may limit human prediction accuracy
- Class imbalance not explicitly addressed in training

---

## Recommended Next Steps

1. Address class imbalance with SMOTE or weighted loss functions
2. Extend training to beta and gamma subunits
3. Incorporate amino acid physicochemical properties from `amino_acids_properties.csv`
4. Consider ensemble methods combining SVM, Regression, and NN predictions
5. Add species-weighted training using sequence similarity scores
