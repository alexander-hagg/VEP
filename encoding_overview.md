# Encoding Overview for VEP Models

This document describes the three encoding methods evaluated for predicting ENaC mutation effects.

---

## Input-Output Examples

### Example 1: Substitution (Gain-of-function)
**Input (from `mutant_data.csv`):**
| Species | ENaC subunit | Modification type | AA position | Initial AA | New AA | Effect |
|---------|--------------|-------------------|-------------|------------|--------|--------|
| human | beta | substitution | 618 | P | L | gain-of-function |

**Encoding Methods:**

#### 1. Ordinal Encoding (4 features)
```python
X = [618, 2, 1, 0]  
#    │    │  │  └── Species: human=0, mouse=1
#    │    │  └───── New AA: L encoded as integer
#    │    └──────── Initial AA: P encoded as integer  
#    └───────────── AA position
```

#### 2. One-Hot Encoding (~45 features)
```python
X = [618,  # AA position
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,  # Initial AA: P (one-hot, 20 AAs)
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,  # New AA: L (one-hot, 20 AAs)
     1, 0]  # Species: human (one-hot, 2 species)
```

#### 3. Full Sequence Encoding (~640 features)
```python
# Mutant sequence with P→L at position 618, integer-encoded (1-20 per AA, 0=padding)
X = [13, 8, 22, 11, 11, 25, 12, 12, 11, ..., 12, 0, 0, 0, ...]  
#    M   H   V   K   K   Y   L   L   K       L  (padding to max_length)
#                                    ↑
#                            Position 618: L (was P)
```

**Model Output:** `2` (gain-of-function)

---

### Example 2: Deletion (Loss-of-function)
**Input (from `mutant_data.csv`):**
| Species | ENaC subunit | Modification type | AA position | Initial AA | New AA | Effect |
|---------|--------------|-------------------|-------------|------------|--------|--------|
| mouse | alpha | deletion | 510 | N | - | loss-of-function |

**Encoding Methods:**

#### 1. Ordinal Encoding (4 features)
```python
X = [510, 12, NaN, 1]  
#    │    │   │    └── Species: mouse=1
#    │    │   └─────── New AA: NaN (deletion)
#    │    └─────────── Initial AA: N encoded as integer
#    └──────────────── AA position
```

#### 2. One-Hot Encoding (~45 features)
```python
X = [510,  # AA position
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,  # Initial AA: N (one-hot)
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  # New AA: all zeros (deletion)
     0, 1]  # Species: mouse (one-hot)
```

#### 3. Full Sequence Encoding (~698 features for alpha)
```python
# Mutant sequence with N deleted at position 510 (sequence is 1 AA shorter)
X = [13, 12, 4, 8, 20, 18, 1, 16, 5, 12, ..., 12, 0, 0, 0, ...]  
#    M   L   D   H   T   R   A   P   E   L       L  (padding)
#                                        ↑
#                         Position 510: removed (was N)
# Note: Sequence length is now 698 instead of 699, padded to max_length
```

**Model Output:** `0` (loss-of-function)

---

### Example 3: Substitution (No-net-effect)
**Input (from `mutant_data.csv`):**
| Species | ENaC subunit | Modification type | AA position | Initial AA | New AA | Effect |
|---------|--------------|-------------------|-------------|------------|--------|--------|
| mouse | alpha | substitution | 510 | N | C | no-net-effect |

**Encoding Methods:**

#### 1. Ordinal Encoding (4 features)
```python
X = [510, 12, 2, 1]  
#    │    │   │  └── Species: mouse=1
#    │    │   └───── New AA: C=2
#    │    └──────── Initial AA: N=12
#    └───────────── AA position
```

#### 2. One-Hot Encoding (~45 features)
```python
X = [510,  # AA position
     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,  # Initial AA: N
     0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  # New AA: C
     0, 1]  # Species: mouse
```

#### 3. Full Sequence Encoding (699 features for alpha)
```python
# Full mutant sequence, integer-encoded: A=1, C=2, D=3, E=4, F=5, G=6, H=7, I=8, K=9, L=10, 
#                                        M=11, N=12, P=13, Q=14, R=15, S=16, T=17, V=18, W=19, Y=20
# Position 510 changed from N(12) to C(2)

X = [11, 10, 3, 7, 17, 15, 1, 13, 4, 10, 12, 10, 3, 10, 3, 18, ...,  # First ~17 AAs
     ...,
     2,   # ← Position 510: C (was N=12, now C=2)
     ...,
     10, 0, 0, 0]  # End of sequence + padding to max_length
```

**Model Output:** `1` (no-net-effect)

---

## Encoding Summary Table

| Encoding | Features | Description |
|----------|----------|-------------|
| **Ordinal** | 4 | `[AA_position, Initial_AA_int, New_AA_int, Species_int]` |
| **One-Hot** | ~45 | `[AA_position, Initial_AA_20, New_AA_20, Species_2]` |
| **Full Sequence** | ~640-700 | Entire mutated protein sequence, each AA as integer 1-20, padded with 0s |

---

## Amino Acid Integer Mapping (Full Sequence Encoding)

| AA | Code | AA | Code | AA | Code | AA | Code |
|----|------|----|------|----|------|----|------|
| A | 1 | F | 5 | L | 10 | R | 15 |
| C | 2 | G | 6 | M | 11 | S | 16 |
| D | 3 | H | 7 | N | 12 | T | 17 |
| E | 4 | I | 8 | P | 13 | V | 18 |
| - | - | K | 9 | Q | 14 | W | 19 |
| - | - | - | - | - | - | Y | 20 |

**Special values:**
- `0` = Unknown amino acid or padding

---

## Label Encoding (Output)

| Effect | Label |
|--------|-------|
| loss-of-function | 0 |
| no-net-effect | 1 |
| gain-of-function | 2 |

---

## Performance by Encoding Method

Results from 10-fold cross-validation on alpha subunit data:

| Encoding | Best Model | Precision | Recall | F1 |
|----------|------------|-----------|--------|-----|
| Ordinal | SVM | 0.61 | 0.55 | 0.56 |
| One-Hot | SVM | 0.57 | 0.56 | 0.55 |
| **Full Sequence** | **SVM** | **0.62** | **0.59** | **0.59** |

**Conclusion:** Full sequence encoding consistently outperforms simpler encodings across all models.
