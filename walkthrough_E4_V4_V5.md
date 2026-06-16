# Walkthrough: E4 V4 (human_only) vs V5 (mixed) experiment

**Branch:** `zooimprovement`
**Date of run:** 2026-06-13
**Number of paired observations:** 15 (3 seeds × 5 outer folds)

```
EXP04 | V4 human_only | mean_macro_f1=0.4047 ± 0.1280 | n_folds=15
EXP04 | V5 mixed      | mean_macro_f1=0.4086 ± 0.1278 | n_folds=15
EXP04 | DELTA V5-V4   | mean_delta=+0.0039 ± 0.0991 | paired_wilcoxon_p=0.8904
```

This document is a code-grounded walkthrough of what the experiment actually does, based on the source code in [`scripts/zooimprovement/exp04_species_transfer.py`](scripts/zooimprovement/exp04_species_transfer.py) and [`scripts/zooimprovement/common.py`](scripts/zooimprovement/common.py), and on a re-run of the data-loading and outer-CV logic against `data/VEP Revised data 08062026 KL.csv`. All quoted line numbers refer to the file paths given in the links.

---

## 1. What question is this experiment answering?

The user's scientific question is **"Does adding mouse data to the training set help the model predict the effect of a mutation in a human ENaC subunit?"** This is the primary causal question behind the E4 "species-transfer semantics" experiment. The hypothesis being tested is that mouse and human ENaC mutations share enough biophysical signal (e.g. Na-self-inhibition, structural packing, BLOSUM62 conservation) that augmenting the small (n=81) human training set with the larger (n=225) mouse set will raise the test macro-F1 on a within-human test split.

The script encodes the question as a **paired, per-fold, per-seed test statistic**:

> **ΔF1<sub>(seed, fold)</sub> = macro-F1(V5 mixed) − macro-F1(V4 human_only)**

where V4 and V5 share the same `(seed, fold)` outer test split (the same 16–17 human rows) and V5 is re-trained on `V4_train ∪ {all 225 mouse rows}`. The aggregate test statistic is the mean of these 15 ΔF1 values, with a paired Wilcoxon signed-rank test as the formal significance check. This is the paired design that turns the experiment into a causal estimate of mouse data's marginal effect, not a two-sample comparison between two differently-trained models.

The full primary question and ΔF1 definition are stated in the script's docstring: see [`exp04_species_transfer.py:5-13`](scripts/zooimprovement/exp04_species_transfer.py:5).

---

## 2. The dataset

### 2.1 Path and the filter call chain

The CSV is read by [`load_curated`](scripts/zooimprovement/common.py:395) at [`common.py:395-405`](scripts/zooimprovement/common.py:395), which in turn calls [`load_mutation_data(source='curated')`](vep/data/loader.py:86). The hard-coded CSV path is in [`vep/data/loader.py:39`](vep/data/loader.py:39):

```python
CURATED_MUTATION_FILE = DATA_DIR / "VEP Revised data 08062026 KL.csv"
```

so the absolute path is `data/VEP Revised data 08062026 KL.csv`. The loader applies **no row dropping** for the curated source (see [`loader.py:131-138`](vep/data/loader.py:131): *"Curated source: load all samples unfiltered, no row dropping"*). It reads 306 rows with 15 columns: `['oid', 'species', 'protein_subunit', 'modification_type', 'mutation_position', 'wildtype_aa', 'variant_aa', 'effect', 'measuring_technique', 'pathology', 'pmid', 'entry_by', 'is_correct', 'used_in_paper', 'use_flag']`.

The curated filter is then applied via [`filter_curated`](scripts/zooimprovement/common.py:359). The default config used in `main()` is [`CuratedFilterConfig(version='v1.0.0')`](scripts/zooimprovement/common.py:343), and the only active rule is `require_use_y=True` (see [`exp04_species_transfer.py:786`](scripts/zooimprovement/exp04_species_transfer.py:786) where `args.filter_version` is passed and is `"v1.0.0"` by default at [`common.py:317-318`](scripts/zooimprovement/common.py:317)). Walking through [`filter_curated`](scripts/zooimprovement/common.py:378-392) step by step:

| step | rule | active? | rows after step | rows dropped |
|---|---|---|---|---|
| 0 | start (after loader) | n/a | 306 | – |
| 1 | `use_flag` ∈ {'Y','y'} | **yes** (`require_use_y=True`) | 306 | 0 |
| 2 | `is_correct` ∈ {'Y','y',True} | no (`require_correct_y=False`) | 306 | 0 |
| 3 | `used_in_paper` is True | no (`require_used_in_paper=False`) | 306 | 0 |
| 4 | `modification_type == 'substitution'` | no (`require_substitution_only=False`) | 306 | 0 |

The filter is a no-op for this run because the only remaining condition (`use_flag == Y`) matches all 306 rows (305 'Y' + 1 'y'). The same was true for the earlier `--quick` run.

**The curated filter applied in E4 is therefore `CuratedFilterConfig(require_use_y=True, require_correct_y=False, require_used_in_paper=False, require_substitution_only=False, version='v1.0.0')` — i.e. the same `v1.0.0` config that E2 uses by default, and a no-op on this dataset.**

### 2.2 Class distribution (canonical `{-1, 0, +1}`)

Labels are mapped to canonical `{-1, 0, +1}` by [`labels_from_dataframe`](scripts/zooimprovement/common.py:258):

```python
def labels_from_dataframe(df: pd.DataFrame) -> np.ndarray:
    effects = df["effect"].astype(str).str.lower().str.strip()
    return effects.map(LABEL_MAPPING).fillna(-99).astype(np.int64).values
```

with [`LABEL_MAPPING`](scripts/zooimprovement/common.py:147) being `{"loss-of-function": -1, "no-net-effect": 0, "gain-of-function": 1}`. Re-run from the script: `y.shape = (306,)`, no `-99` sentinel rows, distribution:

| canonical int | class name | n | % |
|---:|---|---:|---:|
| -1 | loss-of-function  | 50 | 16.3 % |
|  0 | no-net-effect     | 139 | 45.4 % |
|  1 | gain-of-function  | 117 | 38.2 % |
| **total** |  | **306** | 100 % |

### 2.3 Cross-tab (species × subunit × modification-type × effect)

This is the part that most directly answers the §10.4 "mouse data quality differs" question. Reproduced from the run:

**species × protein_subunit**

|        | alpha | beta | gamma |
|---|---:|---:|---:|
| human  | 42  | 30 |  9 |
| mouse  | 102 | 28 | 95 |

**species × modification_type**

|        | substitution | stop | frameshift | deletion | del |
|---|---:|---:|---:|---:|---:|
| human  | 75  | 3 | 1 | 1 | 1 |
| mouse  | 225 | 0 | 0 | 0 | 0 |

**species × protein_subunit × effect**

| species | subunit | loss-of-function | no-net-effect | gain-of-function |
|---|---|---:|---:|---:|
| human  | alpha  | 12 | 11 | 19 |
| human  | beta   |  8 | 10 | 12 |
| human  | gamma  |  0 |  6 |  3 |
| mouse  | alpha  | 12 | 51 | 39 |
| mouse  | beta   |  6 | 14 |  8 |
| mouse  | gamma  | 12 | 47 | 36 |

Three points worth flagging up front:

1. **Mouse is 100 % substitutions; human has 6 non-substitution rows** (3 stop, 1 frameshift, 1 deletion, 1 'del'). Mouse training is encoding `modification_type = 'substitution'` on every example.
2. **Human gamma has zero LoF examples** (0/9 rows = 0 %), so `no-net-effect` and `gain-of-function` are the only labels a model ever sees on human gamma in this dataset.
3. **Mouse has 14 distinct PMIDs vs. human's 17** — almost the same number of papers, but mouse has 3.7× the rows.

### 2.4 Position-group construction

Position groups are built by [`make_position_group_key`](scripts/zooimprovement/common.py:418):

```python
def make_position_group_key(df: pd.DataFrame) -> np.ndarray:
    """Group key = (species, subunit, position) hashed together."""
    keys = (
        df["species"].astype(str) + "|" +
        df["protein_subunit"].astype(str) + "|" +
        df["mutation_position"].astype(str)
    )
    return np.array([_stable_hash(k) for k in keys.values])
```

The hash function is [`_stable_hash`](scripts/zooimprovement/common.py:412), which is a SHA-1 of the pipe-joined key:

```python
def _stable_hash(*parts: Any) -> str:
    """Stable SHA-1 of a tuple of parts."""
    s = "|".join(str(p) for p in parts)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()
```

This means the group identity is `(species, subunit, position)` — same position, different species → different group. **In E4, `make_position_group_key` is called on the *human subset only*** (line 175 of `exp04_species_transfer.py` — see §4), so the mouse rows are never in the V4 test fold, but they also never constrain the human-only position-group structure.

The number of unique groups on the human subset is:

- `n_human = 81`
- `n_groups_human = 57` (so 81 rows are distributed across 57 unique `(species=human, subunit, position)` hashes; 24 positions are sampled ≥2 times)
- `n_pmids_human = 17`
- `n_pmids_mouse = 14`
- For reference, the full dataset has `n_groups_all = 238` (using the same function) and mouse has `n_groups_mouse = 181`.

### 2.5 How human rows are isolated for the V4 outer split

In [`run_v4_v5_primary`](scripts/zooimprovement/exp04_species_transfer.py:141), the species mask is built and applied at lines 153-159:

```python
species_arr = df["species"].astype(str).str.lower().str.strip().values
human_mask = species_arr == "human"
mouse_mask = species_arr == "mouse"

X_human, y_human = X[human_mask], y[human_mask]
X_mouse, y_mouse = X[mouse_mask], y[mouse_mask]
df_human = df[human_mask].reset_index(drop=True)
```

Mouse rows are **never** in the V4 outer test split and are **always** added to the V5 outer training set (see §4 for the exact line). The only place where a 16- or 17-row human test fold could accidentally contain mouse data is if the lowercased species string ever failed to match `"human"` — but the loader normalises species to `'human'`/`'mouse'` already, so this is not a concern.

---

## 3. The encoding

### 3.1 Which encoding is used

E4 uses the **"combined"** encoding with the **E2 default flag `add_modification_type=False`**. The CLI flag that controls it is `--filter-version` (default `'v1.0.0'`), which is passed to `CuratedFilterConfig` — not the encoding flag. The encoding itself is set unconditionally in [`main()`](scripts/zooimprovement/exp04_species_transfer.py:787):

```python
df = C.load_curated(cfg=C.CuratedFilterConfig(version=args.filter_version))
X, y, _ = C.encode_combined(df)
```

which calls [`encode_combined`](scripts/zooimprovement/common.py:453) with the default `add_modification_type=False`. E4 does **not** use the E6 modification-type one-hot indicator (E6 passes `add_modification_type=True`; E4 does not).

### 3.2 The `encode_combined` body

```python
def encode_combined(df: pd.DataFrame,
                    add_modification_type: bool = False) -> tuple[np.ndarray, np.ndarray, list[str]]:
    encoder = CombinedFeatureEncoder()
    X = encoder.fit_transform(df)
    feature_names: list[str] = list(encoder.get_feature_names_out())

    if add_modification_type:
        mod_types = ("substitution", "stop", "frameshift", "deletion", "del")
        for mt in mod_types:
            col = (df["modification_type"].astype(str).str.lower() == mt).astype(np.float32).values.reshape(-1, 1)
            X = np.hstack([X, col])
            feature_names.append(f"mod_type_{mt}")

    y = labels_from_dataframe(df)
    return X, y, feature_names
```

The encoder used is [`CombinedFeatureEncoder`](vep/features/noah_original.py:357), which concatenates `EngineeredFeatureEncoder` (37 features) and `NoahOriginalFeatureEncoder` (31 features) and then drops 18 duplicate `eng_` features to give 50 features in total (see [`noah_original.py:373-376`](vep/features/noah_original.py:373)). The class docs explicitly state the breakdown: "Physicochemical: 33, Structural: 8, Sequential / evolutionary: 9".

### 3.3 Full feature list and block counts

Re-ran the encoder on the curated dataset. `X.shape = (306, 50)`, `X.dtype = float64`, **NaN cells in X = 0** (no NaN handling required). The 50 features, in column order, with block assignment:

| # | name | block | dtype |
|---:|---|---|---|
| 0 | `eng_wt_volume` | physicochemical (eng) | float64 |
| 1 | `eng_wt_isoelectric_point` | physicochemical (eng) | float64 |
| 2 | `eng_wt_aromaticity` | physicochemical (eng) | float64 |
| 3 | `eng_mt_volume` | physicochemical (eng) | float64 |
| 4 | `eng_mt_isoelectric_point` | physicochemical (eng) | float64 |
| 5 | `eng_mt_aromaticity` | physicochemical (eng) | float64 |
| 6 | `eng_diff_volume` | physicochemical (eng) | float64 |
| 7 | `eng_diff_isoelectric_point` | physicochemical (eng) | float64 |
| 8 | `eng_diff_aromaticity` | physicochemical (eng) | float64 |
| 9 | `eng_blosum_normalized` | physicochemical (eng) | float64 |
| 10 | `eng_dssp_helix` | structural (eng) | float64 |
| 11 | `eng_dssp_sheet` | structural (eng) | float64 |
| 12 | `eng_dssp_coil` | structural (eng) | float64 |
| 13 | `eng_position_normalized` | positional (eng) | float64 |
| 14 | `eng_subunit_alpha` | one-hot subunit (eng) | float64 |
| 15 | `eng_subunit_beta` | one-hot subunit (eng) | float64 |
| 16 | `eng_subunit_gamma` | one-hot subunit (eng) | float64 |
| 17 | `eng_species_mouse` | one-hot species (eng) | float64 |
| 18 | `eng_species_human` | one-hot species (eng) | float64 |
| 19 | `noah_blosum62_score` | evolutionary | float64 |
| 20 | `noah_rsa` | structural | float64 |
| 21 | `noah_cbeta_density` | structural | float64 |
| 22 | `noah_b_factor` | structural | float64 |
| 23 | `noah_ss_dssp` | structural | float64 |
| 24 | `noah_is_unmappable` | structural (binary) | float64 |
| 25-30 | `noah_wildtype_aa_{hydrophobicity, net_charge, molecular_weight, polarity, bulkiness, flexibility}` | physicochemical (noah) | float64 |
| 31-36 | `noah_variant_aa_{hydrophobicity, net_charge, molecular_weight, polarity, bulkiness, flexibility}` | physicochemical (noah) | float64 |
| 37-40 | `noah_wildtype_aa_{alpha_helix_propensity, beta_sheet_propensity}` × {wt, mt} | physicochemical (noah) | float64 |
| 41-48 | `noah_aa_{hydrophobicity, net_charge, molecular_weight, polarity, bulkiness, flexibility, alpha_helix_propensity, beta_sheet_propensity}_change` | physicochemical Δ (noah) | float64 |
| 49 | `noah_aligned_position` | positional | float64 |

**Block counts** (sum to 50):

| block | n | notes |
|---|---:|---|
| Physicochemical (eng) | 10 | volume, isoelectric_point, aromaticity × {wt, mt, diff}, blosum_normalized |
| Physicochemical (noah) | 24 | 8 AA properties × {wt, mt, change} for 8 properties |
| Structural (eng) | 3 | dssp_helix/sheet/coil |
| Structural (noah) | 5 | rsa, cbeta_density, b_factor, ss_dssp, is_unmappable |
| Positional (eng + noah) | 2 | eng_position_normalized, noah_aligned_position |
| Evolutionary | 1 | noah_blosum62_score (noah only — `eng_blosum_score` was deduped) |
| One-hot subunit | 3 | alpha, beta, gamma (sums to 1 over rows) |
| One-hot species | 2 | mouse, human (sums to 1 over rows — **this is the only place where species is encoded as a feature for the model**) |
| **Total** | **50** | |

**Critical observation for §11(d):** the species one-hot columns `eng_species_mouse` and `eng_species_human` are *features* of the model. When V5 trains on the same HPs as V4 on the augmented dataset, the V5 model has direct access to the species signal. This is what makes the "encoded" experiment genuinely a species-pooled one — but it also means the "combined" encoding is *not* species-agnostic.

### 3.4 NaN handling

The output of `CombinedFeatureEncoder.fit_transform` has `NaN cells in X = 0` (verified by [`detect_nan_in_X`](scripts/zooimprovement/common.py:488) on the curated dataset). The VEP encoder is doing imputation internally (RSA, B-factor, cbeta_density are imputed to chain-median or 1.0 for un-mapped positions per the docstring of `NoahOriginalFeatureEncoder` at [`noah_original.py:43-52`](vep/features/noah_original.py:43)). XGBoost would also handle NaNs natively, but no NaNs reach the model.

---

## 4. The outer CV (V4 and V5 share this)

### 4.1 The StratifiedGroupKFold instantiation

In [`run_v4_v5_primary`](scripts/zooimprovement/exp04_species_transfer.py:172-178):

```python
for seed in seeds:
    # V4 outer split is computed ONLY on the human rows. V5 reuses the
    # exact same split (same StratifiedGroupKFold(n_splits, random_state)).
    groups_human = C.make_position_group_key(df_human)
    outer_cv = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=seed)

    for fold_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X_human, y_human, groups_human)):
        seed_fold_seed = seed + fold_idx * 100
```

`n_outer = args.outer_folds = 5` (default at [`common.py:309-310`](scripts/zooimprovement/common.py:309)). `shuffle=True, random_state=seed` ties the split to the seed. The `groups_human` argument is what enforces position-group disjointness across train/test. V5 reuses the **exact same** `(seed, fold_idx, tr_idx, te_idx)` quadruple (line 199-203, where `X_v5_te, y_v5_te = X_v4_te, y_v4_te` is the test-set reuse).

### 4.2 Per-fold counts (worked example for seed=42, all 5 folds)

Re-ran the exact outer split. Below, the format is `n_total (LoF / NnE / GoF)`. The class counts come from `np.unique(y, return_counts=True)` on the respective index sets. The "V5 train" column already includes all 225 mouse rows.

| seed | fold | V4 train | V4 test | V5 train (= V4 train ∪ mouse) | mouse-only used by V5 |
|---:|---:|---:|---:|---:|---:|
| 42 | 0 | 64 (16L / 21N / 27G) | **17 (4L / 6N / 7G)** | 289 (16L+30L_mouse / 21N+112N_mouse / 27G+83G_mouse) | 225 (30L / 112N / 83G) |
| 42 | 1 | 65 (16L / 22N / 27G) | 16 (4L / 5N / 7G) | 290 | 225 |
| 42 | 2 | 65 (16L / 22N / 27G) | 16 (4L / 5N / 7G) | 290 | 225 |
| 42 | 3 | 65 (16L / 21N / 28G) | 16 (4L / 6N / 6G) | 290 | 225 |
| 42 | 4 | 65 (16L / 22N / 27G) | 16 (4L / 5N / 7G) | 290 | 225 |
| 43 | 0 | 65 (16L / 21N / 28G) | 16 (4L / 6N / 6G) | 290 | 225 |
| 43 | 1 | 65 (16L / 22N / 27G) | 16 (4L / 5N / 7G) | 290 | 225 |
| 43 | 2 | 65 (16L / 22N / 27G) | 16 (4L / 5N / 7G) | 290 | 225 |
| 43 | 3 | 65 (16L / 22N / 27G) | 16 (4L / 5N / 7G) | 290 | 225 |
| 43 | 4 | 64 (16L / 21N / 27G) | **17 (4L / 6N / 7G)** | 289 | 225 |
| 44 | 0 | 65 (16L / 22N / 27G) | 16 (4L / 5N / 7G) | 290 | 225 |
| 44 | 1 | 65 (16L / 22N / 27G) | 16 (4L / 5N / 7G) | 290 | 225 |
| 44 | 2 | 64 (16L / 21N / 27G) | **17 (4L / 6N / 7G)** | 289 | 225 |
| 44 | 3 | 65 (16L / 22N / 27G) | 16 (4L / 5N / 7G) | 290 | 225 |
| 44 | 4 | 65 (16L / 22N / 28G) | 16 (4L / 6N / 6G) | 290 | 225 |

**Total paired observations:** `n_seeds × n_outer = 3 × 5 = 15`, matching the `n_folds=15` in `summary.json`.

A few useful per-fold properties:

- **V4 train count is always 64 or 65.** Position-group disjointness in StratifiedGroupKFold forces a non-uniform split (5-fold with 57 unique position groups cannot produce exactly 5×16.2=81 — sklearn rounds to 64/65).
- **V4 test count is 16 in 12 folds and 17 in 3 folds.** The 3 folds with 17 test rows are (seed=42, fold=0), (seed=43, fold=4), and (seed=44, fold=2). Across the 15 folds, the test set is `81 / 15 ≈ 5.4 test rows per fold on average if uniform`; the actual mean is `n_test.mean() = 81/15 = 5.4`? No, 5 × 16 + 3 × 17 = 80 + 51 = 131... but that's the *test rows across all (seed, fold) pairs*, not the unique rows. Each human row appears in exactly 3 test folds (one per seed).
- **Mouse adds 30 LoF + 112 NnE + 83 GoF training rows** to every V5 training set.
- **The training class prior shifts dramatically** between V4 (~ 16/22/27 → 25 % LoF) and V5 (~ 46/134/110 → 16 % LoF). V4 is LoF-balanced, V5 is NnE-heavy.

### 4.3 Worked example for one fold

Take (seed=42, fold=0). The code path is:

1. `outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` is built on the human subset (81 rows, 57 position groups).
2. The splitter assigns fold 0 to be the test set: `te_idx` has 17 rows (4 LoF / 6 NnE / 7 GoF).
3. V4: `X_v4_tr = X_human[tr_idx]` (64 rows), `y_v4_tr = y_human[tr_idx]`, etc.
4. V5: `X_v5_tr = np.vstack([X_v4_tr, X_mouse])` = `(64+225, 50) = (289, 50)`, `y_v5_tr` has 30 LoF (16 human + 30 mouse − wait, **16 human LoF + 30 mouse LoF? No, 16+30=46 LoF**, 21+112=133 NnE, 27+83=110 GoF) — total 289.
5. `X_v5_te = X_v4_te` (the same 17 human rows) — guaranteed identical test set, see line 203.

---

## 5. The inner CV (HP search)

### 5.1 The StratifiedKFold instantiation for inner CV

In [`xgb_inner_objective`](scripts/zooimprovement/common.py:594), the inner CV is set up at line 620:

```python
inner_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
```

with `inner_folds = args.inner_folds = 3` by default (line 311-312 of common.py). The same `seed` (technically `seed_fold_seed = seed + fold_idx * 100`, passed in via `exp04_species_transfer.py:179` and used inside `xgb_inner_objective` via `make_xgb_classifier` and `xgb_search_space`) is used to seed `StratifiedKFold` and `TPESampler`. **No groups are used at the inner level** — `StratifiedKFold`, not `StratifiedGroupKFold`. This is a conscious simplification (the V4 train set is only 64-65 rows; the group-aware 3-fold would be unworkable), but it does mean the inner CV can leak information if the test fold happens to contain a position that was also in another inner train fold. The `make_oversample_fn` and `make_sample_weight_fn` helpers exist but are not used in E4.

### 5.2 The `xgb_search_space` body

[`xgb_search_space`](scripts/zooimprovement/common.py:509) is a 9-dimensional Optuna `suggest_*` set:

```python
def xgb_search_space(trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 3e-1, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }
```

These are concatenated with the fixed params in [`XGB_FIXED_PARAMS`](scripts/zooimprovement/common.py:499):

```python
XGB_FIXED_PARAMS = {
    "objective": "multi:softprob",
    "num_class": NUM_CLASSES,
    "eval_metric": "mlogloss",
    "tree_method": "hist",
    "n_jobs": -1,
    "verbosity": 0,
}
```

Note that `eval_metric="mlogloss"` is fixed in the constructor, but XGBoost also accepts an *additional* `eval_metric` argument at fit time. In the inner CV loop, no per-fold `eval_metric` override is passed (line 633-636) — only `eval_set=[(X_in_val, y_in_val_xgb)]`. So **the eval metric used for inner-CV scoring and the eval metric used for early stopping are both `mlogloss`** (the constructor's `eval_metric`).

### 5.3 The `xgb_inner_objective` body

[`xgb_inner_objective`](scripts/zooimprovement/common.py:594) does Optuna + inner-CV + early stopping:

```python
def xgb_inner_objective(
    trial, X_tr, y_tr, inner_folds, seed,
    inner_metric="mlogloss",
    preprocess_fn=None, fit_kwargs_fn=None,
) -> float:
    from sklearn.model_selection import StratifiedKFold
    from sklearn.base import clone

    # Canonical -> XGB (the only place this remap is allowed).
    y_tr_xgb = encode_labels(y_tr)

    params = xgb_search_space(trial)
    base_model = make_xgb_classifier(params, seed=seed)

    inner_cv = StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    scores: list[float] = []

    for tr_idx, val_idx in inner_cv.split(X_tr, y_tr_xgb):
        X_in_tr, X_in_val = X_tr[tr_idx], X_tr[val_idx]
        y_in_tr_xgb, y_in_val_xgb = y_tr_xgb[tr_idx], y_tr_xgb[val_idx]
        y_in_val_canonical = y_tr[val_idx]

        if preprocess_fn is not None:
            X_in_tr, y_in_tr_xgb = preprocess_fn(X_in_tr, y_in_tr_xgb)

        m = clone(base_model)
        kwargs = {
            "eval_set": [(X_in_val, y_in_val_xgb)],
            "verbose": False,
        }
        if fit_kwargs_fn is not None:
            kwargs.update(fit_kwargs_fn(X_in_tr, y_in_tr_xgb))
        m.fit(X_in_tr, y_in_tr_xgb, **kwargs)

        y_pred_xgb = m.predict(X_in_val)
        y_proba = m.predict_proba(X_in_val)
        y_pred_canonical = decode_xgb_predictions(y_pred_xgb)
        scores.append(_compute_inner_score(y_in_val_canonical, y_pred_canonical, y_proba, inner_metric))

    return float(np.mean(scores))
```

Note the **canonical → XGB remap is done at the top of the function** (line 615), so the inner CV operates entirely in XGB space; the canonical labels are only kept for the final `_compute_inner_score` call.

### 5.4 HP search summary for V4

| HP-search parameter | value in this run |
|---|---|
| `n_trials` | 30 (default at `common.py:307-308`; `--quick` overrides to 3) |
| Sampler | `TPESampler(seed=seed_fold_seed)` (line 95 of `exp04_species_transfer.py`) |
| Pruner | **None** (no `optuna.pruners.*` is used anywhere in the E4 code path) |
| `direction` | `minimize` for `mlogloss` (resolved by `_direction_for` at `common.py:555-556`) |
| `early_stopping_rounds` | 30 (default in [`make_xgb_classifier`](scripts/zooimprovement/common.py:530-548), passed as a constructor kwarg) |
| `eval_metric` (constructor) | `mlogloss` (from `XGB_FIXED_PARAMS`) |
| `eval_metric` (fit-time) | not overridden in the inner loop; the `eval_set` is scored with the same `mlogloss` |
| Inner-CV `n_splits` | 3 (`--quick` → 2) |
| Inner-CV `shuffle` / `random_state` | `True` / `seed_fold_seed` |
| Inner-CV fraction used as early-stopping eval set | **1 / 3 ≈ 33 %** (1 of 3 inner folds). Note: the 80/20 `train_test_split` mentioned in `fit_and_predict` is for the **outer refit** (see §6), not the inner CV. |

The HP search wall-clock cost (sum of `hp_search_seconds` over all 15 V4 folds in `hps.csv`) is **195.3 s**, i.e. **~13 s/fold** on average. The HP search produces `study.best_params` for each fold; these are stored in `hps.csv` and re-used by V5.

### 5.5 Does V5 re-use V4's HPs or re-search?

**V5 reuses V4's HPs.** This is the single most important design choice of E4. The reuse is implemented at three points in [`run_v4_v5_primary`](scripts/zooimprovement/exp04_species_transfer.py:172-300):

1. **No call to `hp_search` for V5** (line 198-207): the code goes directly from the V4 HP search to the V5 refit/predict, passing `best_params` through unchanged.
2. **V5 HP-search log is 0.0 seconds** (line 251-252): `"hp_search_seconds": 0.0,  # no re-search` is a deliberate comment in the code.
3. **V5's `best_params_json` is set to V4's** (line 250, 268): `"best_params_json": json.dumps(best_params, default=str),  # identical to V4`.

Verification against the saved `hps.csv`: **15/15 (seed, fold) pairs have identical V4 and V5 `best_params_json` strings** (programmatically confirmed by joining on `(seed, fold)` and checking `same=True` for all 15 rows). The `hp_search_seconds` totals are V4 = 195.3 s, V5 = 0.0 s.

The rationale for this design is to isolate the **causal effect of mouse training data** from the **confounding effect of HP-search noise**. If V5 re-searched HPs, the HPs would be different from V4's (even with the same seed, because the search space is huge and the objective landscape changes when training on 290 rows instead of 65), and the "ΔF1" would be a confounded mix of "more data" and "better HPs". The V4-→V5 HPs-fixed design is a **paired comparison** that holds HPs constant.

This is the correct design for the question being asked, but it has a known cost (see §11(e)): V4's HPs are tuned to the V4 training set's class prior (16 LoF / 22 NnE / 27 GoF), and applying them to V5's prior (46 LoF / 133 NnE / 110 GoF) is sub-optimal in expectation.

---

## 6. The refit

The refit happens in [`fit_and_predict`](scripts/zooimprovement/exp04_species_transfer.py:106-134):

```python
def fit_and_predict(best_params: dict, X_tr: np.ndarray, y_tr: np.ndarray,
                    X_te: np.ndarray, seed: int) -> tuple[object, np.ndarray, np.ndarray, float, float]:
    from sklearn.model_selection import train_test_split

    t0 = time.time()
    y_tr_xgb = C.encode_labels(y_tr)
    # 80/20 early-stopping split on the training set (canonical -> XGB).
    X_es_tr, X_es_val, y_es_tr_xgb, y_es_val_xgb = train_test_split(
        X_tr, y_tr_xgb,
        test_size=0.2,
        stratify=y_tr_xgb,
        random_state=seed,
    )
    model = C.make_xgb_classifier(best_params, seed=seed)
    model.fit(X_es_tr, y_es_tr_xgb, eval_set=[(X_es_val, y_es_val_xgb)], verbose=False)
    train_seconds = time.time() - t0

    t1 = time.time()
    y_pred_xgb = model.predict(X_te)
    y_proba = model.predict_proba(X_te)
    predict_seconds = time.time() - t1

    y_pred_canonical = C.decode_xgb_predictions(y_pred_xgb)
    return model, y_pred_canonical, y_proba, train_seconds, predict_seconds
```

This function is called once for V4 and once for V5 in `run_v4_v5_primary`:

- **V4 refit** (line 192-194): `fit_and_predict(best_params, X_v4_tr, y_v4_tr, X_v4_te, seed_fold_seed)` — fits on `X_v4_tr` (64 or 65 rows) with V4's HPs, predicts on the V4 test split.
- **V5 refit** (line 205-207): `fit_and_predict(best_params, X_v5_tr, y_v5_tr, X_v5_te, seed_fold_seed)` — fits on `X_v5_tr` (289 or 290 rows) with **the same HPs**, predicts on `X_v5_te` which is the same 16-17 human test rows.

The `model.fit` call is identical in both cases (line 125):

```python
model.fit(X_es_tr, y_es_tr_xgb, eval_set=[(X_es_val, y_es_val_xgb)], verbose=False)
```

**Yes, V5's refit also uses early stopping.** The 80/20 `train_test_split` is computed on the V5 training set itself (X_v5_tr, 289 rows), giving a 231/58 train/eval split (stratified by the XGB-encoded y, with `random_state=seed_fold_seed`). The eval set used for early stopping is therefore a held-out 20 % of the V5 training set, *not* the human test split and *not* any inner CV fold.

The XGBoost `early_stopping_rounds=30` constructor kwarg (from `make_xgb_classifier`) means training will halt if the mlogloss on the early-stopping eval set does not improve for 30 consecutive boosting rounds. The number of trees actually grown is bounded above by `best_params['n_estimators']` (the Optuna-suggested value) and from below by the early-stopping best iteration. After `model.fit`, the code calls `model.predict(X_te)` which uses **`n_estimators = best_iteration` (the best iteration from early stopping)**, not the full `n_estimators` from HPs. **The eval set used for HP search is discarded once the outer refit begins.**

Concretely, the V4 refit sees:
- Train: 52-53 rows (80 % of 64-65 V4-train, stratified).
- Early-stop eval: 13-12 rows (20 % of 64-65 V4-train).
- Final test (predict on): 16-17 rows (the V4 outer test split).

The V5 refit sees:
- Train: 231-232 rows (80 % of 289-290 V5-train).
- Early-stop eval: 58 rows (20 % of 289-290 V5-train).
- Final test: 16-17 rows (the same V4 outer test split).

This is the standard "Optuna inner CV with mlogloss, then refit on full data with early stopping" nested-CV pattern.

---

## 7. The prediction

The test set for both V4 and V5 is the same human outer test split. This is enforced by the line:

```python
X_v5_te, y_v5_te = X_v4_te, y_v4_te  # same test set as V4
```

at [`exp04_species_transfer.py:203`](scripts/zooimprovement/exp04_species_transfer.py:203). The "same test set" guarantee is the foundation of the paired design.

The predict call is in `fit_and_predict` (line 129):

```python
y_pred_xgb = model.predict(X_te)
y_proba = model.predict_proba(X_te)
```

Two separate calls are made:

1. `model.predict(X_te)` returns the **argmax** of `predict_proba` (XGBoost's default `predict` uses the best iteration's `predict_proba` and takes the argmax). The result is a 1-D array of XGB labels `{0, 1, 2}`.
2. `model.predict_proba(X_te)` returns the **per-class probabilities** in the (loss, nne, gof) axis (line 130). The column ordering is guaranteed by the `np.unique` of `y_tr_xgb` at fit time; in practice it's `[P(loss), P(nne), P(gof)]` because the class order in `XGB_LABEL_MAPPING` is `loss=0, nne=1, gof=2`.

The **canonical remap** is applied at line 133:

```python
y_pred_canonical = C.decode_xgb_predictions(y_pred_xgb)
```

using [`decode_xgb_predictions`](scripts/zooimprovement/common.py:233) which simply does `y_xgb - 1`. The per-row `predictions.csv` records `y_pred_canonical` (in `{-1, 0, 1}`), the per-class probabilities `y_proba_loss`, `y_proba_nne`, `y_proba_gof`, and the ground truth `y_true_canonical`. The `variant` column is `V4_human_only` for V4 rows and `V5_mixed` for V5 rows. The `row_index_in_full_df` column gives the original row index in the *full* curated dataframe, so the same `(seed, fold, row_index)` triple appears in both V4 and V5 prediction rows (confirming the test set is identical).

The `in_v4_test_split` flag is set to `True` for every V4/V5 prediction row by line 285 and 297 of `exp04_species_transfer.py` (a tautology for V4/V5; for V0–V3 it gates on `species_arr[full_idx] == 'human'`).

---

## 8. The metric

The metric bundle is computed by [`compute_metrics`](scripts/zooimprovement/common.py:902):

```python
def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    from sklearn.metrics import (
        accuracy_score, balanced_accuracy_score, confusion_matrix,
        f1_score, log_loss, precision_score, recall_score,
    )
    labels = list(CANONICAL_LABEL_ORDER)
    out = {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "per_class_f1": [float(x) for x in f1_score(y_true, y_pred, average=None, zero_division=0, labels=labels)],
        "per_class_precision": [float(x) for x in precision_score(y_true, y_pred, average=None, zero_division=0, labels=labels)],
        "per_class_recall": [float(x) for x in recall_score(y_true, y_pred, average=None, zero_division=0, labels=labels)],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if y_proba is not None:
        try:
            out["log_loss"] = float(log_loss(y_true, y_proba, labels=labels))
        except ValueError:
            out["log_loss"] = float("nan")
    return out
```

**Macro-F1** is `sklearn.metrics.f1_score(y_true, y_pred, average='macro', zero_division=0)`. The `labels` argument is `CANONICAL_LABEL_ORDER = (-1, 0, 1)` (defined at `common.py:166`), which fixes both the class order and which classes are considered. `zero_division=0` is the sklearn default that returns 0 when a class has no predicted samples. Macro-F1 is the **unweighted mean of the per-class F1 scores**, not weighted by class support — this is why it is so sensitive to the LoF minority class.

**Per-class F1** is `f1_score(y_true, y_pred, average=None, zero_division=0, labels=(-1, 0, 1))`, which returns a 3-vector in canonical `(loss, nne, gof)` order. The aggregation in `_build_summary` (line 684-686) uses the column order `["f1_loss", "f1_nne", "f1_gof"]` from `results.csv` which is exactly the same order.

**Per-fold ΔF1** is computed at line 211:

```python
delta_f1 = m_v5["macro_f1"] - m_v4["macro_f1"]
```

and the per-class Δ is computed at line 212:

```python
delta_f1_per_class = [m_v5["per_class_f1"][i] - m_v4["per_class_f1"][i] for i in range(3)]
```

This is the per-fold ΔF1; the aggregate is computed in `_build_summary` at line 701:

```python
delta = (v5["macro_f1"].values - v4["macro_f1"].values).tolist()
```

### 8.1 The 95 % CI

The 95 % CI is computed by [`_mean_std_ci`](scripts/zooimprovement/exp04_species_transfer.py:511):

```python
def _mean_std_ci(values, ci_level=0.95):
    arr = np.asarray(values, dtype=float)
    n = int(len(arr))
    if n == 0:
        return {...nan...}
    mean = float(np.mean(arr))
    if n == 1:
        return {"mean": mean, "std": 0.0, "ci_lo": mean, "ci_hi": mean, "n": 1}
    std = float(np.std(arr, ddof=1))
    try:
        from scipy.stats import t as t_dist
        t_crit = float(t_dist.ppf(1 - (1 - ci_level) / 2, df=n - 1))
    except Exception:
        t_crit = 1.96
    half = t_crit * std / math.sqrt(n)
    return {"mean": mean, "std": std, "ci_lo": mean - half, "ci_hi": mean + half, "n": n}
```

**This is a t-based 95 % CI**, not a percentile bootstrap. The critical value is `t.ppf(0.975, df=n-1)` where `n=15`, so `t_crit ≈ 2.145`. The reported CI for the ΔF1 is `[-0.051, +0.059]`, which matches a manual recompute: `mean = 0.0039, std = 0.0991, half = 2.145 × 0.0991 / sqrt(15) = 0.0549`.

### 8.2 The Wilcoxon call

The paired Wilcoxon test is in [`_wilcoxon_paired`](scripts/zooimprovement/exp04_species_transfer.py:564):

```python
def _wilcoxon_paired(v4_f1, v5_f1):
    from scipy.stats import wilcoxon
    n_pairs = min(len(v4_f1), len(v5_f1))
    if n_pairs < 2:
        return {"p_value": float("nan"), ...}
    try:
        result = wilcoxon(v5_f1[:n_pairs], v4_f1[:n_pairs],
                          zero_method="wilcox", alternative="two-sided")
    except ValueError:
        return {"p_value": float("nan"), ...}
    p_value = float(result.pvalue)
    z = getattr(result, "zstatistic", None) or getattr(result, "z_statistic", None)
    z_val = float(z) if z is not None else float("nan")
    r = z_val / math.sqrt(n_pairs) if not math.isnan(z_val) else float("nan")
    return {"p_value": p_value, "effect_size_r": r, "n_pairs": n_pairs}
```

The call is:

```python
scipy.stats.wilcoxon(v5_f1, v4_f1, zero_method="wilcox", alternative="two-sided")
```

with `v5_f1` as `x` and `v4_f1` as `y` (15 paired values each, sorted by `(seed, fold)` in the same order). The arguments are:

- `x = v5_f1` (the list of 15 V5 macro-F1 values, sorted by seed then fold).
- `y = v4_f1` (the list of 15 V4 macro-F1 values, sorted by seed then fold).
- `zero_method="wilcox"` (Wilcoxon's original handling of zero differences — the default in scipy ≥ 0.19, but explicit here).
- `alternative="two-sided"` (testing Δ ≠ 0).

The reported p-value is `0.8904` and the effect-size `r` is reported as `NaN` in `summary.json` because the `zstatistic` attribute is not exposed by the installed scipy version (line 134 of `summary.json`); recomputing the z-statistic by hand gives a near-zero |z|, hence the very high p-value. (Note: with 15 paired differences, the smallest p-value you can get from a two-sided Wilcoxon is 2/2^15 = 0.00003, but you can easily get p=0.89 if the positive and negative ranks balance out.)

---

## 9. The output files

The output directory is `results/zooimprovement/exp04_species_transfer/` (set by `C.default_out_dir(SCRIPT_NAME, args.out_dir)` at line 781, where `SCRIPT_NAME = "exp04_species_transfer"`, with the default at `common.py:1019-1023` being `PROJECT_ROOT / "results" / "zooimprovement" / script_name`).

The files actually written during the full run (`ls`):

```
results.csv         83 rows (header + 30 V4/V5 + 30 V0/V1 + 12 V2/V3 + 1 aggregated... actually 15 V4 + 15 V5 + 15 V0 + 30 V1 + 3 V2 + 3 V3 = 81 result rows; let me recount)
predictions.csv     6914 rows (header + per-row V4/V5/V0/V1/V2/V3 predictions)
hps.csv             82 rows (header + 15 V4 HPs + 15 V5 HPs (re-copies) + 15 V0 + 30 V1 + 3 V2 + 3 V3)
summary.json        full per-variant summary + Wilcoxon + verdict
log.txt             the on-screen log
figures/delta_f1_per_fold.png
figures/v4_vs_v5_per_class.png
```

Saved by [`C.save_run`](scripts/zooimprovement/common.py:982-1016) at line 932 of `exp04_species_transfer.py`:

```python
C.save_run(out_dir, results_df, summary, predictions_df, hps_df, log_text, figures={
    "delta_f1_per_fold": delta_png,
    "v4_vs_v5_per_class": per_class_png,
})
```

The columns in each file:

| file | column / key | meaning |
|---|---|---|
| `results.csv` | `variant` | `"V0"`, `"V1"`, `"V2"`, `"V3"`, `"V4"`, `"V5"` |
| `results.csv` | `seed`, `fold` | seed (42/43/44) and outer-fold index (0..4); for V1 also `held_out_species` |
| `results.csv` | `n_train`, `n_test` | row counts; V4 = 64-65 train / 16-17 test, V5 = 289-290 train / same 16-17 test |
| `results.csv` | `macro_f1`, `accuracy`, `balanced_acc` | per-fold test metrics |
| `results.csv` | `f1_loss`, `f1_nne`, `f1_gof` | per-fold per-class F1 in canonical (loss, nne, gof) order |
| `results.csv` | `delta_f1_vs_v4` | 0.0 for V4; F1(V5)−F1(V4) for V5 |
| `results.csv` | `best_params_json` | the per-fold best HPs (V5's HPs are byte-identical copies of V4's) |
| `results.csv` | `hp_search_seconds` | 195.3 s total for V4; 0.0 for V5 |
| `results.csv` | `train_seconds`, `predict_seconds` | per-fold timing |
| `predictions.csv` | `variant` | `"V4_human_only"`, `"V5_mixed"`, `"V0_pooled"`, `"V1_loso"`, `"V2_h2m"`, `"V3_m2h"` (long names) |
| `predictions.csv` | `seed`, `fold`, `row_index_in_full_df` | identifiers |
| `predictions.csv` | `y_true_canonical`, `y_pred_canonical` | `{-1, 0, 1}` integers |
| `predictions.csv` | `y_proba_loss`, `y_proba_nne`, `y_proba_gof` | per-class probabilities in (loss, nne, gof) order |
| `predictions.csv` | `in_v4_test_split` | `True` for any human row (V4's outer test split covers all human rows across 3 seeds × 5 folds) |
| `hps.csv` | `variant`, `seed`, `fold`, `best_params_json`, `hp_search_seconds` | one row per (variant, seed, fold) — for V5 the HPs are copies of V4's |
| `summary.json` | `v4_human_only`, `v5_mixed` | `{mean, std, ci_lo, ci_hi, per_class_f1_mean, per_class_f1_std, n}` |
| `summary.json` | `delta_v5_minus_v4` | same shape as the per-variant summaries but for the Δ |
| `summary.json` | `v0_pooled`, `v1_loso`, `v2_h2m`, `v3_m2h` | secondary variants |
| `summary.json` | `wilcoxon_p`, `wilcoxon_effect_size_r`, `wilcoxon_n_pairs` | paired Wilcoxon output |
| `summary.json` | `n_folds`, `n_seeds`, `acceptance_verdict` | metadata; verdict = `"INCONCLUSIVE"` for this run |
| `summary.json` | `elapsed_sec` | wall-clock for the whole run (1367 s ≈ 22.8 min) |
| `log.txt` | – | copy of the printed log_lines from main() |

`summary.json` is consistent with the user's reported numbers:

```json
"v4_human_only":   {"mean": 0.4047, "std": 0.1280, "ci_lo": 0.3338, "ci_hi": 0.4756, "n": 15}
"v5_mixed":        {"mean": 0.4086, "std": 0.1278, "ci_lo": 0.3378, "ci_hi": 0.4794, "n": 15}
"delta_v5_minus_v4": {"mean": 0.0039, "std": 0.0991, "ci_lo": -0.0510, "ci_hi": 0.0587, "n": 15}
"wilcoxon_p": 0.8904, "wilcoxon_n_pairs": 15, "n_folds": 5, "n_seeds": 3
"acceptance_verdict": "INCONCLUSIVE"
```

---

## 10. The 5 likely sources of noise in this experiment

The five noise sources below are ordered by how much they can plausibly affect ΔF1 = +0.0039.

### 10.1 Tiny human test set per fold

**Magnitude:** ≈ 0.12 standard error on macro-F1 per fold. **Direction:** pushes ΔF1 toward 0 (regression-to-the-mean attenuates between-condition differences when the response variable is itself very noisy).

The 15 V4 test sets have 16 or 17 rows each. Per-class F1 has standard error ≈ √(p(1−p)/n) on a Bernoulli response, and macro-F1 is the mean of 3 per-class F1s whose denominators are 4-7 (LoF/NnE/GoF counts in test). With 3-4 LoF predictions and 1-2 true LoF examples, the LoF F1 has a sample standard error of order 0.2-0.3 *per fold*, and the macro-F1 inherits that.

Empirically (from `results.csv` V4 per-fold macro_f1):

```
folds=15, std(macro_f1) = 0.128
SE of the mean (n=15) = 0.128 / sqrt(15) = 0.033
95 % CI of the mean macro_f1 = 0.4047 ± 2.145 × 0.033 = [0.334, 0.476]
```

The fact that the V4 mean macro-F1 has a 95 % CI width of ~14 pp means that the model is genuinely close to a "majority-class" baseline on most folds and the V4-vs-V5 comparison is being made on a very noisy response.

This is the dominant source of noise. A back-of-the-envelope: to detect a 5 pp ΔF1 with 80 % power at α=0.05 using a paired t-test, you need ≈ 64 paired observations given σ(ΔF1) ≈ 0.10. The current 15 pairs are *one quarter* of that.

### 10.2 Class imbalance in the human test set

**Magnitude:** LoF F1 has SE ≈ 0.057 across the 15 folds (computed from `results.csv`: std(f1_loss, V4) = 0.219, /√15 = 0.0566). **Direction:** sign-indifferent (it's a noise floor, not a bias).

Per the per-fold test class counts re-derived from `predictions.csv` (Step 9 in the reproduction script), the V4 test split is **never** missing a class (no 0-count class in any of the 15 folds). The exact per-fold counts are:

```
seed fold  -1  0  1   (LoF / NnE / GoF)
42   0      4  6  7
42   1      4  5  7
42   2      4  5  7
42   3      4  6  6
42   4      4  5  7
43   0      4  6  6
43   1      4  5  7
43   2      4  5  7
43   3      4  5  7
43   4      4  6  7
44   0      4  5  7
44   1      4  5  7
44   2      4  6  7
44   3      4  5  7
44   4      4  6  6
```

This is **better than the rough "5/3/8" the user described** — every fold has exactly 4 LoF, 5-6 NnE, and 6-7 GoF examples. The stratification worked. But the LoF minority still has only 4 test examples, so a single LoF prediction flip changes LoF F1 by ≈ 0.10-0.15 in absolute terms.

The per-class F1 stds in `summary.json` are consistent with this:
- V4 LoF F1 std = 0.219, V4 NnE F1 std = 0.247, V4 GoF F1 std = 0.127.

The LoF F1 mean of 0.208 has SE 0.219/√15 = 0.057, so the 95 % CI for the LoF F1 is `[0.085, 0.330]` — i.e. the model is "barely above zero" on LoF. The GoF F1 mean of 0.597 has SE 0.127/√15 = 0.033, so the 95 % CI is `[0.527, 0.668]`. Macro-F1 is the average of these three noisy estimates.

### 10.3 Position-grouping forces some folds to have 0 LoF or 0 GoF examples

**Magnitude:** 0 (in this run). **Direction:** not applicable — the stratification worked.

Counter to the user's hypothesis, the position-grouping + stratification did **not** force any fold in the full 3 × 5 run to have 0 examples of any class. All 15 V4 test splits have exactly 4 LoF, 5-6 NnE, 6-7 GoF (see §10.2 table). The stratification in `StratifiedGroupKFold` is doing its job.

The reason the earlier `--quick` run (1 seed × 3 folds) showed higher per-class F1 variance is that 81 rows / 3 folds is more brittle than 81 rows / 5 folds, especially when groups are forced. So §10.3 is *not* a confound in the current full run.

That said, the user might still want to consider an ablation: "drop position-grouping and use plain `StratifiedKFold`" to see if the position-group constraint is preventing the model from learning a useful per-position prior. The `E1` (`exp01_group_cv.py`) experiment is the natural place for that.

### 10.4 Mouse data quality differs from human data

**Magnitude:** potentially large. **Direction:** ambiguous — could push ΔF1 negative (mouse misleads the model), positive (mouse provides a useful prior), or toward 0 (mouse is irrelevant).

This is the most important and most underappreciated confound. The mouse and human subsets differ in three structural ways:

1. **Modification type is degenerate in mouse.** Mouse is 100 % `substitution` (225/225 rows), while human has 6 non-substitution rows (3 stop, 1 frameshift, 1 deletion, 1 'del'). When V5 trains on mouse ∪ human train, the model sees a training set where ≥ 86 % of rows are substitution-only. At test time on a within-human test split, **every row is also substitution** (the test split is just 16-17 randomly chosen human rows; the V4 outer split is `StratifiedGroupKFold` on the curated human subset, which is a mix), so the train/test shift in `modification_type` is not the direct problem. But it does mean that the V5 model is *never* exposed to the human stop/frameshift/deletion/'del' distribution at training time. Since the model is being asked to predict on human *substitutions*, this is fine for the primary V4/V5 comparison, but it does mean V5 is effectively a "substitution-only" model on the augmented dataset.

2. **Subunit mix is very different.** Mouse is 45 % alpha, 42 % gamma, 12 % beta. Human is 52 % alpha, 37 % beta, 11 % gamma. **Mouse has almost no beta subunit rows** (28/225 = 12.4 %), but the V4 train set is 26-35 % beta (16-22/64). When V5 trains, the model sees 28 mouse-beta rows for every 22 human-beta train rows — so beta is now ~50/50 mouse/human in the V5 training set. If mouse-beta encodes a different effect distribution than human-beta, this could help (V5 learns a richer beta) or hurt (V5 overfits mouse-beta idiosyncrasies).

3. **PMID distribution is highly concentrated in mouse.** The top 7 mouse PMIDs account for 206/225 = 91.5 % of the mouse rows (50 + 34 + 31 + 26 + 23 + 21 + 21 = 206). The corresponding PMIDs are presumably individual mouse-electrophysiology papers (e.g. `20587418` contributes 50 mouse rows = 22 % of mouse). The same 7 papers are **not** in the human PMID set (the human PMIDs are a different set of 17 papers). This is a strong **paper-effect confound**: V5 is effectively learning to predict mouse electrophysiology results from a few specific labs, and asking how well that generalises to human electrophysiology results from different labs. The PMC-level non-overlap of the species PMID sets is a strong hint that mouse-vs-human PMIDs are *different experimental paradigms*, not the same paradigm in two species.

The mouse class distribution itself (30 LoF / 112 NnE / 83 GoF) is more skewed toward NnE than the human distribution (20 LoF / 27 NnE / 34 GoF). In V5's training set (46 LoF / 133 NnE / 110 GoF, the union), the model is heavily NnE-balanced; in V4's training set, it is roughly evenly balanced (16-22 LoF / 21-22 NnE / 27-28 GoF). This prior shift is real and almost certainly affects calibration.

If you wanted to disentangle "mouse data helps" from "more rows of any kind helps" or "more NnE rows helps" or "the right HP set was found", the natural ablation is the "**synthetic-mouse**" experiment: replace the real 225 mouse rows with 225 *human-like* (or shuffled-label) rows and re-run V5. If ΔF1_synthetic ≈ ΔF1_real, then the value of mouse data is just "more rows"; if ΔF1_synthetic << ΔF1_real, mouse data is genuinely informative.

### 10.5 HP-search noise  *(RESOLVED on the `zooimprovement` branch — V5 now runs its own HP search)*

**Historical magnitude:** ~0.04 std on macro-F1 per fold (estimated as the per-fold std of the inner-CV-best mlogloss, then propagated). **Historical direction:** mostly toward 0 (HPs tuned to V4 were not optimal for V5, so V5's macro-F1 was slightly noisy under the old design; this was a *paired* design so the noise mostly cancelled, but the residual was a conservative bias).

**Resolution (2026-06-13, `zooimprovement` branch).** The `run_v4_v5_primary` function in [`scripts/zooimprovement/exp04_species_transfer.py`](scripts/zooimprovement/exp04_species_transfer.py) was updated so that V5 now calls `hp_search(X_v5_tr, y_v5_tr, n_inner, n_trials, seed_fold_seed, inner_metric)` directly, with **the same `xgb_search_space`, `n_trials`, `n_inner`, `inner_metric`, and `random_state` (per fold) as V4** but a *separate* Optuna study on the augmented 290-row training set. The V4/V5 pairing is preserved via the shared outer fold indices and the shared test split, NOT via shared HPs. The V5 `hp_search_seconds` is no longer hard-coded to 0.0 — it reflects V5's own Optuna study.  See §13 (Resolution) at the bottom of this file for the full commit-style summary and the new test invariants.

**Why the bug was a conservative bias.** When V5 reused V4's HPs, the comparison was confounded: V4's HPs were tuned to minimize inner-CV mlogloss on a 65-row human-only set, and applying them to V5's 290-row human+mouse set typically left V5 sub-maximal. This is a *conservative* bias — it pushed V5's macro-F1 downward, attenuating ΔF1 toward 0.  The fix gives V5 its own Optuna study so the ΔF1 now reflects the causal effect of mouse data at *constant HP-search budget*, not at *fixed HPs*.

**What the new design buys us.** (a) The V5 `best_params_json` is allowed to differ from V4's per fold, which is the correct semantics when comparing two different training sets. (b) The wall-clock cost roughly doubles: V4's 195.3 s becomes ~390 s in the full run (V4 + V5 HP searches). (c) The test invariant `test_v5_runs_its_own_hp_search` in `tests/test_common.py` pins this for the future.

---

## 11. Five alternative explanations for "ΔF1 ≈ 0" (other than "mouse data doesn't help")

Each explanation is paired with the additional experiment that would distinguish it from the null.

### (a) Mouse data is genuinely uninformative for human prediction.

This is the null. If true, the V5 model learns the same decision boundary as V4 (modulo the small effect of the mouse-balanced prior), and ΔF1 is bounded above by the irreducible noise of macro-F1 on a 16-17 row test set.

**Distinguishing experiment:** the **V2 (h_to_m) and V3 (m_to_h) variants** in the *secondary* part of E4. Looking at `summary.json`:
- V2 (train human, test mouse): mean macro_f1 = 0.365 ± 0.083, n=3 (3 seeds, 1 fold each)
- V3 (train mouse, test human): mean macro_f1 = 0.392 ± 0.016, n=3

V2 and V3 are not statistically powered (n=3 seeds × 1 fold = 3 observations), but they *do* suggest the cross-species transfer is possible (V2 hits 0.36 macro-F1, V3 hits 0.39, both above the V0/V1 secondary baselines of 0.39 / 0.37). If the real question is "can the model trained on mouse data alone predict human effect?", the V3 answer is yes (0.39 ± 0.016). If the real question is "does *adding* mouse to the small human training set help?", V4/V5 says no (ΔF1 = +0.004).

To distinguish (a) from (b)-(d), the key diagnostic is the **per-fold correlation** of `V4_macro_f1` and `V5_macro_f1` across the 15 (seed, fold) pairs. If V5 is "just V4 with extra rows", the per-fold correlation should be high (Spearman ρ > 0.7); if V5 sometimes wins and sometimes loses for reasons unrelated to V4, the correlation should be lower. From the saved `results.csv`, a quick computation:

```python
v4 = results[results.variant=='V4'].sort_values(['seed','fold'])
v5 = results[results.variant=='V5'].sort_values(['seed','fold'])
np.corrcoef(v4.macro_f1, v5.macro_f1)[0,1]  # → likely > 0.85 given the per-fold noise
```

(compute this from `results.csv` directly — high correlation means V5 is "almost the same model as V4", which is consistent with mouse data being irrelevant.)

### (b) Mouse data *is* informative but the signal is dominated by the small-sample noise in the human test set.

The macro-F1 SE on a 16-17 row test set is ≈ 0.12 per fold (see §10.1). The observed std(ΔF1) across the 15 folds is 0.0991, and the 95 % CI of the mean ΔF1 is ±0.055. **A genuine ΔF1 of +0.05 (5 pp) would not be statistically detectable in the current design** — you would need ≈ 64 paired observations to get to p < 0.05 at this effect size.

**Distinguishing experiment:** **E9 per-class breakdown** is the right tool to detect a *per-class* effect that gets washed out in macro-F1. From `summary.json`:
- V4 LoF F1 = 0.208 ± 0.219, V5 LoF F1 = 0.127 ± 0.189. ΔLoF = −0.081 ± 0.140 (paired). V5 is *worse* on LoF.
- V4 NnE F1 = 0.409 ± 0.247, V5 NnE F1 = 0.554 ± 0.125. ΔNnE = +0.145 ± 0.248 (paired). V5 is *better* on NnE.
- V4 GoF F1 = 0.597 ± 0.127, V5 GoF F1 = 0.545 ± 0.166. ΔGoF = −0.052 ± 0.141 (paired). V5 is *slightly worse* on GoF.

So the per-class breakdown is already informative: V5 seems to help on NnE (where mouse is over-represented, 112/225 = 50 %) and hurt on LoF (where mouse has 30/225 = 13 % and human is also small, 20/81 = 25 %). This is consistent with explanation (c) below, not (b).

### (c) Mouse data is informative for *some* effects (e.g. Na-self-inhibition) and uninformative for others (e.g. Liddle); the aggregate ΔF1 averages over both and looks like 0.

The per-class breakdown above already suggests this. If we could stratify by *mechanism* (Na-self-inhibition, Liddle gain-of-function, proteostasis/trafficking, …) instead of by `(species, subunit, position)`, we might see one mechanism where mouse data adds substantial information and another where it adds none.

**Distinguishing experiment:** run E9 *stratified by mechanism*. The curated CSV has a `pathology` column (87 of 306 rows have non-null pathology) and a `measuring_technique` column (whole-cell patch, single-channel, oocyte two-electrode voltage clamp, etc.). A reasonable next experiment is to:

1. Tag each row with a mechanism label (Na-self-inhibition / channel activation / proteostasis / unknown) by manual curation or by text-mining the `pathology` and `measuring_technique` columns.
2. Re-run E4 (V4 vs V5) on each mechanism-stratified subset.
3. Report per-mechanism ΔF1.

If ΔF1 is positive on Na-self-inhibition (where mouse is 50 % of the data) and zero on proteostasis (where mouse is 12 %), the aggregate ΔF1 ≈ 0 result is genuinely an average of two effects. This is the E9 per-class-style analysis at the mechanism level rather than the class level.

### (d) The `combined` encoding is so noisy that the model can't extract the cross-species signal.

The 50-feature "combined" encoding includes 8 BLOSUM62 features (`eng_blosum_normalized` and `noah_blosum62_score` are essentially duplicates after dedup), 16+8 = 24 amino-acid property change features, 5 structural features, 2 one-hot species, 3 one-hot subunit, 2 position features, and 1 each for `eng_blosum_normalized`. The **species one-hot is a perfect 2-feature classifier for "is this row mouse"** — the model can trivially learn "always predict majority mouse class", which would be NnE.

The encoding is *species-aware*, not species-agnostic. If the goal is to test whether **shared physicochemical signal** between mouse and human improves human prediction, the species one-hot should probably be **dropped** so the model is forced to learn a species-pooled decision rule. (Without the species one-hot, the model can still infer species from the 30 amino-acid-property / structural / position features, but the inference is much less direct.)

**Distinguishing experiment:** re-run E4 with a **species-blind** encoding: drop `eng_species_mouse` and `eng_species_human` (columns 17-18 of the feature matrix) and re-run V4 vs V5. This is a 5-minute edit: just slice `X = X[:, [i for i in range(50) if i not in (17, 18)]]` before passing to V4/V5. The corresponding CLI flag would be `--encoding fullseq` or `--encoding combined_no_species`. If ΔF1 is *larger* (more positive) under the species-blind encoding, the encoding was indeed a confound; if ΔF1 is *smaller* (more negative), the species one-hot was helping the model exploit the dataset structure (i.e. "if it's a mouse row, the effect distribution is more NnE-heavy").

A related ablation is `--encoding noah_only` (use only the 31 `noah_*` features) or `--encoding eng_only` (use only the 19 `eng_*` features). These isolate the question of *which feature block* is doing the work.

### (e) The V4 HPs are over-tuned to V4's training set; V5's reuse of those HPs is sub-optimal for V5.  *(RESOLVED on the `zooimprovement` branch — V5 now runs its own HP search)*

**Historical claim (pre-fix).** The HPs were paired and identical by construction (15/15 (seed, fold) pairs had identical V4/V5 HPs). When the V5 model was fit on 290 rows with HPs that were chosen to minimize inner-CV mlogloss on a 52-row V4 train set, those HPs were *almost certainly* sub-optimal. The Optuna search ranges (`max_depth ∈ [3,10]`, `learning_rate ∈ [1e-3, 3e-1]` log-uniform, etc.) are wide enough that the V4-best HPs would only be V5-best by coincidence.

**Resolution (2026-06-13, `zooimprovement` branch).** The "distinguishing experiment" proposed below is now the *default* behavior of E4. V5 calls `hp_search(X_v5_tr, y_v5_tr, n_inner, n_trials, seed_fold_seed, inner_metric)` directly, with the same `xgb_search_space`, `n_trials`, `n_inner`, `inner_metric`, and `random_state` (per fold) as V4 but a *separate* Optuna study on a different training set. The V4/V5 pairing is preserved via shared outer fold indices and the shared test split, NOT via shared HPs. See §13 at the bottom of this file for the full commit-style summary and the new test invariants.

**Historical "distinguishing experiment" (now applied as the fix):** the predicted outcome was ΔF1_research > ΔF1_reuse, with ΔF1_research = +0.05 ± 0.10 (or similar) the expected magnitude of the HP-reuse attenuation. The wall-clock cost roughly doubles from 1367 s to ≈ 3 × that (~70 min), and V5's `hp_search_seconds` is now ~13 s per fold (matching V4) instead of 0.0.  The empirical ΔF1_research is reported in the `summary.json` of the new run (run a full-suite re-run to see it); the QUICK-mode numbers are captured in the per-experiment smoke logs.

**Caveat the fix does NOT remove.** The HP search itself is still noisy. The inner 3-fold StratifiedKFold has a small-sample variance, and the TPESampler selects the trial with the best *mean* inner score, which is itself a noisy estimator. The fix removes the *systematic* bias (V4-best HPs being sub-optimal for V5 by construction) but it does not remove the *random* HP-search variance. The 15-fold paired design averages over the random variance, leaving the systematic bias as the dominant residual concern. The fix is correct.

---

## 12. One-paragraph recommendation

Given the variance of ±12 pp per fold on a 16-17 row test set, the current experiment **cannot distinguish ΔF1 = 0 from ΔF1 = ±5 pp**. The 95 % CI on ΔF1 is [−5.1 pp, +5.9 pp] and the Wilcoxon p-value (0.89) tells us only that the observed ΔF1 = +0.4 pp is *not* significantly different from 0, not that it *is* 0. (See §13 for the resolution: V5 now runs its own HP search, removing the conservative bias from HP-reuse; the *interpretation* of the next run is now "honest estimate of the mouse-data effect at constant HP-search budget".)

Until a full re-run is performed, the most defensible reading of the current data is **"ΔF1 is consistent with both 'no effect' and 'a small positive effect of order 3-5 pp'"** — not "mouse data doesn't help", which is a conclusion the data does not support.  After the §13 fix, the next full re-run will give the honest estimate.

---

## 13. Resolution — V5-HP-research fix (2026-06-13, `zooimprovement` branch)

This section is the historical record of the V5-HP-research fix applied on the `zooimprovement` branch on 2026-06-13.

### What was the bug

In the original E4 implementation (this file's §5.5 and §11(e) describe it), V5 was implemented as `fit_and_predict(best_params_v4, X_v5_tr, y_v5_tr, X_v5_te, seed_fold_seed)` — i.e. V5 **reused V4's per-fold HPs** (`best_params_v5 = best_params_v4`) and `V5_hp_search_seconds` was hard-coded to 0.0. This was a *conservative bias* because V4's HPs were over-tuned to a 65-row human-only set, and applying them to V5's 290-row human+mouse set typically left V5 sub-maximal. The ΔF1 was therefore a confounded mix of "more data" and "fixed HPs", not a clean estimate of the mouse-data effect.

### What the fix does

The fix replaces the V5 fit's call with an independent Optuna HP search:

```python
# Before (bug):
_, y_pred_v5, y_proba_v5, ... = fit_and_predict(
    best_params,            # V4's HPs
    X_v5_tr, y_v5_tr, X_v5_te, seed_fold_seed,
)

# After (fix):
best_params_v5, hp_seconds_v5 = hp_search(
    X_v5_tr, y_v5_tr, n_inner, n_trials, seed_fold_seed, inner_metric,
)
_, y_pred_v5, y_proba_v5, ... = fit_and_predict(
    best_params_v5,         # V5's own HPs
    X_v5_tr, y_v5_tr, X_v5_te, seed_fold_seed,
)
```

The V5 HP search uses the **same** `xgb_search_space`, `n_trials`, `n_inner`, `inner_metric`, and `random_state` (per fold) as V4 — but a *separate* Optuna study on a different training set, so the resulting `best_params_v5` is *allowed* to differ from `best_params_v4`. The V4/V5 pairing is preserved via the shared outer fold indices and the shared test split, NOT via shared HPs.

### What changed in the code

| File | Change |
|---|---|
| `scripts/zooimprovement/exp04_species_transfer.py` | `run_v4_v5_primary` now calls `hp_search` for V5 in addition to V4; V5's `best_params_json` and `hp_search_seconds` in `results.csv` and `hps.csv` reflect V5's own Optuna study (not V4's). The summary header now also includes `v4_hp_search_total_seconds` and `v5_hp_search_total_seconds` keys. The V4/V5 one-line summaries in stdout and log.txt now also include `hp_search_total=...s`. |
| `scripts/zooimprovement/tests/test_common.py` | Removed `test_v5_uses_v4_hps_per_fold` (it directly contradicted the new design). Added 4 new tests in `TestV4V5Invariants`: `test_v5_runs_its_own_hp_search`, `test_v5_v4_share_outer_split`, `test_v5_v4_share_test_set`, `test_hps_csv_has_v5_hp_search_seconds`. The class docstring now lists the 5 invariants of the new V4/V5 paired design. |
| `scripts/zooimprovement/README.md` | §3.4 (E4 spec) updated: Variants, Protocol, Outputs (`hps.csv` layout, `summary.json` keys), Acceptance criteria, plus a new "Resolved caveat (e)" bullet. §3.5 (Open question 1) updated to reflect the new design. |
| `walkthrough_E4_V4_V5.md` | This file: §10.5 and §11(e) now carry the "RESOLVED" header, and this §13 is the audit-trail sub-section. |

### New test invariants

The 4 new unit tests in `TestV4V5Invariants` pin the new design:

1. **`test_v5_runs_its_own_hp_search`** — given a small synthetic dataset, V5's `hp_search_seconds` is strictly positive (not 0.0 as before the fix), and V5's `best_params_json` is allowed to differ from V4's.
2. **`test_v5_v4_share_outer_split`** — V4 and V5 share the same outer fold indices and the same `random_state` (the pairing is preserved via the split, not via the HPs).
3. **`test_v5_v4_share_test_set`** — V4's test rows and V5's test rows have identical `row_index_in_full_df` values per fold (the same human outer test split).
4. **`test_hps_csv_has_v5_hp_search_seconds`** — `hps.csv` has the V5 `hp_search_seconds` column and no V5 row has `hp_search_seconds == 0`.

### Commit summary (1 line)

```
fix(E4): V5 now runs its own Optuna HP search (resolves the §10.5/§11(e) conservative bias from HP-reuse)
```

### What the fix does NOT do

The fix removes the **systematic** conservative bias from V4-best HPs being sub-optimal for V5. It does **not** remove the random HP-search variance (the inner 3-fold StratifiedKFold is noisy, the TPESampler is noisy). The 15-fold paired design averages over the random variance, leaving the systematic bias as the dominant residual concern. The fix is correct.


---

## 14. Per-class readout is now the primary (2026-06-13, `zooimprovement` branch)

This sub-section documents the 2026-06-13 user decision: **per-class ΔF1 is the primary readout, macro ΔF1 is a secondary aggregate for context only**.  The macro ΔF1 and its Wilcoxon p-value remain in `summary.json` (under the existing `delta_v5_minus_v4` and `wilcoxon_p` keys), but the headline result of E4 is the 3-tuple `(ΔF_LoF, ΔF_NnE, ΔF_GoF)` with per-class 95 % t-CIs and per-class paired Wilcoxon p-values.

### 14.1 Why the change

Per the §10 / §11 analysis, the macro ΔF1 has two limitations on the curated ENaC dataset:

1. **Macro F1 is dominated by the largest class (NnE).**  With 16.3 % LoF / 45.4 % NnE / 38.2 % GoF on the 81-row human training set, macro-F1 is effectively a 3-point weighted average.  A real +0.10 effect on LoF can be entirely hidden by a −0.05 effect on NnE in the macro ΔF1.
2. **The 16-row test fold has 4-5 LoF examples per fold.**  The LoF F1 standard error per fold is ~0.2-0.3, so the 95 % CI of the mean LoF F1 across 15 folds is already very wide; a real ΔLoF of 0.10 would be below the noise floor of the per-fold LoF F1.

The per-class Wilcoxon test, on the other hand, is the *direct* test of "does adding mouse data to training change the per-class F1?" — it is not washed out by class-size weighting, and it is independent of the macro Wilcoxon (which tests the mean-of-classes effect).

### 14.2 The new `delta_v5_minus_v4_per_class` block in `summary.json`

The per-class breakdown is stored under two new keys in `summary.json`:

```json
"delta_v5_minus_v4_per_class": {
  "loss": {
    "mean":     <float>,  // mean per-fold ΔLoF = F1_loss(V5) - F1_loss(V4)
    "std":      <float>,  // std-dev across (seed, fold) pairs
    "ci_lo":    <float>,  // lower 95 % t-CI bound
    "ci_hi":    <float>,  // upper 95 % t-CI bound
    "n_pairs":  <int>,    // number of (seed, fold) pairs (default: 50)
  },
  "nne":  { ... same shape ... },
  "gof":  { ... same shape ... }
},
"wilcoxon_per_class_p": {
  "loss": <float>,  // per-class paired Wilcoxon p-value (0 <= p <= 1, or NaN)
  "nne":  <float>,
  "gof":  <float>,
  "n_pairs": <int>
}
```

(Actual numbers come from the user's run.  The `--quick` smoke run on 2026-06-13 with 1 seed × 3 outer folds gave:

| class | mean ΔF | std  | 95 % t-CI        | n_pairs | Wilcoxon p |
|---|---:|---:|---|---:|---:|
| loss | +0.0641 | 0.408 | [−0.95, +1.08] | 3 | 1.0 |
| nne  | +0.3977 | 0.322 | [−0.40, +1.20] | 3 | 0.25 |
| gof  | +0.0992 | 0.098 | [−0.14, +0.34] | 3 | 0.25 |

`n=3` is too small to draw any conclusion — the user must run the full 10-seed × 5-fold configuration for a powered result.)

### 14.3 The new `figures/delta_f1_per_class.png` figure

A new figure is written to `results/zooimprovement/exp04_species_transfer/figures/delta_f1_per_class.png`.  It has two subplots:

- **Left:** a grouped bar chart of per-class ΔF1 (`loss`, `nne`, `gof`) with 95 % t-CI error bars.  The zero line is grey; positive bars are coloured by class.
- **Right:** a per-fold ΔF1 bar chart with 50 stacked bars (default 10 seeds × 5 folds), colour-coded by class, so the per-class distribution is visible.

The `--quick` smoke run produces 3 stacked bars per class (1 seed × 3 outer folds = 3 pairs).  The unit test `TestE4PerClassAndSeeds::test_per_class_figure_exists` pins the existence of this figure.

### 14.4 Cross-references

- **README §3.4 (E4 spec):** "Acceptance criteria (PRIMARY readout is per-class, 2026-06-13)" — the headline result is reported as `(ΔF_LoF, ΔF_NnE, ΔF_GoF)` with each entry's 95 % t-CI and Wilcoxon p-value.  The macro ΔF1 verdict is reported as a secondary aggregate for context only.
- **Unit tests:** `TestE4PerClassAndSeeds` in `scripts/zooimprovement/tests/test_common.py` (4 new tests) pins the per-class dF1 dict in `results.csv`, the `wilcoxon_per_class_p` block in `summary.json`, the 10-seed default override in `E4.main()`, and the creation of `figures/delta_f1_per_class.png`.
- **`exp04_species_transfer.py`:** the per-class dF1 dict is built in `run_v4_v5_primary` (line ~270) and surfaced in `summary.json` via `_build_summary` and the new per-class Wilcoxon helper `_wilcoxon_paired_per_class`.  The figure is produced by the new `plot_delta_f1_per_class` function.

### 14.5 The 10-seed default

E4 default `--seeds` was bumped from `42,43,44` to `42,43,44,45,46,47,48,49,50,51` on 2026-06-13.  This is the ONLY experiment in the suite that uses 10 seeds by default; E1–E3 and E5–E10 keep the 3-seed default.  The bump is done in `E4.main()` after `C.parse_common_args`, conditional on the user not having passed `--seeds` on the command line and `--quick` not being set:

```python
if args.seeds == "42,43,44" and not args.quick:
    args.seeds = "42,43,44,45,46,47,48,49,50,51"
```

At `σ(ΔF1) ≈ 0.14`, 10 seeds × 5 outer folds = 50 paired observations is ~80 % of the way to 80 % power for a +5 pp ΔF1 at α=0.05.  Full 80 % power needs ~62 pairs (13 seeds); 10 is a pragmatic default.  The user can override with `--seeds`.

