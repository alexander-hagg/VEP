#!/usr/bin/env python3
"""
Generate all LaTeX table files for the VEP paper from v3 CSV results.

Reads v3 results from results/zooimprovement_hpc_v3/ and writes to paper/tables/.
Consolidates what v2 did across 3 separate scripts into a single script.

Usage:
    python scripts/paper/generate_v3_stats_tables.py
    python scripts/paper/generate_v3_stats_tables.py --pdb 6BQN
    python scripts/paper/generate_v3_stats_tables.py --pdb 6WTH
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SPECIES_DIR = PROJECT_ROOT / "results" / "zooimprovement_hpc_v3" / "species_transfer"
DEFAULT_ABLATION_DIR = PROJECT_ROOT / "results" / "zooimprovement_hpc_v3" / "ablation"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "paper" / "tables"
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "2026-07-14_VEP_Revised_Data_KL.csv"
DEFAULT_DATA_SOURCE = PROJECT_ROOT / "data" / "mutant_data_annotated.csv"

# Ensure project root is importable.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from vep.data.loader import _load_curated_format

MODELS_ORDERED = [
    "logistic_regression",
    "svm_linear",
    "svm_rbf",
    "knn",
    "gaussian_nb",
    "random_forest",
    "lightgbm",
    "xgboost",
    "catboost",
    "mlp",
]

MODEL_NAMES_SHORT = {
    "logistic_regression": "LR",
    "svm_linear": "SVM-Lin",
    "svm_rbf": "SVM-RBF",
    "knn": "KNN",
    "gaussian_nb": "GNB",
    "random_forest": "RF",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "mlp": "MLP",
}

ENCODINGS = ["ordinal", "onehot", "fullseq", "combined", "combined_no_physchem"]
ENCODING_NAMES = {
    "ordinal": "Ordinal",
    "onehot": "One-hot",
    "fullseq": "Full-seq",
    "combined": "Features",
    "combined_no_physchem": "No-Physchem",
}

CONDITIONS = ["human_only", "mouse_only", "mixed"]
CONDITION_NAMES = {
    "human_only": "Human-only",
    "mouse_only": "Mouse-only",
    "mixed": "Mixed",
}

ABLATION_GROUPS = [
    "full",
    "drop_physicochemical",
    "drop_structural",
    "drop_sequential_evolutionary",
    "only_physicochemical",
    "only_structural",
    "only_sequential_evolutionary",
]

ABLATION_GROUP_LABELS = {
    "full": "Full",
    "drop_physicochemical": "$-$Physchem",
    "drop_structural": "$-$Struct",
    "drop_sequential_evolutionary": "$-$Seq",
    "only_physicochemical": "Only Physchem",
    "only_structural": "Only Struct",
    "only_sequential_evolutionary": "Only Seq/Evo",
}

SEED_LIST = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]


# ─── Data Loading ────────────────────────────────────────────────────────────


def load_species_transfer_data(pdb: str, base_dir: Path, tag: str) -> pd.DataFrame:
    """
    Load results.csv for all 4 encodings under a given PDB.

    Supports two directory layouts:
    1. Per-encoding (``submit_all_v3_max_parallel.sh``)::
           {base_dir}/{pdb}/{tag}_{encoding}/results.csv
    2. Per-(model, encoding) (``submit_all_v3_medium_parallel.sh``)::
           {base_dir}/{pdb}/{tag}_{encoding}_{model}/results.csv

    Tries layout 1 first; if no per-encoding directories exist, falls back
    to layout 2 and aggregates by encoding.

    Returns a DataFrame with columns:
        model, encoding, condition, macro_f1, f1_lof, f1_nne, f1_gof
    """
    import re

    pdb_dir = base_dir / pdb
    rows = []

    # ---- Try per-encoding layout first (layout 1) ----
    found_encoding_dirs = False
    for enc in ENCODINGS:
        enc_dir = pdb_dir / f"{tag}_{enc}"
        csv_path = enc_dir / "results.csv"
        if csv_path.exists():
            found_encoding_dirs = True
            break

    if found_encoding_dirs:
        # Layout 1: per-encoding directories
        for enc in ENCODINGS:
            enc_dir = pdb_dir / f"{tag}_{enc}"
            csv_path = enc_dir / "results.csv"
            if not csv_path.exists():
                print(f"[WARN] Missing: {csv_path}")
                continue
            df = pd.read_csv(csv_path)
            df["encoding"] = enc
            for _, row in df.iterrows():
                try:
                    pcf = json.loads(row["per_class_f1"].replace("'", '"'))
                    rows.append(
                        {
                            "model": row["model"],
                            "encoding": enc,
                            "condition": row["condition"],
                            "macro_f1": row["macro_f1"],
                            "f1_lof": pcf[0],
                            "f1_nne": pcf[1],
                            "f1_gof": pcf[2],
                        }
                    )
                except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
                    print(f"[WARN] Failed to parse per_class_f1 for {row['model']}/{enc}: {e}")
                    continue
    else:
        # ---- Layout 2: per-(model, encoding) or per-(model, encoding, seed-group) ----
        # Group directories by (encoding, model_name) to aggregate seed groups.
        # Directory names: {tag}_{enc}_{model} or {tag}_{enc}_{model}_seeds{start}_{end}
        seeds_pattern = re.compile(r"^(.*?)_seeds\d+_\d+$")
        grouped_dfs = {}  # (enc, model_name) -> list of DataFrames

        for enc in ENCODINGS:
            model_dirs = sorted(pdb_dir.glob(f"{tag}_{enc}_*"))
            for md in model_dirs:
                csv_path = md / "results.csv"
                if not csv_path.exists():
                    print(f"[WARN] Missing: {csv_path}")
                    continue
                # Infer model name: strip "{tag}_{enc}_" prefix, then strip _seeds* suffix
                dir_suffix = md.name[len(tag) + len(enc) + 2:]
                m = seeds_pattern.match(dir_suffix)
                model_name = m.group(1) if m else dir_suffix

                df = pd.read_csv(csv_path)
                key = (enc, model_name)
                if key not in grouped_dfs:
                    grouped_dfs[key] = []
                grouped_dfs[key].append(df)

        # Concatenate within each (encoding, model) group, then emit rows
        for (enc, model_name), frames in sorted(grouped_dfs.items()):
            combined_df = pd.concat(frames, ignore_index=True)
            for _, row in combined_df.iterrows():
                try:
                    pcf = json.loads(row["per_class_f1"].replace("'", '"'))
                    rows.append(
                        {
                            "model": row["model"],
                            "encoding": enc,
                            "condition": row["condition"],
                            "macro_f1": row["macro_f1"],
                            "f1_lof": pcf[0],
                            "f1_nne": pcf[1],
                            "f1_gof": pcf[2],
                        }
                    )
                except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
                    print(f"[WARN] Failed to parse per_class_f1 for {row['model']}/{enc}: {e}")
                    continue

    result_df = pd.DataFrame(rows)
    if result_df.empty:
        print(f"[ERROR] No data loaded for PDB={pdb}")
        sys.exit(1)
    print(f"  Loaded {len(result_df)} rows from species_transfer/{pdb} ({'per-encoding' if found_encoding_dirs else 'per-model'} layout)")
    return result_df


def load_species_transfer_data_no_physchem(pdb: str, base_dir: Path, tag: str = "v3_hpc_no_physchem") -> pd.DataFrame:
    """
    Load no-physicochemical results for KNN and RF from seed-group directories.

    The no-physicochem experiment (run_species_transfer_no_physchem.py) writes results with:
    - encoding = "combined_no_physchem"
    - tag = "v3_hpc_no_physchem"
    - Only knn and random_forest models
    - All models in a single CSV per seed-group directory::

        {base_dir}/{pdb}/{tag}_seeds{start}_{end}/results.csv

    The CSV contains rows for both knn and random_forest, distinguished by the
    ``model`` column.

    Returns a DataFrame with the same schema as load_species_transfer_data():
        model, encoding, condition, macro_f1, f1_lof, f1_nne, f1_gof
    """
    import re

    pdb_dir = base_dir / pdb
    rows = []

    # The no-physicochem experiment saves ALL models into a single CSV per
    # seed-group directory: {tag}_seeds{start}_{end}/results.csv
    seed_dirs = sorted(pdb_dir.glob(f"{tag}_seeds*"))
    for sd in seed_dirs:
        csv_path = sd / "results.csv"
        if not csv_path.exists():
            print(f"[WARN] Missing no-physchem: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        for _, row in df.iterrows():
            try:
                pcf = json.loads(row["per_class_f1"].replace("'", '"'))
                rows.append(
                    {
                        "model": row["model"],
                        "encoding": "combined_no_physchem",
                        "condition": row["condition"],
                        "macro_f1": row["macro_f1"],
                        "f1_lof": pcf[0],
                        "f1_nne": pcf[1],
                        "f1_gof": pcf[2],
                    }
                )
            except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
                print(f"[WARN] Failed to parse per_class_f1 for {row['model']}/no_physchem: {e}")
                continue

    result_df = pd.DataFrame(rows)
    print(f"  Loaded {len(result_df)} rows from species_transfer/{pdb} (no-physicochem, tag={tag})")
    return result_df


def load_ablation_data(pdb: str, base_dir: Path, tag: str) -> pd.DataFrame:
    """
    Load results.csv for all 10 models under all three PDB conditions.

    The ablation CSV uses:
      - 'condition' column for the feature group (full, drop_physicochemical, etc.)
      - 'test_macro_f1' column for the F1 score
      - 'encoding' is always 'combined' (single encoding)

    Loads from 6BQN (human), 6WTH (mouse), and 6WTH_6BQN (mixed) subdirectories
    and adds a 'condition' column to track the training condition.

    Returns a DataFrame with columns:
        model, feature_group, condition, macro_f1
    """
    PDB_CONDITION_MAP = {
        "6BQN": "human_only",
        "6WTH": "mouse_only",
        "6WTH_6BQN": "mixed",
    }

    rows = []
    for pdb_cond, train_cond in PDB_CONDITION_MAP.items():
        for model in MODELS_ORDERED:
            # ---- Try per-model directory first (layout 1) ----
            model_dir = base_dir / pdb_cond / f"{tag}_{model}"
            csv_path = model_dir / "results.csv"
            df = None
            if csv_path.exists():
                df = pd.read_csv(csv_path)
            else:
                # ---- Layout 2: per-(model, seed-group) directories ----
                pdb_path = base_dir / pdb_cond
                seed_dirs = sorted(pdb_path.glob(f"{tag}_{model}_seeds*"))
                seed_frames = []
                for sd in seed_dirs:
                    scsv = sd / "results.csv"
                    if scsv.exists():
                        sdf = pd.read_csv(scsv)
                        if not sdf.empty:
                            seed_frames.append(sdf)
                if seed_frames:
                    df = pd.concat(seed_frames, ignore_index=True)
                else:
                    print(f"[WARN] Missing ablation: {csv_path} (no per-model or per-seed-group dirs found)")
                    continue

            for _, row in df.iterrows():
                rows.append(
                    {
                        "model": row["model"],
                        "feature_group": row["condition"],  # condition column stores the feature group
                        "condition": train_cond,
                        "macrof1": row["test_macro_f1"],    # test_macro_f1 column
                    }
                )
    result_df = pd.DataFrame(rows)
    # Rename macrof1 column to macro_f1 for consistency with species transfer
    if "macrof1" in result_df.columns:
        result_df = result_df.rename(columns={"macrof1": "macro_f1"})
    if result_df.empty:
        print(f"[ERROR] No ablation data loaded for any PDB")
        sys.exit(1)
    # Also log per-condition counts
    for pdb_cond in PDB_CONDITION_MAP:
        n = len(result_df[result_df["condition"] == PDB_CONDITION_MAP[pdb_cond]])
        print(f"  Loaded {n} rows from ablation/{pdb_cond} ({PDB_CONDITION_MAP[pdb_cond]})")
    return result_df


def _classify_effect_label(label) -> Optional[str]:
    """Map a single effect label to exactly one of 'GoF', 'LoF', 'NnE'.

    Uses first-match-wins ordering (GoF -> LoF -> NnE) so that every label is
    assigned to at most one class. This guarantees per-class counts partition
    the dataset and sum to the total, unlike independent substring masks which
    can double-count labels that match more than one pattern.
    """
    label_lower = str(label).lower()
    if "gof" in label_lower or "gain" in label_lower:
        return "GoF"
    if "lof" in label_lower or "loss" in label_lower:
        return "LoF"
    if "nne" in label_lower or "no" in label_lower or "neutral" in label_lower:
        return "NnE"
    return None


def load_dataset_stats(dataset_path: Path = DEFAULT_DATASET_PATH):
    """Load curated dataset and compute counts for stats.tex macros."""
    # Use the curated loader to handle the comma-delimited CSV and column name
    # standardisation (the curated file is comma-separated, not semicolon-separated).
    if dataset_path.exists():
        df = _load_curated_format(dataset_path)
    else:
        # Fallback to mutant_data_annotated.csv
        alt_path = PROJECT_ROOT / "data" / "mutant_data_annotated.csv"
        if alt_path.exists():
            df = pd.read_csv(alt_path, sep=";")
        else:
            print("[WARN] No dataset file found for stats")
            return {}

    # Restrict to the paper's analysis subset (use_flag == 'Y'), matching the
    # experiments, which call load_mutation_data(..., use_flag_filter=True).
    # Without this filter the counts include rows excluded from the paper,
    # inflating nTotal/nHuman and the per-class and per-subunit counts.
    if "use_flag" in df.columns:
        before = len(df)
        df = df[df["use_flag"].astype(str).str.upper() == "Y"].copy()
        if len(df) < before:
            print(
                f"  [stats] Filtered {before - len(df)} rows with use_flag != 'Y' "
                f"({len(df)} rows remain)"
            )

    # Count distinct literature sources from the curated, use_flag-filtered
    # dataset so that \nSources is consistent with \nTotal (both derive from
    # the same 296 included samples). The curated loader standardises the
    # original "Reference (PMID)" column to "pmid".
    if "Reference (PMID)" in df.columns:
        n_sources = int(df["Reference (PMID)"].dropna().nunique())
    elif "pmid" in df.columns:
        n_sources = int(df["pmid"].dropna().nunique())
    else:
        n_sources = 0

    # ── Extended dataset stats from cleaned_mutations.csv ──────────────
    cleaned_path = PROJECT_ROOT / "data" / "processed" / "cleaned_mutations.csv"
    raw_path = PROJECT_ROOT / "data" / "mutant_data.csv"
    conflict_path = PROJECT_ROOT / "data" / "processed" / "conflicting_annotations.csv"

    extended = {}

    if cleaned_path.exists():
        cdf = pd.read_csv(cleaned_path, sep=";")
        extended["nCleaned"] = len(cdf)
        # Unique PMIDs are counted from the curated, use_flag-filtered dataset
        # (see n_sources above) rather than the uncleaned cleaned_mutations.csv,
        # which would over-count sources not contributing to the 296 samples.
        extended["nSources"] = n_sources
        # Unique {subunit, position} combinations
        if "protein_subunit" in cdf.columns and "mutation_position" in cdf.columns:
            extended["nUniqPos"] = int(cdf.groupby(["protein_subunit", "mutation_position"]).ngroups)
        else:
            extended["nUniqPos"] = 0
        # Na+ self-inhibition count
        if "measuring_technique" in cdf.columns:
            mt = cdf["measuring_technique"].str.lower()
            extended["nNaSelf"] = int(mt.str.contains("self", na=False).sum())
            extended["nElectrophys"] = int(
                (mt.str.contains("electrophys", na=False)
                 & ~mt.str.contains("self", na=False)).sum()
            )
        else:
            extended["nNaSelf"] = 0
            extended["nElectrophys"] = 0
    else:
        extended["nCleaned"] = 0
        extended["nSources"] = n_sources
        extended["nUniqPos"] = 0
        extended["nNaSelf"] = 0
        extended["nElectrophys"] = 0

    # nRaw: line count of raw mutant_data.csv (minus header)
    if raw_path.exists():
        with open(raw_path) as f:
            raw_lines = sum(1 for _ in f)
        extended["nRaw"] = raw_lines - 1  # subtract header
    else:
        extended["nRaw"] = 0

    # nConflicting: line count of conflicting_annotations.csv (minus header)
    if conflict_path.exists():
        with open(conflict_path) as f:
            conflict_lines = sum(1 for _ in f)
        extended["nConflicting"] = conflict_lines - 1  # subtract header
    else:
        extended["nConflicting"] = 0

    # ── Clinical annotation counts from mutant_data_annotated.csv ──────
    # The curated CSV's Pathology column is sparse; the annotated file carries
    # the full clinical annotation for the paper's analysis subset
    # (Used in paper == True). Counts are derived from the Pathology column:
    # nClinical counts every annotated (non-null) entry, while the per-disease
    # counts match the leading disease label.
    annotated_path = PROJECT_ROOT / "data" / "mutant_data_annotated.csv"
    if annotated_path.exists():
        adf = pd.read_csv(annotated_path, sep=";")
        if "Used in paper" in adf.columns:
            adf = adf[adf["Used in paper"].astype(str).str.lower().isin(["true", "1", "y"])]
        if "Pathology" in adf.columns:
            path = adf["Pathology"].astype(str).str.lower()
            extended["nClinical"] = int(adf["Pathology"].notna().sum())
            extended["nLiddle"] = int(path.str.startswith("liddle", na=False).sum())
            extended["nCF"] = int(path.str.startswith("cf", na=False).sum())
            extended["nHypertension"] = int(path.str.startswith("hypertension", na=False).sum())
            extended["nPHA"] = int(path.str.startswith("pha", na=False).sum())
    else:
        extended["nClinical"] = 0
        extended["nLiddle"] = 0
        extended["nCF"] = 0
        extended["nHypertension"] = 0
        extended["nPHA"] = 0

    # ── End extended stats ─────────────────────────────────────────────

    # Try different possible column names for effect
    effect_col = None
    for col in ["effect", "functional_effect", "label", "class"]:
        if col in df.columns:
            effect_col = col
            break

    species_col = None
    for col in ["species", "Species"]:
        if col in df.columns:
            species_col = col
            break

    subunit_col = None
    for col in ["protein_subunit", "subunit", "Subunit"]:
        if col in df.columns:
            subunit_col = col
            break

    if effect_col is None:
        print("[WARN] No effect column found in dataset")
        return {}

    # Count classes. Each unique label is mapped to exactly one class via
    # _classify_effect_label(), so the class counts partition the dataset and
    # sum to nTotal.
    mapping = {}
    for label, count in df[effect_col].value_counts().items():
        class_key = _classify_effect_label(label)
        if class_key is not None:
            mapping[f"n{class_key}"] = mapping.get(f"n{class_key}", 0) + count

    n_total = sum(mapping.get(k, 0) for k in ["nGoF", "nLoF", "nNnE"])
    mapping["nTotal"] = n_total

    # Species counts
    if species_col is not None and effect_col is not None:
        for species in ["human", "mouse"]:
            sub = df[df[species_col].str.lower() == species]
            mapping[f"n{species.capitalize()}"] = len(sub)
            # Per-species class counts use the same exact label mapping as the
            # overall counts, so they partition the species subset and sum to
            # the species total (e.g. nHumanGoF + nHumanLoF + nHumanNnE == nHuman).
            for label, count in sub[effect_col].value_counts().items():
                class_key = _classify_effect_label(label)
                if class_key is not None:
                    col_key = f"n{species.capitalize()}{class_key}"
                    mapping[col_key] = mapping.get(col_key, 0) + count

    # Subunit counts
    if subunit_col is not None and effect_col is not None:
        for subunit in ["alpha", "beta", "gamma"]:
            sub = df[df[subunit_col].str.lower().str.contains(subunit, na=False)]
            mapping[f"n{subunit.capitalize()}"] = len(sub)

    # Percentages
    if mapping.get("nTotal", 0) > 0:
        mapping["pctGoF"] = round(mapping.get("nGoF", 0) / mapping["nTotal"] * 100, 1)
        mapping["pctLoF"] = round(mapping.get("nLoF", 0) / mapping["nTotal"] * 100, 1)
        mapping["pctNnE"] = round(mapping.get("nNnE", 0) / mapping["nTotal"] * 100, 1)

    # Merge extended stats into mapping
    mapping.update(extended)
    return mapping


# ─── Summary Stats Generation ────────────────────────────────────────────────


def generate_summary_stats(df: pd.DataFrame, output_path: Path):
    """
    Generate stats.tex with all summary macros.
    Overwrites the file from scratch.
    """
    # Compute per-model per-encoding per-condition means
    grouped = df.groupby(["model", "encoding", "condition"])["macro_f1"].agg(["mean", "std"]).reset_index()

    # Best mixed
    mixed = grouped[grouped["condition"] == "mixed"]
    best_mixed_idx = mixed["mean"].idxmax()
    best_mixed = mixed.loc[best_mixed_idx]
    best_mixed_model_short = MODEL_NAMES_SHORT.get(best_mixed["model"], best_mixed["model"])
    best_mixed_enc = ENCODING_NAMES.get(best_mixed["encoding"], best_mixed["encoding"])

    # Per-class F1 for the best mixed configuration (averaged over seeds/folds).
    # The best mixed model/encoding is looked up in the raw per-row DataFrame so
    # the per-class scores correspond exactly to the reported macro F1.
    bm_mask = (
        (df["model"] == best_mixed["model"])
        & (df["encoding"] == best_mixed["encoding"])
        & (df["condition"] == "mixed")
    )
    bm_rows = df[bm_mask]
    best_mixed_f_lof = bm_rows["f1_lof"].mean() if not bm_rows.empty else 0.0
    best_mixed_f_nne = bm_rows["f1_nne"].mean() if not bm_rows.empty else 0.0
    best_mixed_f_gof = bm_rows["f1_gof"].mean() if not bm_rows.empty else 0.0

    # Best human-only
    human = grouped[grouped["condition"] == "human_only"]
    best_human_idx = human["mean"].idxmax()
    best_human = human.loc[best_human_idx]
    best_human_model_short = MODEL_NAMES_SHORT.get(best_human["model"], best_human["model"])
    best_human_enc = ENCODING_NAMES.get(best_human["encoding"], best_human["encoding"])

    # Best mouse-only
    mouse = grouped[grouped["condition"] == "mouse_only"]
    best_mouse_idx = mouse["mean"].idxmax()
    best_mouse = mouse.loc[best_mouse_idx]
    best_mouse_model_short = MODEL_NAMES_SHORT.get(best_mouse["model"], best_mouse["model"])
    best_mouse_enc = ENCODING_NAMES.get(best_mouse["encoding"], best_mouse["encoding"])

    # Compute Δ (mixed - human) per model×encoding
    delta_df = compute_deltas(grouped)

    # Best Δ
    best_delta_idx = delta_df["delta"].idxmax()
    best_delta = delta_df.loc[best_delta_idx]
    # Find corresponding human-only and mixed F1
    best_delta_model_mask = (grouped["model"] == best_delta["model"]) & (grouped["encoding"] == best_delta["encoding"])
    best_delta_from = grouped[best_delta_model_mask & (grouped["condition"] == "human_only")]["mean"].values[0]
    best_delta_to = grouped[best_delta_model_mask & (grouped["condition"] == "mixed")]["mean"].values[0]
    best_delta_model_short = MODEL_NAMES_SHORT.get(best_delta["model"], best_delta["model"])
    best_delta_enc = ENCODING_NAMES.get(best_delta["encoding"], best_delta["encoding"])

    # Worst Δ
    worst_delta_val = delta_df["delta"].min()

    # Mean Δ
    mean_delta = delta_df["delta"].mean()

    # Count positive Δ
    n_positive = int((delta_df["delta"] > 0).sum())
    n_total = len(delta_df)

    # Per-encoding positive Δ counts
    feat_positive = int((delta_df[delta_df["encoding"] == "combined"]["delta"] > 0).sum())
    ord_positive = int((delta_df[delta_df["encoding"] == "ordinal"]["delta"] > 0).sum())

    # Mouse-only above baseline for feature encoding
    baseline = 0.33
    mouse_feat = grouped[(grouped["condition"] == "mouse_only") & (grouped["encoding"] == "combined")]
    n_feat_mouse_above = int((mouse_feat["mean"] > baseline).sum())
    mouse_ord = grouped[(grouped["condition"] == "mouse_only") & (grouped["encoding"] == "ordinal")]
    n_ord_mouse_above = int((mouse_ord["mean"] > baseline).sum())

    # Mouse-only worst for feature encoding
    worst_mouse_feat_f1 = mouse_feat["mean"].min()
    worst_mouse_feat_model = mouse_feat.loc[mouse_feat["mean"].idxmin(), "model"]
    worst_mouse_feat_model_short = MODEL_NAMES_SHORT.get(worst_mouse_feat_model, worst_mouse_feat_model)

    # ── Additional species-transfer summary macros ─────────────────────
    def _cond_mean(model, enc, cond):
        m = (grouped["model"] == model) & (grouped["encoding"] == enc) & (grouped["condition"] == cond)
        v = grouped.loc[m, "mean"].values
        return float(v[0]) if len(v) else 0.0

    # RF + No-Physchem human→mixed delta (the headline "best model" delta).
    best_delta_rf_np = _cond_mean("random_forest", "combined_no_physchem", "mixed") - _cond_mean(
        "random_forest", "combined_no_physchem", "human_only"
    )

    # Median delta across the 40 standard configurations (excluding No-Physchem).
    median_delta = float(
        np.median(delta_df[delta_df["encoding"] != "combined_no_physchem"]["delta"].values)
    )

    # KNN + Features mouse-only per-class F1 (averaged over seeds/folds).
    knn_feat_mouse = df[
        (df["model"] == "knn") & (df["encoding"] == "combined") & (df["condition"] == "mouse_only")
    ]
    mouse_feat_f_gof = knn_feat_mouse["f1_gof"].mean() if not knn_feat_mouse.empty else 0.0
    mouse_feat_f_nne = knn_feat_mouse["f1_nne"].mean() if not knn_feat_mouse.empty else 0.0
    mouse_feat_f_lof = knn_feat_mouse["f1_lof"].mean() if not knn_feat_mouse.empty else 0.0

    # Full-sequence mouse-only macro F1 range.
    seq_mouse = grouped[(grouped["condition"] == "mouse_only") & (grouped["encoding"] == "fullseq")]["mean"]
    best_seq_f = float(seq_mouse.max()) if not seq_mouse.empty else 0.0
    worst_seq_f = float(seq_mouse.min()) if not seq_mouse.empty else 0.0

    # Number of models whose mean mouse-only macro F1 across all encodings
    # exceeds the random baseline.
    mouse_all = grouped[grouped["condition"] == "mouse_only"]
    per_model_mouse_mean = mouse_all.groupby("model")["mean"].mean()
    n_mouse_above_random = int((per_model_mouse_mean > baseline).sum())

    # Number of models whose mouse-only feature-encoding macro F1 exceeds the
    # random baseline.
    n_mouse_feat_above = int((mouse_feat["mean"] > baseline).sum())

    # Per-model per-class deltas (mixed - human-only).
    pmd = compute_per_model_per_class_deltas(df)

    def _fmt_p(p: float) -> str:
        return "0.001" if p < 0.001 else f"{p:.3f}"

    # Write stats.tex
    lines = [
        "% Auto-generated by scripts/paper/generate_v3_stats_tables.py",
        "% Do not edit manually — re-run the script instead.",
        "",
        f"\\newcommand{{\\bestMixedModel}}{{{best_mixed_model_short}}}",
        f"\\newcommand{{\\bestMixedEncoding}}{{{best_mixed_enc}}}",
        f"\\newcommand{{\\bestMixedF}}{{${best_mixed['mean']:.3f} \\pm {best_mixed['std']:.3f}$}}",
        f"\\newcommand{{\\bestMixedFVal}}{{{best_mixed['mean']:.3f}}}",
        f"\\newcommand{{\\bestMixedFLoF}}{{{best_mixed_f_lof:.3f}}}",
        f"\\newcommand{{\\bestMixedFNnE}}{{{best_mixed_f_nne:.3f}}}",
        f"\\newcommand{{\\bestMixedFGoF}}{{{best_mixed_f_gof:.3f}}}",
        "",
        f"\\newcommand{{\\bestHumanModel}}{{{best_human_model_short}}}",
        f"\\newcommand{{\\bestHumanEncoding}}{{{best_human_enc}}}",
        f"\\newcommand{{\\bestHumanF}}{{${best_human['mean']:.3f} \\pm {best_human['std']:.3f}$}}",
        "",
        f"\\newcommand{{\\bestDeltaModel}}{{{best_delta_model_short}}}",
        f"\\newcommand{{\\bestDeltaEncoding}}{{{best_delta_enc}}}",
        f"\\newcommand{{\\bestDeltaVal}}{{$+{best_delta['delta']:.3f}$}}",
        f"\\newcommand{{\\bestDeltaFrom}}{{{best_delta_from:.3f}}}",
        f"\\newcommand{{\\bestDeltaTo}}{{{best_delta_to:.3f}}}",
        "",
        f"\\newcommand{{\\bestMouseModel}}{{{best_mouse_model_short}}}",
        f"\\newcommand{{\\bestMouseEncoding}}{{{best_mouse_enc}}}",
        f"\\newcommand{{\\bestMouseF}}{{{best_mouse['mean']:.3f}}}",
        "",
        f"\\newcommand{{\\worstDeltaVal}}{{{worst_delta_val:.3f}}}",
        f"\\newcommand{{\\nPositiveDelta}}{{{n_positive}}}",
        f"\\newcommand{{\\nTotalConfigs}}{{{n_total}}}",
        f"\\newcommand{{\\meanDelta}}{{{mean_delta:+.3f}}}",
        "",
        f"\\newcommand{{\\worstMouseFeatF}}{{{worst_mouse_feat_f1:.3f}}}",
        f"\\newcommand{{\\worstMouseFeatModel}}{{{worst_mouse_feat_model_short}}}",
        "",
        # Top-3 models by Δ (mixed - human-only)
        *[line for i, (_, row) in enumerate(delta_df.nlargest(3, "delta").iterrows()) for line in [
            f"\\newcommand{{\\topDeltaModel{['I','II','III'][i]}}}{{{MODEL_NAMES_SHORT.get(row['model'], row['model'])}}}",
            f"\\newcommand{{\\topDeltaEncoding{['I','II','III'][i]}}}{{{ENCODING_NAMES.get(row['encoding'], row['encoding'])}}}",
            f"\\newcommand{{\\topDeltaVal{['I','II','III'][i]}}}{{{row['delta']:+.3f}}}",
        ]],
        "",
        # Per-class delta bar figure models (KNN, SVM-RBF, MLP)
        "\\newcommand{\\deltaBarModelI}{KNN}",
        "\\newcommand{\\deltaBarModelII}{SVM-RBF}",
        "\\newcommand{\\deltaBarModelIII}{MLP}",
        "",
        "% Species-transfer summary macros",
        f"\\newcommand{{\\bestDeltaRFNP}}{{{best_delta_rf_np:+.3f}}}",
        f"\\newcommand{{\\medianDelta}}{{{median_delta:+.3f}}}",
        f"\\newcommand{{\\mouseFeatFGoF}}{{{mouse_feat_f_gof:.3f}}}",
        f"\\newcommand{{\\mouseFeatFNnE}}{{{mouse_feat_f_nne:.3f}}}",
        f"\\newcommand{{\\mouseFeatFLoF}}{{{mouse_feat_f_lof:.3f}}}",
        f"\\newcommand{{\\bestSeqF}}{{{best_seq_f:.3f}}}",
        f"\\newcommand{{\\worstSeqF}}{{{worst_seq_f:.3f}}}",
        f"\\newcommand{{\\nMouseAboveRandom}}{{{n_mouse_above_random}}}",
        f"\\newcommand{{\\nMouseFeatAbove}}{{{n_mouse_feat_above}}}",
        "",
        "% Per-model per-class deltas (mixed - human-only)",
        f"\\newcommand{{\\svmRbfFeaturesLoFDelta}}{{{pmd['svmRbfFeaturesLoFDelta']:+.3f}}}",
        f"\\newcommand{{\\svmRbfFeaturesLoFP}}{{{_fmt_p(pmd['svmRbfFeaturesLoFP'])}}}",
        f"\\newcommand{{\\mlpOnehotNnEDelta}}{{{pmd['mlpOnehotNnEDelta']:+.3f}}}",
        f"\\newcommand{{\\lrOnehotGoFDelta}}{{{pmd['lrOnehotGoFDelta']:+.3f}}}",
        f"\\newcommand{{\\xgbNoPhyschemLoFDelta}}{{{pmd['xgbNoPhyschemLoFDelta']:+.3f}}}",
        "",
    ]

    with open(output_path / "stats.tex", "w") as f:
        f.write("\n".join(lines))
    print(f"  Wrote {output_path / 'stats.tex'} (summary section)")


def append_dataset_stats(output_path: Path, dataset_path: Path = DEFAULT_DATASET_PATH):
    """Append dataset count macros to stats.tex."""
    stats = load_dataset_stats(dataset_path)
    if not stats:
        print("[WARN] No dataset stats available, using defaults")
        stats = {
            "nTotal": 296, "nHuman": 71, "nMouse": 225,
            "nGoF": 113, "nLoF": 45, "nNnE": 138,
            "pctGoF": 38.2, "pctLoF": 15.2, "pctNnE": 46.6,
            "nHumanGoF": 30, "nHumanLoF": 15, "nHumanNnE": 26,
            "nAlpha": 141, "nBeta": 53, "nGamma": 102,
        }

    lines = [
        "",
        "% Dataset statistics — auto-generated by generate_v3_stats_tables.py",
        f"\\newcommand{{\\nTotal}}{{{stats.get('nTotal', 296)}}}",
        f"\\newcommand{{\\nHuman}}{{{stats.get('nHuman', 71)}}}",
        f"\\newcommand{{\\nMouse}}{{{stats.get('nMouse', 225)}}}",
        "",
        f"\\newcommand{{\\nSources}}{{{stats.get('nSources', 30)}}}",
        f"\\newcommand{{\\nRaw}}{{{stats.get('nRaw', 502)}}}",
        f"\\newcommand{{\\nCleaned}}{{{stats.get('nCleaned', 362)}}}",
        f"\\newcommand{{\\nConflicting}}{{{stats.get('nConflicting', 76)}}}",
        f"\\newcommand{{\\nUniqPos}}{{{stats.get('nUniqPos', 251)}}}",
        f"\\newcommand{{\\nNaSelf}}{{{stats.get('nNaSelf', 185)}}}",
        f"\\newcommand{{\\nElectrophys}}{{{stats.get('nElectrophys', 167)}}}",
        "",
        f"\\newcommand{{\\nAlpha}}{{{stats.get('nAlpha', 141)}}}",
        f"\\newcommand{{\\nBeta}}{{{stats.get('nBeta', 53)}}}",
        f"\\newcommand{{\\nGamma}}{{{stats.get('nGamma', 102)}}}",
        "",
        f"\\newcommand{{\\nGoF}}{{{stats.get('nGoF', 113)}}}",
        f"\\newcommand{{\\nLoF}}{{{stats.get('nLoF', 45)}}}",
        f"\\newcommand{{\\nNnE}}{{{stats.get('nNnE', 138)}}}",
        f"\\newcommand{{\\pctGoF}}{{{stats.get('pctGoF', 38.2)}}}",
        f"\\newcommand{{\\pctLoF}}{{{stats.get('pctLoF', 15.2)}}}",
        f"\\newcommand{{\\pctNnE}}{{{stats.get('pctNnE', 46.6)}}}",
        "",
        "% Per-species class counts (human only)",
        f"\\newcommand{{\\nHumanGoF}}{{{stats.get('nHumanGoF', 30)}}}",
        f"\\newcommand{{\\nHumanLoF}}{{{stats.get('nHumanLoF', 15)}}}",
        f"\\newcommand{{\\nHumanNnE}}{{{stats.get('nHumanNnE', 26)}}}",
        "",
    ]

    with open(output_path / "stats.tex", "a") as f:
        f.write("\n".join(lines))
    print(f"  Appended dataset stats to {output_path / 'stats.tex'}")


def append_additional_macros(stats: dict, output_path: Path):
    """Append dataset-derived macros to stats.tex.

    These capture proportions, training-set sizes, and naive baseline scores
    that would otherwise be hard-coded in the paper prose.
    """
    if not stats:
        print("[WARN] No dataset stats available for additional macros")
        return

    n_total = stats.get("nTotal", 296)
    n_human = stats.get("nHuman", 71)
    n_mouse = stats.get("nMouse", 225)
    n_alpha = stats.get("nAlpha", 141)
    n_beta = stats.get("nBeta", 53)
    n_gamma = stats.get("nGamma", 102)
    n_human_lof = stats.get("nHumanLoF", 15)
    n_human_nne = stats.get("nHumanNnE", 26)
    n_human_gof = stats.get("nHumanGoF", 30)

    def _pct(num: int, den: int) -> float:
        return (num / den * 100) if den > 0 else 0.0

    # Training sizes: 4/5 of the human variants are used for training in each
    # outer fold (5-fold CV); the mixed set adds all mouse variants.
    n_human_train_fold = (4 * n_human) // 5
    n_mixed_total = n_human_train_fold + n_mouse
    # Human test-fold size range across the 5 outer folds.
    n_human_test_min = n_human // 5
    n_human_test_max = -(-n_human // 5)  # ceiling division

    lines = [
        "",
        "% Additional dataset-derived macros — auto-generated by generate_v3_stats_tables.py",
        f"\\newcommand{{\\pctAlpha}}{{{_pct(n_alpha, n_total):.1f}}}",
        f"\\newcommand{{\\pctBeta}}{{{_pct(n_beta, n_total):.1f}}}",
        f"\\newcommand{{\\pctGamma}}{{{_pct(n_gamma, n_total):.1f}}}",
        f"\\newcommand{{\\pctHuman}}{{{_pct(n_human, n_total):.1f}}}",
        f"\\newcommand{{\\pctMouse}}{{{_pct(n_mouse, n_total):.1f}}}",
        "",
        f"\\newcommand{{\\nHumanTrainFold}}{{{n_human_train_fold}}}",
        f"\\newcommand{{\\nMixedTotal}}{{{n_mixed_total}}}",
        f"\\newcommand{{\\nHumanTestFold}}{{{n_human_test_min}--{n_human_test_max}}}",
        "",
        f"\\newcommand{{\\pctHumanLoF}}{{{_pct(n_human_lof, n_human):.2f}}}",
        f"\\newcommand{{\\pctHumanNnE}}{{{_pct(n_human_nne, n_human):.2f}}}",
        f"\\newcommand{{\\pctHumanGoF}}{{{_pct(n_human_gof, n_human):.2f}}}",
        "",
        "% Naive baseline macro F1 scores (uniform random / majority class)",
        "\\newcommand{\\baselineRandom}{0.330}",
        "\\newcommand{\\baselineMajority}{0.197}",
        "",
        "% Assay and clinical annotation counts",
        f"\\newcommand{{\\pctNaSelf}}{{{_pct(stats.get('nNaSelf', 185), n_total):.1f}}}",
        f"\\newcommand{{\\pctElectrophys}}{{{_pct(stats.get('nElectrophys', 167), n_total):.1f}}}",
        f"\\newcommand{{\\nClinical}}{{{stats.get('nClinical', 49)}}}",
        f"\\newcommand{{\\nLiddle}}{{{stats.get('nLiddle', 13)}}}",
        f"\\newcommand{{\\nCF}}{{{stats.get('nCF', 10)}}}",
        f"\\newcommand{{\\nHypertension}}{{{stats.get('nHypertension', 7)}}}",
        f"\\newcommand{{\\nPHA}}{{{stats.get('nPHA', 4)}}}",
        "",
        "% Experimental design constants",
        "\\newcommand{\\nSeeds}{50}",
        "\\newcommand{\\nFolds}{5}",
        "\\newcommand{\\nRuns}{250}",
        f"\\newcommand{{\\nModels}}{{{len(MODELS_ORDERED)}}}",
        "\\newcommand{\\nWilcoxonPairs}{10}",
        "",
        "% Structure resolutions",
        "\\newcommand{\\resSixBQN}{3.90~\\AA{}}",
        "\\newcommand{\\resSixWTH}{3.06~\\AA{}}",
        "",
    ]

    with open(output_path / "stats.tex", "a") as f:
        f.write("\n".join(lines))
    print(f"  Appended additional dataset macros to {output_path / 'stats.tex'}")


def generate_class_distribution_table(output_path: Path, dataset_path: Path = DEFAULT_DATASET_PATH):
    """Generate class_distribution.tex — class counts and percentages for the
    human-only, mouse-only, and mixed training sets.

    Values are computed from the dataset stats returned by load_dataset_stats()
    rather than hard-coded. Mouse-only counts are derived by subtracting the
    human-only per-class counts from the overall (mixed) per-class counts.
    """
    stats = load_dataset_stats(dataset_path)
    if not stats:
        print("[WARN] No dataset stats available, using defaults")
        stats = {
            "nTotal": 296, "nHuman": 71, "nMouse": 225,
            "nGoF": 113, "nLoF": 45, "nNnE": 138,
            "nHumanGoF": 30, "nHumanLoF": 15, "nHumanNnE": 26,
        }

    n_human = stats.get("nHuman", 71)
    n_mouse = stats.get("nMouse", 225)
    n_total = stats.get("nTotal", 296)

    n_human_lof = stats.get("nHumanLoF", 15)
    n_human_nne = stats.get("nHumanNnE", 26)
    n_human_gof = stats.get("nHumanGoF", 30)

    n_lof = stats.get("nLoF", 45)
    n_nne = stats.get("nNnE", 138)
    n_gof = stats.get("nGoF", 113)

    # Mouse-only counts = overall (mixed) minus human-only.
    n_mouse_lof = n_lof - n_human_lof
    n_mouse_nne = n_nne - n_human_nne
    n_mouse_gof = n_gof - n_human_gof

    def _pct(count: int, total: int) -> float:
        return (count / total * 100) if total > 0 else 0.0

    # (label, human count, mouse count, mixed count)
    rows = [
        ("LoF", n_human_lof, n_mouse_lof, n_lof),
        ("NnE", n_human_nne, n_mouse_nne, n_nne),
        ("GoF", n_human_gof, n_mouse_gof, n_gof),
    ]

    lines = [
        "% Auto-generated by scripts/paper/generate_v3_stats_tables.py",
        "% Do not edit manually — re-run the script instead.",
        "\\begin{table}[htb]",
        "  \\centering",
        "  \\small",
        "  \\caption{Class distribution (count and percentage) of the curated dataset used in all experiments, for the human-only, mouse-only, and mixed (human + mouse) training sets. Classes: LoF = loss-of-function, NnE = no-net-effect, GoF = gain-of-function. Percentages are relative to the total within each set.}",
        "  \\label{tab:class_distribution}",
        "  \\begin{tabular}{lrrrrrr}",
        "    \\toprule",
        "    & \\multicolumn{2}{c}{Human-only} & \\multicolumn{2}{c}{Mouse-only} & \\multicolumn{2}{c}{Mixed} \\\\",
        "    \\cmidrule(lr){2-3} \\cmidrule(lr){4-5} \\cmidrule(lr){6-7}",
        "    Class & $n$ & \\% & $n$ & \\% & $n$ & \\% \\\\",
        "    \\midrule",
    ]

    for label, h_count, m_count, x_count in rows:
        lines.append(
            f"    {label} & {h_count} & {_pct(h_count, n_human):.2f}"
            f" & {m_count} & {_pct(m_count, n_mouse):.2f}"
            f" & {x_count} & {_pct(x_count, n_total):.2f} \\\\"
        )

    lines.extend([
        "    \\midrule",
        f"    Total & {n_human} & {_pct(n_human, n_human):.2f}"
        f" & {n_mouse} & {_pct(n_mouse, n_mouse):.2f}"
        f" & {n_total} & {_pct(n_total, n_total):.2f} \\\\",
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ])

    with open(output_path / "class_distribution.tex", "w") as f:
        f.write("\n".join(lines))
    print(f"  Wrote {output_path / 'class_distribution.tex'}")


def compute_deltas(grouped: pd.DataFrame) -> pd.DataFrame:
    """Compute Δ = mixed - human_only per model×encoding."""
    records = []
    for (model, enc), grp in grouped.groupby(["model", "encoding"]):
        human_val = grp[grp["condition"] == "human_only"]["mean"].values
        mixed_val = grp[grp["condition"] == "mixed"]["mean"].values
        if len(human_val) > 0 and len(mixed_val) > 0:
            records.append({
                "model": model,
                "encoding": enc,
                "delta": mixed_val[0] - human_val[0],
            })
    return pd.DataFrame(records)


def compute_per_model_per_class_deltas(df: pd.DataFrame) -> dict:
    """Compute specific per-model, per-encoding, per-class deltas.

    Each delta is ``mixed - human_only`` for the named model/encoding/class,
    averaged over seeds and folds. Also returns the two-sided Wilcoxon
    signed-rank p-value for the SVM-RBF + Features LoF delta (paired per
    seed/fold), which the abstract quotes alongside the effect size.

    Returns a dict keyed by macro name.
    """
    grouped = df.groupby(["model", "encoding", "condition"])[
        ["macro_f1", "f1_lof", "f1_nne", "f1_gof"]
    ].mean().reset_index()

    def _mean(model: str, enc: str, cond: str, col: str) -> float:
        m = (grouped["model"] == model) & (grouped["encoding"] == enc) & (grouped["condition"] == cond)
        v = grouped.loc[m, col].values
        return float(v[0]) if len(v) else 0.0

    def _delta(model: str, enc: str, col: str) -> float:
        return _mean(model, enc, "mixed", col) - _mean(model, enc, "human_only", col)

    # Wilcoxon p-value for the SVM-RBF + Features LoF delta.
    p_svm_lof = 1.0
    sub = df[(df["model"] == "svm_rbf") & (df["encoding"] == "combined")]
    h = sub[sub["condition"] == "human_only"]["f1_lof"].values
    x = sub[sub["condition"] == "mixed"]["f1_lof"].values
    n = min(len(h), len(x))
    if n > 0:
        try:
            _, p_svm_lof = wilcoxon(x[:n] - h[:n], alternative="two-sided")
        except ValueError:
            p_svm_lof = 1.0

    return {
        "svmRbfFeaturesLoFDelta": _delta("svm_rbf", "combined", "f1_lof"),
        "svmRbfFeaturesLoFP": float(p_svm_lof),
        "mlpOnehotNnEDelta": _delta("mlp", "onehot", "f1_nne"),
        "lrOnehotGoFDelta": _delta("logistic_regression", "onehot", "f1_gof"),
        "xgbNoPhyschemLoFDelta": _delta("xgboost", "combined_no_physchem", "f1_lof"),
    }


# ─── Top Results Table ───────────────────────────────────────────────────────


def generate_top_results_table(df: pd.DataFrame, output_path: Path):
    """Generate top_results.tex — top 5 model-encoding combos by mixed F1,
    with dagger marker on the best human-only model and mean/median rows."""
    grouped = df.groupby(["model", "encoding", "condition"])["macro_f1"].mean().reset_index()

    # Top 5 by mixed F1
    mixed = grouped[grouped["condition"] == "mixed"].copy()
    top5 = mixed.nlargest(5, "macro_f1")

    # Best human-only model
    human = grouped[grouped["condition"] == "human_only"].copy()
    best_human = human.loc[human["macro_f1"].idxmax()]

    # Mean across all 40 model-encoding combos for each condition
    mean_human = grouped[grouped["condition"] == "human_only"]["macro_f1"].mean()
    mean_mouse = grouped[grouped["condition"] == "mouse_only"]["macro_f1"].mean()
    mean_mixed = grouped[grouped["condition"] == "mixed"]["macro_f1"].mean()

    # Helper to get F1 for a specific model/encoding/condition
    def get_f1(model, enc, cond):
        mask = (grouped["model"] == model) & (grouped["encoding"] == enc) & (grouped["condition"] == cond)
        vals = grouped.loc[mask, "macro_f1"].values
        return vals[0] if len(vals) > 0 else 0.0

    best_human_model_short = MODEL_NAMES_SHORT.get(best_human["model"], best_human["model"])
    best_human_enc_name = ENCODING_NAMES.get(best_human["encoding"], best_human["encoding"])
    lines = [
        "\\begin{table*}[htb]",
        "\\centering",
        "\\caption{\\aha{Top five model--encoding combinations by macro \\fone{}",
        "  for mixed training, plus the best human-only model",
        f"  (\\textbf{{\\bestHumanModel+\\bestHumanEncoding}}).",
        "  Evaluated on human test folds.",
        "  $\\Delta = \\text{mixed} - \\text{human-only}$.",
        "  Baselines: random = 0.33, majority = 0.197.",
        "  The \\emph{Mean} row averages across all 50 model--encoding",
        "  configurations.",
        "  $\\dagger$ marks the best human-only model.}}",
        "\\label{tab:top_results}",
        "\\sisetup{round-mode=places, round-precision=3}",
        "\\begin{tabular}{llSSS[round-precision=3]S}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Encoding} &",
        "  {\\textbf{Human-only}} & {\\textbf{Mouse-only}} &",
        "  {\\textbf{Mixed}} & {$\\boldsymbol{\\Delta}$} \\\\",
        "\\midrule",
    ]

    # ── Compute Δ column sorted (largest Δ) ─────────────────────────────
    delta_records = []
    for (model, enc), grp in grouped.groupby(["model", "encoding"]):
        human_val = grp[grp["condition"] == "human_only"]["macro_f1"].values
        mixed_val = grp[grp["condition"] == "mixed"]["macro_f1"].values
        if len(human_val) > 0 and len(mixed_val) > 0:
            delta_records.append({
                "model": model, "encoding": enc,
                "delta": mixed_val[0] - human_val[0],
                "human": human_val[0], "mixed": mixed_val[0],
                "mouse": get_f1(model, enc, "mouse_only"),
            })

    delta_sorted = sorted(delta_records, key=lambda x: x["delta"], reverse=True)[:3]

    # ── Column maxima across the displayed rows (top 5 + largest-Δ rows) ─
    top5_human = [get_f1(r["model"], r["encoding"], "human_only") for _, r in top5.iterrows()]
    top5_mouse = [get_f1(r["model"], r["encoding"], "mouse_only") for _, r in top5.iterrows()]
    top5_delta = [
        r["macro_f1"] - get_f1(r["model"], r["encoding"], "human_only")
        for _, r in top5.iterrows()
    ]
    max_human = max(top5_human + [rec["human"] for rec in delta_sorted])
    max_mouse = max(top5_mouse + [rec["mouse"] for rec in delta_sorted])
    max_mixed = max(
        [r["macro_f1"] for _, r in top5.iterrows()] + [rec["mixed"] for rec in delta_sorted]
    )
    max_delta = max(top5_delta + [rec["delta"] for rec in delta_sorted])

    def _fmt_bold(val: float, maxval: float, text: str) -> str:
        """Wrap text in \\textbf{} if val equals the column maximum."""
        return f"\\textbf{{{text}}}" if abs(val - maxval) < 1e-9 else text

    # ── Top 5 by mixed F1, with dagger on best human-only model ────────
    for _, row in top5.iterrows():
        model_short = MODEL_NAMES_SHORT.get(row["model"], row["model"])
        enc_name = ENCODING_NAMES.get(row["encoding"], row["encoding"])
        f_human = get_f1(row["model"], row["encoding"], "human_only")
        f_mouse = get_f1(row["model"], row["encoding"], "mouse_only")
        f_mixed = row["macro_f1"]
        delta = f_mixed - f_human
        delta_str = f"+{delta:.3f}" if delta >= 0 else f"{delta:.3f}"
        # Add dagger if this row is the best human-only model
        dagger = ""
        if row["model"] == best_human["model"] and row["encoding"] == best_human["encoding"]:
            dagger = r" $\;^\dagger$"
        f_human_s = _fmt_bold(f_human, max_human, f"{f_human:.3f}")
        f_mouse_s = _fmt_bold(f_mouse, max_mouse, f"{f_mouse:.3f}")
        f_mixed_s = _fmt_bold(f_mixed, max_mixed, f"{f_mixed:.3f}")
        delta_s = _fmt_bold(delta, max_delta, delta_str)
        lines.append(
            f"    {model_short:<14s} & {enc_name:<14s} & {f_human_s} & {f_mouse_s}"
            f" & {f_mixed_s} & {delta_s}{dagger} \\\\"
        )

    lines.append("    \\midrule")
    lines.append("    \\multicolumn{6}{l}{\\emph{Largest $\\Delta$ (mixed vs.\\ human-only):}} \\\\")
    for rec in delta_sorted:
        model_short = MODEL_NAMES_SHORT.get(rec["model"], rec["model"])
        enc_name = ENCODING_NAMES.get(rec["encoding"], rec["encoding"])
        mouse_val = rec["mouse"]
        delta_str = f"+{rec['delta']:.3f}" if rec["delta"] >= 0 else f"{rec['delta']:.3f}"
        rec_human_s = _fmt_bold(rec["human"], max_human, f"{rec['human']:.3f}")
        rec_mouse_s = _fmt_bold(mouse_val, max_mouse, f"{mouse_val:.3f}")
        rec_mixed_s = _fmt_bold(rec["mixed"], max_mixed, f"{rec['mixed']:.3f}")
        rec_delta_s = _fmt_bold(rec["delta"], max_delta, delta_str)
        lines.append(
            f"    {model_short:<14s} & {enc_name:<14s} & {rec_human_s} & {rec_mouse_s}"
            f" & {rec_mixed_s} & {rec_delta_s} \\\\"
        )

    # ── Mean row across all 40 configurations ──────────────────────────
    delta_mean = mean_mixed - mean_human
    delta_mean_str = f"+{delta_mean:.3f}" if delta_mean >= 0 else f"{delta_mean:.3f}"
    lines.append("    \\midrule")
    lines.append(
        f"    \\textbf{{Mean}} & \\textbf{{(all 50)}}"
        f" & {mean_human:.3f} & {mean_mouse:.3f}"
        f" & {mean_mixed:.3f} & {delta_mean_str} \\\\"
    )

    # ── Median row across all 40 configurations ────────────────────────
    median_human = grouped[grouped["condition"] == "human_only"]["macro_f1"].median()
    median_mouse = grouped[grouped["condition"] == "mouse_only"]["macro_f1"].median()
    median_mixed = grouped[grouped["condition"] == "mixed"]["macro_f1"].median()
    delta_median = median_mixed - median_human
    delta_median_str = f"+{delta_median:.3f}" if delta_median >= 0 else f"{delta_median:.3f}"
    lines.append(
        f"    \\textbf{{Median}} & \\textbf{{(all 50)}}"
        f" & {median_human:.3f} & {median_mouse:.3f}"
        f" & {median_mixed:.3f} & {delta_median_str} \\\\"
    )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])

    with open(output_path / "top_results.tex", "w") as f:
        f.write("\n".join(lines))
    print(f"  Wrote {output_path / 'top_results.tex'}")


# ─── Full Results Table ──────────────────────────────────────────────────────


def generate_full_results_table(df: pd.DataFrame, output_path: Path):
    """Generate full_results.tex — all 40 model-encoding combinations."""
    grouped = df.groupby(["model", "encoding", "condition"])["macro_f1"].agg(["mean", "std"]).reset_index()

    lines = [
        "\\begin{longtable}{llSSS}",
        "\\caption{\\aha{Complete macro \\fone{} scores for all 40 model--encoding combinations across three training conditions.}}",
        "\\label{tab:full_results}\\\\",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Encoding} &",
        "{\\textbf{Human-only}} & {\\textbf{Mouse-only}} & {\\textbf{Mixed}} \\\\",
        "\\midrule",
        "\\endfirsthead",
        "\\caption[]{\\aha{(continued)}}\\\\", "\\toprule",
        "\\textbf{Model} & \\textbf{Encoding} &",
        "{\\textbf{Human-only}} & {\\textbf{Mouse-only}} & {\\textbf{Mixed}} \\\\",
        "\\midrule",
        "\\endhead",
        "\\midrule \\multicolumn{5}{r}{(continued on next page)} \\\\ \\endfoot",
        "\\bottomrule \\endlastfoot",
    ]

    for model in MODELS_ORDERED:
        for enc in ENCODINGS:
            model_short = MODEL_NAMES_SHORT.get(model, model)
            enc_name = ENCODING_NAMES.get(enc, enc)
            row_data = {}
            for _, r in grouped.iterrows():
                if r["model"] == model and r["encoding"] == enc:
                    row_data[r["condition"]] = f"{r['mean']:.3f} $\\pm$ {r['std']:.3f}"
            lines.append(
                f"    {model_short:<14s} & {enc_name:<14s} & "
                f"{row_data.get('human_only', '---')} & {row_data.get('mouse_only', '---')} & "
                f"{row_data.get('mixed', '---')} \\\\"
            )

    lines.extend(["\\end{longtable}", ""])

    with open(output_path / "full_results.tex", "w") as f:
        f.write("\n".join(lines))
    print(f"  Wrote {output_path / 'full_results.tex'}")


# ─── Wilcoxon Table ──────────────────────────────────────────────────────────


def compute_wilcoxon(df: pd.DataFrame) -> list:
    """
    Compute Wilcoxon signed-rank test per model×encoding.

    For each (model, encoding), pairs the 50 human_only and mixed macro_f1 values
    and computes the test statistic.

    Returns list of dicts with: model, encoding, delta_mean, p_value.
    """
    records = []
    for (model, enc), grp in df.groupby(["model", "encoding"]):
        human_vals = grp[grp["condition"] == "human_only"]["macro_f1"].values
        mixed_vals = grp[grp["condition"] == "mixed"]["macro_f1"].values
        if len(human_vals) == 0 or len(mixed_vals) == 0:
            continue
        # Ensure equal length (should be 50 each)
        n = min(len(human_vals), len(mixed_vals))
        human_vals = human_vals[:n]
        mixed_vals = mixed_vals[:n]
        delta = mixed_vals - human_vals
        delta_mean = delta.mean()

        # Wilcoxon signed-rank test
        try:
            stat, p = wilcoxon(delta, alternative="two-sided")
        except ValueError:
            # All differences are zero
            stat, p = 0.0, 1.0

        records.append({
            "model": model,
            "encoding": enc,
            "delta_mean": delta_mean,
            "p_value": p,
        })
    return records


def generate_wilcoxon_table(records: list, output_path: Path):
    """Generate wilcoxon.tex."""
    # Build lookup: model -> encoding -> {delta, p}
    lookup = {}
    for rec in records:
        lookup.setdefault(rec["model"], {})[rec["encoding"]] = rec

    lines = [
        "\\begin{table*}[htb]",
        "  \\centering",
        "  \\small",
        "  \\caption{\\aha{Mixed vs.\\ human-only training: mean change in macro \\fone{}"
        " ($\\Delta \\bar{F}_1$) and two-sided Wilcoxon signed-rank $p$-value"
        " for each model--encoding combination ($n=10$ seed-averaged pairs per condition; $\\alpha=0.05$)."
        " Significant improvements ($p<0.05$, $\\Delta \\bar{F}_1>0$) are shown in bold;"
        " significant degradations are italicised.}}",
        "  \\label{tab:wilcoxon}",
        "  \\resizebox{\\textwidth}{!}{%",
        "  \\begin{tabular}{lrrrrrrrrrr}",
        "    \\toprule",
        "    & \\multicolumn{2}{c}{Ordinal} & \\multicolumn{2}{c}{One-hot}"
        " & \\multicolumn{2}{c}{Full-seq} & \\multicolumn{2}{c}{Features}"
        " & \\multicolumn{2}{c}{No-Physchem} \\\\",
        "    \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}"
        "\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}",
        "    Model & $\\Delta\\bar{F}_1$ & $p$ & $\\Delta\\bar{F}_1$ & $p$"
        " & $\\Delta\\bar{F}_1$ & $p$ & $\\Delta\\bar{F}_1$ & $p$"
        " & $\\Delta\\bar{F}_1$ & $p$ \\\\",
        "    \\midrule",
    ]

    n_sig_improve = 0
    n_sig_degrade = 0
    best_sig_delta = 0
    best_sig_model = ""
    best_sig_enc = ""
    best_sig_p = 1.0

    for model in MODELS_ORDERED:
        model_short = MODEL_NAMES_SHORT.get(model, model)
        if model not in lookup:
            continue
        cells = [f"    {model_short}"]
        for enc in ENCODINGS:
            if enc in lookup[model]:
                rec = lookup[model][enc]
                delta = rec["delta_mean"]
                p = rec["p_value"]
                delta_str = f"{delta:+.3f}"
                p_str = f"{p:.3f}"

                is_sig = p < 0.05
                is_improve = delta > 0
                is_degrade = delta < 0

                if is_sig and is_improve:
                    delta_str = f"\\textbf{{{delta_str}}}"
                    p_str = f"\\textbf{{{p_str}}}"
                    n_sig_improve += 1
                    if abs(delta) > abs(best_sig_delta):
                        best_sig_delta = delta
                        best_sig_model = model_short
                        best_sig_enc = ENCODING_NAMES.get(enc, enc)
                        best_sig_p = p
                elif is_sig and is_degrade:
                    delta_str = f"\\textit{{{delta_str}}}"
                    p_str = f"\\textit{{{p_str}}}"
                    n_sig_degrade += 1
                elif is_sig:
                    # Rare case of exactly zero delta but significant? Just bold p
                    p_str = f"\\textbf{{{p_str}}}"

                cells.append(f" & {delta_str} & {p_str}")
            else:
                cells.append(" & --- & ---")
        cells.append(" \\\\")
        lines.append("".join(cells))

    lines.extend([
        "    \\bottomrule",
        "  \\end{tabular}%",
        "  }",
        "\\end{table*}",
        "",
    ])

    with open(output_path / "wilcoxon.tex", "w") as f:
        f.write("\n".join(lines))
    print(f"  Wrote {output_path / 'wilcoxon.tex'}")

    # Return summary stats for stats.tex
    return {
        "n_sig_improve": n_sig_improve,
        "n_sig_degrade": n_sig_degrade,
        "best_sig_delta": best_sig_delta,
        "best_sig_model": best_sig_model,
        "best_sig_enc": best_sig_enc,
        "best_sig_p": best_sig_p,
    }


def append_wilcoxon_macros(wilcoxon_stats: dict, output_path: Path):
    """Append Wilcoxon summary macros to stats.tex."""
    lines = [
        "",
        "% Wilcoxon test summary",
        f"\\newcommand{{\\nSigImprove}}{{{wilcoxon_stats['n_sig_improve']}}}",
        f"\\newcommand{{\\nSigDegrade}}{{{wilcoxon_stats['n_sig_degrade']}}}",
        f"\\newcommand{{\\nWilcoxonTotal}}{{{wilcoxon_stats['n_sig_improve'] + wilcoxon_stats['n_sig_degrade']}}}",
        f"\\newcommand{{\\bestSigP}}{{{wilcoxon_stats['best_sig_p']:.3f}}}",
        f"\\newcommand{{\\bestSigDelta}}{{{wilcoxon_stats['best_sig_delta']:.3f}}}",
        f"\\newcommand{{\\bestSigModel}}{{{wilcoxon_stats['best_sig_model']}}}",
        f"\\newcommand{{\\bestSigEncoding}}{{{wilcoxon_stats['best_sig_enc']}}}",
        "",
    ]

    with open(output_path / "stats.tex", "a") as f:
        f.write("\n".join(lines))
    print(f"  Appended Wilcoxon macros to {output_path / 'stats.tex'}")


# ─── Per-Class F1 Table ─────────────────────────────────────────────────────


def generate_perclass_table(df: pd.DataFrame, records: list, output_path: Path):
    """
    Generate perclass_f1.tex.

    Shows per-class F1 for the best model per encoding×condition.
    For mixed-condition rows, Δ values (mixed − human-only) are shown
    in parentheses next to each F1 score, with the best overall
    improvement marked in \\textbf{}.
    """
    grouped = df.groupby(["model", "encoding", "condition"])[
        ["macro_f1", "f1_lof", "f1_nne", "f1_gof"]
    ].mean().reset_index()

    # Build lookup: (model, encoding) → human-only dict of all 4 F1 metrics
    human_only = grouped[grouped["condition"] == "human_only"]
    hu_lookup = {}
    for _, row in human_only.iterrows():
        hu_lookup[(row["model"], row["encoding"])] = {
            "macro_f1": row["macro_f1"],
            "f1_lof": row["f1_lof"],
            "f1_nne": row["f1_nne"],
            "f1_gof": row["f1_gof"],
        }

    # First pass: find the best Δ (macro_f1) across all mixed rows
    best_delta = -1.0  # deltas are in [-1, 1]
    best_delta_lof = -1.0
    best_delta_nne = -1.0
    best_delta_gof = -1.0
    best_model_name = ""
    best_enc_name = ""
    for enc in ENCODINGS:
        enc_group = grouped[grouped["encoding"] == enc]
        for _, row in enc_group[enc_group["condition"] == "mixed"].iterrows():
            hu_key = (row["model"], row["encoding"])
            hu_f1 = hu_lookup.get(hu_key)
            if hu_f1 is not None:
                # Macro delta
                delta = row["macro_f1"] - hu_f1["macro_f1"]
                if delta > best_delta:
                    best_delta = delta
                    best_model_name = MODEL_NAMES_SHORT.get(row["model"], row["model"])
                    best_enc_name = ENCODING_NAMES.get(row["encoding"], row["encoding"])
                # Per-class deltas
                d_lof = row["f1_lof"] - hu_f1["f1_lof"]
                d_nne = row["f1_nne"] - hu_f1["f1_nne"]
                d_gof = row["f1_gof"] - hu_f1["f1_gof"]
                if d_lof > best_delta_lof: best_delta_lof = d_lof
                if d_nne > best_delta_nne: best_delta_nne = d_nne
                if d_gof > best_delta_gof: best_delta_gof = d_gof

    # First pass: find best absolute F1 across all rows (for bolding in human/mouse/mixed)
    best_f1_macro = -1.0
    best_f1_lof = -1.0
    best_f1_nne = -1.0
    best_f1_gof = -1.0
    for _, row in grouped.iterrows():
        if row["macro_f1"] > best_f1_macro: best_f1_macro = row["macro_f1"]
        if row["f1_lof"] > best_f1_lof: best_f1_lof = row["f1_lof"]
        if row["f1_nne"] > best_f1_nne: best_f1_nne = row["f1_nne"]
        if row["f1_gof"] > best_f1_gof: best_f1_gof = row["f1_gof"]

    # Build table lines
    lines = [
        "\\begin{table*}[htb]",
        "  \\centering",
        "  \\small",
        "  \\caption{\\aha{Per-class \\fone{} scores for the best model under each encoding"
        " and training condition. Classes: LoF = loss-of-function, NnE = no-net-effect,"
        " GoF = gain-of-function. Macro \\fone{} is the unweighted average of the three"
        " class scores. Random baseline: macro \\fone{} $= 0.33$."
        " The stacked values for mixed training show the F1 score (top) and the"
        " change from human-only to mixed (bottom, mixed $-$ human-only) for the"
        " same model and encoding. Bold values mark the best score in each column.}}",
        "  \\label{tab:perclass_f1}",
        "  \\begin{tabular}{lllrrrr}",
        "    \\toprule",
        "    Encoding & Condition & Model & Macro $F_1$"
        " & $F_1$(LoF) & $F_1$(NnE) & $F_1$(GoF) \\\\",
        "    \\midrule",
    ]

    for enc in ENCODINGS:
        enc_group = grouped[grouped["encoding"] == enc]
        for cond in CONDITIONS:
            cond_group = enc_group[enc_group["condition"] == cond]
            if cond_group.empty:
                continue
            if cond == "mixed":
                # For mixed, pick the model with the largest Δ (improvement over human-only)
                best_delta_enc = -1.0
                best_idx = cond_group.index[0]
                for idx in cond_group.index:
                    row = cond_group.loc[idx]
                    hu_key = (row["model"], row["encoding"])
                    hu_f1 = hu_lookup.get(hu_key)
                    if hu_f1 is not None:
                        d = row["macro_f1"] - hu_f1["macro_f1"]
                        if d > best_delta_enc:
                            best_delta_enc = d
                            best_idx = idx
                best = cond_group.loc[best_idx]
            else:
                best_idx = cond_group["macro_f1"].idxmax()
                best = cond_group.loc[best_idx]
            model_short = MODEL_NAMES_SHORT.get(best["model"], best["model"])
            enc_name = ENCODING_NAMES.get(best["encoding"], best["encoding"])
            cond_name = CONDITION_NAMES.get(best["condition"], best["condition"])

            if cond == "mixed":
                hu_key = (best["model"], best["encoding"])
                hu_f1 = hu_lookup.get(hu_key)
                if hu_f1 is not None:
                    # Compute Δ for all 4 metrics
                    delta_macro = best["macro_f1"] - hu_f1["macro_f1"]
                    delta_lof = best["f1_lof"] - hu_f1["f1_lof"]
                    delta_nne = best["f1_nne"] - hu_f1["f1_nne"]
                    delta_gof = best["f1_gof"] - hu_f1["f1_gof"]

                    # Format each value with Δ on the next line via \shortstack
                    # \shortstack[r] right-aligns the stack; \vspace{0pt} sets the
                    # baseline to the top line so that encoding/condition/model align
                    # with the F1 value, not the middle of the cell.
                    def _bold_if_best(val, best_val):
                        return f"\\textbf{{{val:.3f}}}" if abs(val - best_val) < 1e-6 else f"{val:.3f}"

                    def fmt_f1_with_delta(val, d, metric="macro"):
                        s = f"{d:+.3f}"
                        is_best_delta = False
                        if metric == "macro" and abs(d - best_delta) < 1e-6:
                            is_best_delta = True
                        elif metric == "lof" and abs(d - best_delta_lof) < 1e-6:
                            is_best_delta = True
                        elif metric == "nne" and abs(d - best_delta_nne) < 1e-6:
                            is_best_delta = True
                        elif metric == "gof" and abs(d - best_delta_gof) < 1e-6:
                            is_best_delta = True
                        if is_best_delta:
                            s = f"\\textbf{{{s}}}"
                        # Bold the F1 value if it's the best absolute score
                        best_map = {"macro": best_f1_macro, "lof": best_f1_lof, "nne": best_f1_nne, "gof": best_f1_gof}
                        val_str = _bold_if_best(val, best_map.get(metric, best_f1_macro))
                        return f"\\begin{{array}}[t]{{@{{}}r@{{}}}} {val_str} \\\\ ({s}) \\end{{array}}"

                    macro_str = fmt_f1_with_delta(best["macro_f1"], delta_macro, "macro")
                    lof_str = fmt_f1_with_delta(best["f1_lof"], delta_lof, "lof")
                    nne_str = fmt_f1_with_delta(best["f1_nne"], delta_nne, "nne")
                    gof_str = fmt_f1_with_delta(best["f1_gof"], delta_gof, "gof")
                else:
                    macro_str = f"${best['macro_f1']:.3f}$"
                    lof_str = f"${best['f1_lof']:.3f}$"
                    nne_str = f"${best['f1_nne']:.3f}$"
                    gof_str = f"${best['f1_gof']:.3f}$"
            else:
                # Human-only and mouse-only: plain F1 values, no Δ
                def _fmt_f1(val, best_val):
                    return f"$\\textbf{{{val:.3f}}}$" if abs(val - best_val) < 1e-6 else f"${val:.3f}$"
                macro_str = _fmt_f1(best["macro_f1"], best_f1_macro)
                lof_str = _fmt_f1(best["f1_lof"], best_f1_lof)
                nne_str = _fmt_f1(best["f1_nne"], best_f1_nne)
                gof_str = _fmt_f1(best["f1_gof"], best_f1_gof)

            lines.append(
                f"    {enc_name:<12s} & {cond_name:<12s} & {model_short:<12s}"
                f" & {macro_str} & {lof_str} & {nne_str} & {gof_str} \\\\"
            )
        lines.append("    \\midrule")

    # (Best Δ per class is now in a separate table: best_delta.tex)
    lines.extend([
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table*}",
        "",
    ])

    # Log best improvement info
    print(f"  Best Δ improvement: {best_model_name} / {best_enc_name} (Δ = {best_delta:+.3f})")

    with open(output_path / "perclass_f1.tex", "w") as f:
        f.write("\n".join(lines))
    print(f"  Wrote {output_path / 'perclass_f1.tex'}")


# ─── Best Δ Per Class Table ─────────────────────────────────────────────────


def generate_best_delta_table(df: pd.DataFrame, output_path: Path):
    """
    Generate best_delta.tex — separate table showing the model+encoding
    that achieves the largest Δ (mixed − human-only) for each class metric.

    Rows: Macro F1, F1(LoF), F1(NnE), F1(GoF)
    Columns: Class, Model, Encoding, F1, Δ
    """
    grouped = df.groupby(["model", "encoding", "condition"])[
        ["macro_f1", "f1_lof", "f1_nne", "f1_gof"]
    ].mean().reset_index()

    # Build human-only lookup
    human_only = grouped[grouped["condition"] == "human_only"]
    hu_lookup = {}
    for _, row in human_only.iterrows():
        hu_lookup[(row["model"], row["encoding"])] = {
            "macro_f1": row["macro_f1"],
            "f1_lof": row["f1_lof"],
            "f1_nne": row["f1_nne"],
            "f1_gof": row["f1_gof"],
        }

    # Find best Δ per class across all mixed rows
    metrics = [
        ("macro", "Macro $F_1$"),
        ("lof", "$F_1$(LoF)"),
        ("nne", "$F_1$(NnE)"),
        ("gof", "$F_1$(GoF)"),
    ]
    best_rows = []  # list of (class_label, model_short, enc_name, f1, delta)
    delta_macros = {}  # metric suffix -> best record, returned for stats.tex
    suffix_map = {"lof": "LoF", "nne": "NnE", "gof": "GoF"}
    for metric_key, class_label in metrics:
        best_delta = -1.0
        best_rec = None
        for enc in ENCODINGS:
            enc_group = grouped[grouped["encoding"] == enc]
            for _, row in enc_group[enc_group["condition"] == "mixed"].iterrows():
                hu_key = (row["model"], row["encoding"])
                hu_f1 = hu_lookup.get(hu_key)
                if hu_f1 is not None:
                    f1_col = "macro_f1" if metric_key == "macro" else f"f1_{metric_key}"
                    d = row[f1_col] - hu_f1[f1_col]
                    if d > best_delta:
                        best_delta = d
                        best_rec = {
                            "model": MODEL_NAMES_SHORT.get(row["model"], row["model"]),
                            "enc": ENCODING_NAMES.get(row["encoding"], row["encoding"]),
                            "f1": row[f1_col],
                            "from": hu_f1[f1_col],
                            "delta": d,
                        }
        if best_rec is not None:
            best_rows.append((class_label, best_rec))
            suffix = suffix_map.get(metric_key)
            if suffix:
                delta_macros[f"bestDelta{suffix}"] = best_rec["delta"]
                delta_macros[f"bestDelta{suffix}Model"] = best_rec["model"]
                delta_macros[f"bestDelta{suffix}Enc"] = best_rec["enc"]
                delta_macros[f"bestDelta{suffix}From"] = best_rec["from"]
                delta_macros[f"bestDelta{suffix}To"] = best_rec["f1"]

    lines = [
        "\\begin{table*}[htb]",
        "  \\centering",
        "  \\small",
        "  \\caption{\\aha{Best per-class improvement when adding mouse training data."
        " For each class metric, the table shows the model--encoding combination"
        " with the largest $\\Delta$ (mixed $-$ human-only)."
        " Classes: LoF = loss-of-function, NnE = no-net-effect,"
        " GoF = gain-of-function.}}",
        "  \\label{tab:best_delta}",
        "  \\begin{tabular}{lllrr}",
        "    \\toprule",
        "    Class & Model & Encoding & $F_1$ & $\\Delta$ \\\\",
        "    \\midrule",
    ]

    for class_label, rec in best_rows:
        lines.append(
            f"    {class_label:<16s} & {rec['model']:<12s} & {rec['enc']:<12s}"
            f" & {rec['f1']:.3f} & {rec['delta']:+.3f} \\\\"
        )

    lines.extend([
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table*}",
        "",
    ])

    with open(output_path / "best_delta.tex", "w") as f:
        f.write("\n".join(lines))
    print(f"  Wrote {output_path / 'best_delta.tex'}")
    return delta_macros


def append_best_delta_macros(macros: dict, output_path: Path):
    """Append best per-class delta macros to stats.tex.

    For each class (LoF, NnE, GoF) writes the largest mixed-vs-human-only delta
    together with the model/encoding that achieves it and the underlying
    human-only ("From") and mixed ("To") F1 scores.
    """
    if not macros:
        print("[WARN] No best-delta macros computed")
        return

    lines = ["", "% Best per-class deltas (mixed - human-only)"]
    for suffix in ["LoF", "NnE", "GoF"]:
        delta = macros.get(f"bestDelta{suffix}")
        if delta is None:
            continue
        sign = "+" if delta >= 0 else ""
        lines.append(f"\\newcommand{{\\bestDelta{suffix}}}{{{sign}{delta:.3f}}}")
        lines.append(f"\\newcommand{{\\bestDelta{suffix}Model}}{{{macros.get(f'bestDelta{suffix}Model', '')}}}")
        lines.append(f"\\newcommand{{\\bestDelta{suffix}Enc}}{{{macros.get(f'bestDelta{suffix}Enc', '')}}}")
        frm = macros.get(f"bestDelta{suffix}From")
        to = macros.get(f"bestDelta{suffix}To")
        if frm is not None:
            lines.append(f"\\newcommand{{\\bestDelta{suffix}From}}{{{frm:.3f}}}")
        if to is not None:
            lines.append(f"\\newcommand{{\\bestDelta{suffix}To}}{{{to:.3f}}}")
    lines.append("")

    with open(output_path / "stats.tex", "a") as f:
        f.write("\n".join(lines))
    print(f"  Appended best-delta macros to {output_path / 'stats.tex'}")


# ─── Ablation Table ──────────────────────────────────────────────────────────


def generate_ablation_table(df: pd.DataFrame, output_path: Path):
    """
    Generate ablation.tex with leave-one-group-out feature ablation results.

    v3 ablation stores feature group in 'condition' column.
    No separate training condition dimension (single result set).

    Shows macro F1 for full feature set and Δ% when removing each group.
    """
    # v3 ablation: 'feature_group' column = the feature group name (full, drop_*, only_*)
    # no separate training condition column
    grouped = df.groupby(["model", "feature_group"])["macro_f1"].mean().reset_index()

    lines = [
        "\\begin{table*}[htb]",
        "  \\centering",
        "  \\small",
        "  \\caption{\\aha{Leave-one-group-out feature ablation for the feature",
        "    encoding. Values are macro \\fone{}; $\\Delta$\\% is the relative",
        "    change when each of the three feature groups (physicochemical, structural,",
        "    sequential/evolutionary) is removed. Results are averaged across all three",
        "    training conditions (human-only, mouse-only, mixed).}}",
        "  \\label{tab:ablation}",
        "  \\sisetup{round-mode=places, round-precision=3}",
        ("  \\begin{tabular}{l S[table-format=1.3] S[table-format=1.3]"
         " S[table-format=+2.1] S[table-format=1.3] S[table-format=+2.1]"
         " S[table-format=1.3] S[table-format=+2.1]}"),
        "    \\toprule",
        ("    & {Full} & {$-$Physchem} & {$\\Delta$\\%}"
         " & {$-$Struct} & {$\\Delta$\\%}"
         " & {$-$Seq} & {$\\Delta$\\%} \\\\"),
        "    \\midrule",
    ]

    feature_groups = ["full", "drop_physicochemical", "drop_structural", "drop_sequential_evolutionary"]

    # Build lookup: model -> {fg: macro_f1}
    full_vals = {}
    drop_vals = {}
    for _, row in grouped.iterrows():
        if row["feature_group"] == "full":
            full_vals[row["model"]] = row["macro_f1"]
        elif row["feature_group"] in feature_groups[1:]:
            drop_vals.setdefault(row["model"], {})[row["feature_group"]] = row["macro_f1"]

    # Print each model
    sums = {"full": [], "drop_physicochemical": [], "drop_structural": [], "drop_sequential_evolutionary": []}
    for model in MODELS_ORDERED:
        if model not in full_vals:
            continue
        model_short = MODEL_NAMES_SHORT.get(model, model)
        full_f1 = full_vals[model]
        sums["full"].append(full_f1)
        cells = [f"    {model_short:<12s}"]
        cells.append(f" & {full_f1:.3f}")

        for fg in feature_groups[1:]:
            f1 = drop_vals.get(model, {}).get(fg, None)
            if f1 is not None:
                delta_pct = (f1 - full_f1) / full_f1 * 100
                sums[fg].append(f1)
                sign = "+" if delta_pct >= 0 else ""
                cells.append(f" & {f1:.3f} & {sign}{delta_pct:.1f}")
            else:
                cells.append(" & --- & ---")

        cells.append(" \\\\")
        lines.append("".join(cells))

    # Mean row
    lines.append("    \\addlinespace")
    mean_cells = ["    Mean"]
    for fg in ["full"] + feature_groups[1:]:
        vals = sums.get(fg, [])
        if vals:
            mean_val = np.mean(vals)
            if fg == "full":
                mean_cells.append(f" & {mean_val:.3f}")
            else:
                full_mean = np.mean(sums["full"])
                delta_pct = (mean_val - full_mean) / full_mean * 100
                sign = "+" if delta_pct >= 0 else ""
                mean_cells.append(f" & {mean_val:.3f} & {sign}{delta_pct:.1f}")
    mean_cells.append(" \\\\")
    lines.append("".join(mean_cells))
    lines.append("    \\midrule")

    lines.extend([
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table*}",
        "",
    ])

    with open(output_path / "ablation.tex", "w") as f:
        f.write("\n".join(lines))
    print(f"  Wrote {output_path / 'ablation.tex'}")

    # Compute ablation macros for stats.tex (use raw df for per-condition grouping)
    ablation_macros = compute_ablation_macros(df)
    return ablation_macros


def compute_ablation_macros(df: pd.DataFrame) -> dict:
    """Compute ablation summary macros for stats.tex.

    Data includes a 'condition' column (human_only, mouse_only, mixed)
    so macros are computed per condition. The raw df is grouped
    to per-model, per-condition, per-feature-group means first.
    """
    macros = {}

    # Group to per-model, per-condition, per-feature-group means
    grouped = df.groupby(["model", "condition", "feature_group"])["macro_f1"].mean().reset_index()

    COND_SUFFIX_MAP = {
        "human_only": "Human",
        "mouse_only": "Mouse",
        "mixed": "Mixed",
    }

    # Per-condition mean macro F1 for full feature set
    cond_full_means = {}
    for cond in ["human_only", "mouse_only", "mixed"]:
        vals = grouped[(grouped["feature_group"] == "full") & (grouped["condition"] == cond)]["macro_f1"].values
        cond_full_means[cond] = np.mean(vals) if len(vals) > 0 else 0

    for fg, label in [
        ("drop_physicochemical", "Physchem"),
        ("drop_structural", "Struct"),
        ("drop_sequential_evolutionary", "Seq"),
    ]:
        for cond, cond_suffix in COND_SUFFIX_MAP.items():
            full_mean = cond_full_means[cond]
            fg_vals = grouped[(grouped["feature_group"] == fg) & (grouped["condition"] == cond)]["macro_f1"].values
            if len(fg_vals) > 0 and full_mean > 0:
                fg_mean = np.mean(fg_vals)
                delta_pct = (fg_mean - full_mean) / full_mean * 100
                macros[f"abl{label}{cond_suffix}"] = delta_pct

    # Best absolute F1 after removing physicochemical (per-condition)
    for cond in ["human_only", "mouse_only", "mixed"]:
        no_phys = grouped[(grouped["feature_group"] == "drop_physicochemical") & (grouped["condition"] == cond)]
        if not no_phys.empty:
            best_idx = no_phys["macro_f1"].idxmax()
            best = no_phys.loc[best_idx]
            macros["ablBestAbsModel"] = MODEL_NAMES_SHORT.get(best["model"], best["model"])
            macros["ablBestAbsCond"] = cond
            macros["ablBestAbsF"] = best["macro_f1"]
            full_f1_arr = grouped[(grouped["feature_group"] == "full") & (grouped["model"] == best["model"]) & (grouped["condition"] == cond)]["macro_f1"].values
            if len(full_f1_arr) > 0 and full_f1_arr[0] > 0:
                macros["ablBestAbsDeltaPct"] = (best["macro_f1"] - full_f1_arr[0]) / full_f1_arr[0] * 100

    # Number of models whose macro F1 degrades when structural features are
    # removed (relative to the full feature set), per training condition.
    for cond, suffix in COND_SUFFIX_MAP.items():
        full_cond = grouped[(grouped["feature_group"] == "full") & (grouped["condition"] == cond)]
        drop_cond = grouped[(grouped["feature_group"] == "drop_structural") & (grouped["condition"] == cond)]
        full_map = dict(zip(full_cond["model"], full_cond["macro_f1"]))
        drop_map = dict(zip(drop_cond["model"], drop_cond["macro_f1"]))
        n_degraded = int(
            sum(1 for m, f in full_map.items() if m in drop_map and drop_map[m] < f)
        )
        macros[f"ablStruct{suffix}NModels"] = n_degraded

    # Per-model exemplar macros (condition-specific)
    model_pairs = [
        ("ablPhyschemKNNHuman", "knn", "human_only", "drop_physicochemical"),
        ("ablPhyschemCatBoostHuman", "catboost", "human_only", "drop_physicochemical"),
        ("ablStructCatBoostMouse", "catboost", "mouse_only", "drop_structural"),
        ("ablStructRFMouse", "random_forest", "mouse_only", "drop_structural"),
        ("ablSeqSVMLinMixed", "svm_linear", "mixed", "drop_sequential_evolutionary"),
        ("ablSeqGNBMixed", "gaussian_nb", "mixed", "drop_sequential_evolutionary"),
        # Per-model physicochemical effects under mixed training (Discussion).
        ("ablPhyschemRFMixed", "random_forest", "mixed", "drop_physicochemical"),
        ("ablPhyschemKNNMixed", "knn", "mixed", "drop_physicochemical"),
        ("ablPhyschemLRMixed", "logistic_regression", "mixed", "drop_physicochemical"),
        ("ablPhyschemGNBMixed", "gaussian_nb", "mixed", "drop_physicochemical"),
        ("ablPhyschemSVMLinMixed", "svm_linear", "mixed", "drop_physicochemical"),
    ]

    for macro_name, model, cond, fg in model_pairs:
        full_rows = grouped[(grouped["model"] == model) & (grouped["feature_group"] == "full") & (grouped["condition"] == cond)]
        fg_rows = grouped[(grouped["model"] == model) & (grouped["feature_group"] == fg) & (grouped["condition"] == cond)]
        if len(full_rows) > 0 and len(fg_rows) > 0:
            full_f1 = full_rows["macro_f1"].values[0]
            fg_f1 = fg_rows["macro_f1"].values[0]
            if full_f1 > 0:
                delta_pct = (fg_f1 - full_f1) / full_f1 * 100
                macros[macro_name] = delta_pct

    # ── Summary macros for the ablation section ────────────────────────
    # Total number of models in the ablation study.
    macros["nModelsTotal"] = len(MODELS_ORDERED)

    # Maximum % degradation from sequential/evolutionary feature removal
    # (across all training conditions and models).
    max_seq_drop = 0.0
    for cond in ["human_only", "mouse_only", "mixed"]:
        full = grouped[(grouped["feature_group"] == "full") & (grouped["condition"] == cond)].set_index("model")["macro_f1"]
        seq = grouped[(grouped["feature_group"] == "drop_sequential_evolutionary") & (grouped["condition"] == cond)].set_index("model")["macro_f1"]
        common = full.index.intersection(seq.index)
        if len(common) > 0:
            drops = (seq[common] - full[common]) / full[common] * 100
            max_seq_drop = max(max_seq_drop, -float(drops.min()))
    macros["maxSeqDrop"] = max_seq_drop

    # Reduced feature set (physicochemical removed) vs full under mixed training.
    # "Benefit" = relative improvement > 10%, "degrade" = any worsening,
    # "unchanged" = 0-10% relative change.
    full_mixed = grouped[(grouped["feature_group"] == "full") & (grouped["condition"] == "mixed")].set_index("model")["macro_f1"]
    red_mixed = grouped[(grouped["feature_group"] == "drop_physicochemical") & (grouped["condition"] == "mixed")].set_index("model")["macro_f1"]
    common = full_mixed.index.intersection(red_mixed.index)
    rel = (red_mixed[common] - full_mixed[common]) / full_mixed[common] * 100
    macros["nReducedBenefit"] = int((rel > 10).sum())
    macros["nReducedDegrade"] = int((rel < 0).sum())
    macros["nReducedUnchanged"] = int(((rel >= 0) & (rel <= 10)).sum())

    return macros


def append_ablation_macros(macros: dict, output_path: Path):
    """Append ablation macros to stats.tex."""
    lines = [
        "",
        "% Ablation: mean relative Delta pct by group and condition",
        "% (auto-generated by generate_v3_stats_tables.py)",
    ]

    for key in [
        "ablStructHuman", "ablStructMixed", "ablStructMouse",
        "ablPhyschemHuman", "ablPhyschemMixed", "ablPhyschemMouse",
        "ablSeqHuman", "ablSeqMixed", "ablSeqMouse",
    ]:
        val = macros.get(key, 0)
        sign = "+" if val >= 0 else ""
        lines.append(f"\\newcommand{{\\{key}}}{{{sign}{val:.1f}}}")

    lines.append("")
    lines.append("% Ablation: notable absolute F1 scores (features minus physicochemical)")
    lines.append(f"\\newcommand{{\\ablBestAbsModel}}{{{macros.get('ablBestAbsModel', 'XGBoost')}}}")
    lines.append(f"\\newcommand{{\\ablBestAbsCond}}{{{macros.get('ablBestAbsCond', 'mixed')}}}")
    _f = macros.get('ablBestAbsF', 0.5)
    lines.append(f"\\newcommand{{\\ablBestAbsF}}{{{_f:.3f}}}")
    _dp = macros.get('ablBestAbsDeltaPct', 0)
    _sign = "+" if _dp >= 0 else ""
    lines.append(f"\\newcommand{{\\ablBestAbsDeltaPct}}{{{_sign}{_dp:.1f}}}")

    lines.append("")
    lines.append("% Ablation: number of models degraded by removing structural features")
    for key in [
        "ablStructHumanNModels", "ablStructMixedNModels", "ablStructMouseNModels",
    ]:
        lines.append(f"\\newcommand{{\\{key}}}{{{macros.get(key, 0)}}}")

    lines.append("")
    lines.append("% Ablation: per-model exemplar macros for paper prose")
    for key in [
        "ablPhyschemKNNHuman", "ablPhyschemCatBoostHuman",
        "ablStructCatBoostMouse", "ablStructRFMouse",
        "ablSeqSVMLinMixed", "ablSeqGNBMixed",
        "ablPhyschemRFMixed", "ablPhyschemKNNMixed",
        "ablPhyschemLRMixed", "ablPhyschemGNBMixed",
        "ablPhyschemSVMLinMixed",
    ]:
        val = macros.get(key, 0)
        sign = "+" if val >= 0 else ""
        lines.append(f"\\newcommand{{\\{key}}}{{{sign}{val:.1f}}}")

    lines.append("")
    lines.append("% Ablation: model count and reduced-feature-set summary")
    lines.append(f"\\newcommand{{\\nModelsTotal}}{{{macros.get('nModelsTotal', 10)}}}")
    _msd = macros.get('maxSeqDrop', 0)
    lines.append(f"\\newcommand{{\\maxSeqDrop}}{{{_msd:.1f}}}")
    lines.append(f"\\newcommand{{\\nReducedBenefit}}{{{macros.get('nReducedBenefit', 0)}}}")
    lines.append(f"\\newcommand{{\\nReducedDegrade}}{{{macros.get('nReducedDegrade', 0)}}}")
    lines.append(f"\\newcommand{{\\nReducedUnchanged}}{{{macros.get('nReducedUnchanged', 0)}}}")

    lines.append("")

    with open(output_path / "stats.tex", "a") as f:
        f.write("\n".join(lines))
    print(f"  Appended ablation macros to {output_path / 'stats.tex'}")


# ─── Reduced Features Table ──────────────────────────────────────────────────


def generate_reduced_features_table(df: pd.DataFrame, output_path: Path):
    """
    Generate reduced_features.tex — full vs reduced (no physicochemical) comparison.

    v3 ablation has no training condition dimension (single result set).
    Columns: Model | Full F1 | Reduced F1 | Δ (%)
    """
    grouped = df.groupby(["model", "feature_group"])["macro_f1"].mean().reset_index()

    lines = [
        "\\begin{table}[H]",
        "  \\centering",
        "  \\small",
        ("  \\caption{\\aha{Full (50~features) vs.\\ reduced (17~features: structural"
         " $+$ sequential/evolutionary) macro \\fone{} for all ten models."
         " The reduced set is obtained by removing the 33~physicochemical"
         " features. $\\Delta$\\% is the relative change. Results are shown"
         " for mixed training.}}"),
        "  \\label{tab:reduced_features}",
        ("  \\begin{tabular}{l S[table-format=1.3,round-mode=places,round-precision=3]"
         " S[table-format=1.3,round-mode=places,round-precision=3]"
         " S[table-format=+2.1,round-mode=places,round-precision=1]}"),
        "    \\toprule",
        "    {Model} & {Full F1} & {Reduced F1} & {$\\Delta$ (\\%)} \\\\",
        "    \\midrule",
    ]

    sums = {"full": [], "red": []}

    for model in MODELS_ORDERED:
        model_data = grouped[grouped["model"] == model]
        full_f1 = model_data[model_data["feature_group"] == "full"]["macro_f1"].values
        red_f1 = model_data[model_data["feature_group"] == "drop_physicochemical"]["macro_f1"].values

        if len(full_f1) > 0 and len(red_f1) > 0:
            model_short = MODEL_NAMES_SHORT.get(model, model)
            f_f1 = full_f1[0]
            r_f1 = red_f1[0]
            delta_pct = (r_f1 - f_f1) / f_f1 * 100 if f_f1 > 0 else 0
            sign = "+" if delta_pct >= 0 else ""
            # Bold if improvement > 5%
            if delta_pct > 5:
                line = f"    {model_short:<12s} & {{\\bfseries {f_f1:.3f}}} & {{\\bfseries {r_f1:.3f}}} & {{\\bfseries {sign}{delta_pct:.1f}}}"
            else:
                line = f"    {model_short:<12s} & {{{f_f1:.3f}}} & {{{r_f1:.3f}}} & {{{sign}{delta_pct:.1f}}}"
            lines.append(line + " \\\\")
            sums["full"].append(f_f1)
            sums["red"].append(r_f1)
        else:
            lines.append(f"    {MODEL_NAMES_SHORT.get(model, model):<12s} & --- & --- & --- \\\\")

    # Mean row
    lines.append("    \\addlinespace")
    if sums["full"] and sums["red"]:
        mean_full = np.mean(sums["full"])
        mean_red = np.mean(sums["red"])
        delta_pct = (mean_red - mean_full) / mean_full * 100 if mean_full > 0 else 0
        sign = "+" if delta_pct >= 0 else ""
        lines.append(f"    Mean       & {{{mean_full:.3f}}} & {{{mean_red:.3f}}} & {{{sign}{delta_pct:.1f}}} \\\\")

    lines.extend([
        "    \\bottomrule",
        "  \\end{tabular}",
        "\\end{table}",
        "",
    ])

    with open(output_path / "reduced_features.tex", "w") as f:
        f.write("\n".join(lines))
    print(f"  Wrote {output_path / 'reduced_features.tex'}")


# ─── Main Pipeline ───────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Generate v3 LaTeX table files for the VEP paper"
    )
    parser.add_argument(
        "--pdb", default="6BQN",
        choices=["6BQN", "6WTH", "6WTH_6BQN"],
        help="PDB structure to use (default: 6BQN)"
    )
    parser.add_argument(
        "--species-transfer-dir", type=Path, default=DEFAULT_SPECIES_DIR,
        help=f"Species transfer results directory (default: {DEFAULT_SPECIES_DIR})"
    )
    parser.add_argument(
        "--ablation-dir", type=Path, default=DEFAULT_ABLATION_DIR,
        help=f"Ablation results directory (default: {DEFAULT_ABLATION_DIR})"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for .tex files (default: {DEFAULT_OUTPUT_DIR})"
    )
    parser.add_argument(
        "--tag", default="v3_hpc_species_ssp",
        help="Subdirectory tag for species transfer results"
    )
    parser.add_argument(
        "--ablation-tag", default="v3_hpc_ablation_featuregroup",
        help="Subdirectory tag for ablation results"
    )
    args = parser.parse_args()

    print(f"V3 Stats Table Generator")
    print(f"  PDB:      {args.pdb}")
    print(f"  Species:  {args.species_transfer_dir}")
    print(f"  Ablation: {args.ablation_dir}")
    print(f"  Output:   {args.output_dir}")
    print()

    # Ensure output directory exists
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load data
    print("Loading species transfer data...")
    st_df = load_species_transfer_data(args.pdb, args.species_transfer_dir, args.tag)
    print(f"  {len(st_df)} rows loaded")

    print("Loading no-physicochem species transfer data...")
    st_no_physchem_df = load_species_transfer_data_no_physchem(args.pdb, args.species_transfer_dir)
    if not st_no_physchem_df.empty:
        st_df = pd.concat([st_df, st_no_physchem_df], ignore_index=True)
        print(f"  Combined: {len(st_df)} rows total (including {len(st_no_physchem_df)} no-physicochem)")
    else:
        print("  No no-physicochem data found, continuing with standard encodings only")

    print("Loading ablation data...")
    abl_df = load_ablation_data(args.pdb, args.ablation_dir, args.ablation_tag)
    print(f"  {len(abl_df)} rows loaded")
    print()

    # Step 2: Generate stats.tex (overwrite + append)
    print("Generating stats.tex...")
    generate_summary_stats(st_df, args.output_dir)
    append_dataset_stats(args.output_dir)
    append_additional_macros(load_dataset_stats(), args.output_dir)

    print("Generating class_distribution.tex...")
    generate_class_distribution_table(args.output_dir)

    # Step 3: Generate species transfer tables
    print("Generating top_results.tex...")
    generate_top_results_table(st_df, args.output_dir)

    print("Generating full_results.tex...")
    generate_full_results_table(st_df, args.output_dir)

    # Step 4: Compute Wilcoxon and generate tables
    print("Computing Wilcoxon...")
    records = compute_wilcoxon(st_df)
    print(f"  Computed for {len(records)} model-encoding combinations")

    print("Generating wilcoxon.tex...")
    wilcoxon_stats = generate_wilcoxon_table(records, args.output_dir)

    print("Appending Wilcoxon macros to stats.tex...")
    append_wilcoxon_macros(wilcoxon_stats, args.output_dir)

    print("Generating perclass_f1.tex...")
    generate_perclass_table(st_df, records, args.output_dir)

    print("Generating best_delta.tex...")
    best_delta_macros = generate_best_delta_table(st_df, args.output_dir)
    append_best_delta_macros(best_delta_macros, args.output_dir)

    # Step 5: Generate ablation tables
    print("Generating ablation.tex...")
    ablation_macros = generate_ablation_table(abl_df, args.output_dir)

    print("Appending ablation macros to stats.tex...")
    append_ablation_macros(ablation_macros, args.output_dir)

    print("Generating reduced_features.tex...")
    generate_reduced_features_table(abl_df, args.output_dir)

    print()
    print("All tables generated successfully.")
    print(f"  Output: {args.output_dir / 'stats.tex'}")
    print(f"  Output: {args.output_dir / 'class_distribution.tex'}")
    print(f"  Output: {args.output_dir / 'top_results.tex'}")
    print(f"  Output: {args.output_dir / 'full_results.tex'}")
    print(f"  Output: {args.output_dir / 'wilcoxon.tex'}")
    print(f"  Output: {args.output_dir / 'perclass_f1.tex'}")
    print(f"  Output: {args.output_dir / 'best_delta.tex'}")
    print(f"  Output: {args.output_dir / 'ablation.tex'}")
    print(f"  Output: {args.output_dir / 'reduced_features.tex'}")


if __name__ == "__main__":
    main()