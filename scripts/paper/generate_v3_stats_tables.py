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
from encoding_display import ENCODING_DISPLAY

ENCODING_NAMES = dict(ENCODING_DISPLAY)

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
                            # Run identity: seed/fold are retained so that the
                            # summary-row significance can pair human_only and
                            # mixed runs by (model, base_seed, fold).
                            "seed": row.get("seed"),
                            "fold": row.get("fold"),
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
                            # Run identity retained for paired summary-row tests.
                            "seed": row.get("seed"),
                            "fold": row.get("fold"),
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
                        # Run identity retained for paired summary-row tests.
                        "seed": row.get("seed"),
                        "fold": row.get("fold"),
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

    # ── Extended dataset stats from the provenance chain ───────────────
    # These files are inputs to the numbers reported in the paper's Methods
    # (raw entries -> cleaned entries -> conflicts -> final set); they are not
    # used to train models. See data/provenance/README.md.
    cleaned_path = PROJECT_ROOT / "data" / "provenance" / "cleaned_mutations.csv"
    raw_path = PROJECT_ROOT / "data" / "provenance" / "mutant_data.csv"
    conflict_path = PROJECT_ROOT / "data" / "provenance" / "conflicting_annotations.csv"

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
    annotated_path = PROJECT_ROOT / "data" / "provenance" / "mutant_data_annotated.csv"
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

    # ── Counts re-derived on the analysis set ──────────────────────────
    # The blocks above read the pre-curation files, which describe the
    # *filtering chain* (502 raw -> 362 cleaned). The three numbers below are
    # quoted in the paper as properties of the final dataset, so they must be
    # counted on the same 296 rows as \nTotal -- otherwise the assay shares do
    # not sum to 100% and the position count refers to variants that were
    # dropped during curation.
    if "protein_subunit" in df.columns and "mutation_position" in df.columns:
        # Counted per species: human and mouse positions live in different
        # UniProt numbering frames, so alpha-100(human) and alpha-100(mouse)
        # are different residues. This is also the grouping the CV splitter
        # uses (make_position_group_key), so the two numbers agree.
        if "species" in df.columns:
            extended["nUniqPos"] = int(
                df.groupby(["species", "protein_subunit", "mutation_position"]).ngroups
            )
        else:
            extended["nUniqPos"] = int(
                df.groupby(["protein_subunit", "mutation_position"]).ngroups
            )
    if "measuring_technique" in df.columns:
        mt = df["measuring_technique"].astype(str).str.lower()
        extended["nNaSelf"] = int(mt.str.contains("self", na=False).sum())
        extended["nElectrophys"] = int(
            (mt.str.contains("electrophys", na=False) & ~mt.str.contains("self", na=False)).sum()
        )
    if "pathology" in df.columns:
        path = df["pathology"].astype(str).str.strip().str.lower()
        extended["nLiddle"] = int(path.str.startswith("liddle", na=False).sum())
        extended["nCF"] = int(path.str.startswith("cf", na=False).sum())
        extended["nHypertension"] = int(path.str.startswith("hypertension", na=False).sum())
        extended["nPHA"] = int(path.str.startswith("pha", na=False).sum())
        # "undefined" is an explicit non-classification, not a disease; it is
        # excluded, so that the per-disease counts sum to nClinical.
        extended["nClinical"] = int(
            extended["nLiddle"] + extended["nCF"]
            + extended["nHypertension"] + extended["nPHA"]
        )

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
        f"\\newcommand{{\\nUniqPos}}{{{stats.get('nUniqPos', 230)}}}",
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


def append_additional_macros(stats: dict, output_path: Path, n_seeds: int = 0):
    """Append dataset-derived macros to stats.tex.

    ``n_seeds`` is the number of outer-CV seeds actually present in the loaded
    results (each seed x 5 folds gives one run per configuration); it is counted
    from the results rather than hardcoded, so the macros follow the data.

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
        f"\\newcommand{{\\nSeeds}}{{{n_seeds or 50}}}",
        "\\newcommand{\\nFolds}{5}",
        f"\\newcommand{{\\nRuns}}{{{(n_seeds or 50) * 5}}}",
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

    # Mean across all 50 model-encoding combos for each condition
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
    """Generate full_results.tex — all 50 model-encoding combinations."""
    grouped = df.groupby(["model", "encoding", "condition"])["macro_f1"].agg(["mean", "std"]).reset_index()

    lines = [
        "\\begin{longtable}{llSSS}",
        "\\caption{\\aha{Complete macro \\fone{} scores for all 50 model--encoding combinations across three training conditions.}}",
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
    and computes the test statistic.  The *same* pairing methodology is applied
    to mouse_only vs human_only, so each record also carries the mouse-only
    mean, paired difference and p-value.

    Returns list of dicts with: model, encoding, delta_mean, p_value,
    mouse_mean, mouse_delta_mean, mouse_p_value.
    """
    records = []
    for (model, enc), grp in df.groupby(["model", "encoding"]):
        human_vals = grp[grp["condition"] == "human_only"]["macro_f1"].values
        mixed_vals = grp[grp["condition"] == "mixed"]["macro_f1"].values
        mouse_vals = grp[grp["condition"] == "mouse_only"]["macro_f1"].values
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

        # Mouse-only vs human-only, using the same pairing methodology as mixed.
        mouse_mean = float("nan")
        mouse_delta_mean = float("nan")
        mouse_p = float("nan")
        mouse_deltas = np.array([], dtype=float)
        if len(mouse_vals) > 0:
            nm = min(len(human_vals), len(mouse_vals))
            human_m = human_vals[:nm]
            mouse_m = mouse_vals[:nm]
            mouse_deltas = mouse_m - human_m
            mouse_mean = float(mouse_m.mean())
            mouse_delta_mean = float(mouse_deltas.mean())
            try:
                _, mouse_p = wilcoxon(mouse_deltas, alternative="two-sided")
            except ValueError:
                # All differences are zero
                mouse_p = 1.0

        records.append({
            "model": model,
            "encoding": enc,
            "delta_mean": delta_mean,
            "human_mean": float(human_vals.mean()),
            "mixed_mean": float(mixed_vals.mean()),
            "mouse_mean": mouse_mean,
            "p_value": p,
            "mouse_delta_mean": mouse_delta_mean,
            "mouse_p_value": mouse_p,
            # Raw paired differences (mixed - human) retained so that the
            # summary rows can aggregate the same paired data across all
            # model--encoding configurations.
            "deltas": delta,
            "mouse_deltas": mouse_deltas,
        })
    return records


def compute_summary_row_deltas(df: pd.DataFrame) -> dict:
    """
    Pooled, identity-paired differences (mixed - human_only) per encoding.

    Unlike :func:`compute_wilcoxon` (which pairs the seed-averaged per-model
    means, giving ``n = number of models``), this pools *all runs* for a given
    encoding and pairs each ``human_only`` run with the ``mixed`` run that has
    the same **run identity**.

    Run identity
    ------------
    The v3 runner encodes the condition and fold into the random-seed column::

        human_only seed = base_seed * 1000 + fold
        mouse_only seed = base_seed * 1000 + fold + 100
        mixed      seed = base_seed * 1000 + fold + 200

    (see ``vep/training/v3/cross_validation.py``).  The raw ``seed`` values
    therefore differ between conditions, so pairing must be done on the
    **base seed** (``seed // 1000``), not on the raw ``seed``.  We pair on
    ``(model, base_seed, fold)`` with an explicit index join so each
    human_only run is matched to its corresponding mixed run.

    Returns
    -------
    dict
        ``encoding -> {"mixed": np.ndarray, "mouse": np.ndarray}`` of paired
        differences vs ``human_only`` (``mixed - human_only`` and
        ``mouse_only - human_only`` respectively).
    """
    work = df.copy()
    # Recover the run identity from the condition/fold-encoded seed value.
    work["base_seed"] = work["seed"] // 1000
    key_cols = ["model", "base_seed", "fold"]

    pooled = {}
    for enc, grp in work.groupby("encoding"):
        human = grp[grp["condition"] == "human_only"]
        mixed = grp[grp["condition"] == "mixed"]
        mouse = grp[grp["condition"] == "mouse_only"]
        if human.empty or mixed.empty:
            continue
        # Average duplicate runs defensively, then pair by explicit identity
        # (never rely on positional row order).
        h = human.groupby(key_cols)["macro_f1"].mean()
        m = mixed.groupby(key_cols)["macro_f1"].mean()
        joined = pd.concat(
            [h.rename("human"), m.rename("mixed")], axis=1, join="inner"
        )
        # Guard against silently dropping unmatched runs.
        if len(h) != len(m) or len(joined) != len(h):
            print(
                f"[WARN] Pairing mismatch for encoding={enc}: "
                f"human={len(h)} mixed={len(m)} paired={len(joined)}"
            )
        mixed_diffs = (joined["mixed"] - joined["human"]).to_numpy(dtype=float)

        # Mouse-only vs human-only, paired by the same run identity.
        mouse_diffs = np.array([], dtype=float)
        if not mouse.empty:
            mo = mouse.groupby(key_cols)["macro_f1"].mean()
            joined_m = pd.concat(
                [h.rename("human"), mo.rename("mouse")], axis=1, join="inner"
            )
            if len(h) != len(mo) or len(joined_m) != len(h):
                print(
                    f"[WARN] Mouse pairing mismatch for encoding={enc}: "
                    f"human={len(h)} mouse={len(mo)} paired={len(joined_m)}"
                )
            mouse_diffs = (joined_m["mouse"] - joined_m["human"]).to_numpy(dtype=float)

        pooled[enc] = {"mixed": mixed_diffs, "mouse": mouse_diffs}
        print(
            f"  [wilcoxon summary] {enc}: mixed paired n={len(mixed_diffs)}, "
            f"mouse paired n={len(mouse_diffs)} "
            f"(models={joined.index.get_level_values('model').nunique()}, "
            f"base_seeds={joined.index.get_level_values('base_seed').nunique()})"
        )
    return pooled


def generate_wilcoxon_table(
    records: list, output_path: Path, summary_deltas: Optional[dict] = None
):
    """Generate wilcoxon.tex with two human / mouse / mixed tables.

    Table 1 (``tab:wilcoxon``) reports the mean macro F1 under human-only
    (human), mouse-only (mouse) and mixed (mixed) training for every
    model--encoding combination, with significant improvements in bold and
    significant degradations in italics.  Table 2 (``tab:wilcoxon_sig``) is
    identical except that mouse and mixed values that are *not* significantly
    different from human are replaced by a dash.  Both tables end with Mean and
    Median summary rows, whose mouse and mixed cells carry the significance
    formatting (bold/italic); the dash rule does *not* apply to these summary
    rows, which always show their numeric values in both tables.

    The summary rows are *per encoding column* (one Mean/Median per encoding
    group).  Their significance is therefore assessed **per column**, using a
    single two-sided Wilcoxon signed-rank test per encoding on the pooled
    paired differences (``mouse_only - human_only`` and ``mixed - human_only``)
    computed over *all runs* (all models, all seeds, all folds) for that
    encoding.  Each ``human_only`` run is paired with the ``mouse_only`` /
    ``mixed`` run sharing the same run identity ``(model, base_seed, fold)``
    (``summary_deltas``).  The ``\\aha`` text-colouring macro is no longer used.
    """
    # Build lookup: model -> encoding -> record
    lookup = {}
    for rec in records:
        lookup.setdefault(rec["model"], {})[rec["encoding"]] = rec

    # Per-encoding column values (across models) for the summary rows.
    human_cols = {enc: [] for enc in ENCODINGS}
    mouse_cols = {enc: [] for enc in ENCODINGS}
    mixed_cols = {enc: [] for enc in ENCODINGS}
    for model in MODELS_ORDERED:
        if model not in lookup:
            continue
        for enc in ENCODINGS:
            rec = lookup[model].get(enc)
            if rec is None:
                continue
            human_cols[enc].append(rec["human_mean"])
            mouse_cols[enc].append(rec["mouse_mean"])
            mixed_cols[enc].append(rec["mixed_mean"])

    # Significance of the summary rows, assessed PER ENCODING COLUMN.
    #
    # The summary rows are per-column (one Mean/Median per encoding group), so
    # each column is tested independently.  For each encoding we pool ALL runs
    # (all models x all seeds x all folds), pairing each human_only run with
    # the mixed run of the same identity (model, base_seed, fold), and run a
    # single two-sided Wilcoxon signed-rank test on that pooled set of paired
    # differences mixed - human_only.  Sample size is therefore the number of
    # matched runs per encoding (e.g. 10 models x 10 seeds x 5 folds = 500 for
    # the four main encodings; fewer for no-physchem if fewer models ran).
    #
    # ``summary_deltas`` is produced by :func:`compute_summary_row_deltas`.
    # If it is not supplied (legacy callers), we fall back to the previous
    # per-model-mean test (n = number of models).
    def _sig_from_diffs(diffs, fallback_deltas):
        """Two-sided Wilcoxon on pooled paired diffs, with legacy fallback."""
        if diffs is not None and len(diffs):
            diffs = np.asarray(diffs, dtype=float)
            try:
                _, p = wilcoxon(diffs, alternative="two-sided")
            except ValueError:
                # All differences are zero.
                p = 1.0
            delta = float(diffs.mean())
        else:
            # Legacy fallback: per-model mean differences (n = #models).
            model_deltas = np.asarray(fallback_deltas, dtype=float)
            if model_deltas.size:
                try:
                    _, p = wilcoxon(model_deltas, alternative="two-sided")
                except ValueError:
                    p = 1.0
                delta = float(model_deltas.mean())
            else:
                p = 1.0
                delta = 0.0
        return {
            "is_sig": p < 0.05,
            "is_improve": delta > 0,
            "is_degrade": delta < 0,
            "p_value": p,
            "delta": delta,
        }

    summary_sig = {}
    for enc in ENCODINGS:
        entry = summary_deltas.get(enc) if summary_deltas is not None else None
        if isinstance(entry, dict):
            mixed_diffs = entry.get("mixed")
            mouse_diffs = entry.get("mouse")
        else:
            # Legacy: entry is the mixed diffs array (or None).
            mixed_diffs = entry
            mouse_diffs = None

        mixed_fallback = [
            lookup[m][enc]["delta_mean"]
            for m in MODELS_ORDERED
            if m in lookup and enc in lookup[m]
        ]
        mouse_fallback = [
            lookup[m][enc]["mouse_delta_mean"]
            for m in MODELS_ORDERED
            if m in lookup and enc in lookup[m]
        ]

        summary_sig[enc] = {
            "mixed": _sig_from_diffs(mixed_diffs, mixed_fallback),
            "mouse": _sig_from_diffs(mouse_diffs, mouse_fallback),
        }
        for cond in ("mouse", "mixed"):
            s = summary_sig[enc][cond]
            print(
                f"  [wilcoxon summary] {enc} ({cond} vs human): "
                f"p={s['p_value']:.3e} delta={s['delta']:+.4f} "
                f"sig={'improve' if s['is_sig'] and s['is_improve'] else ('degrade' if s['is_sig'] and s['is_degrade'] else 'n.s.')}"
            )

    def _fmt(value: float) -> str:
        return f"{value:.2f}"

    def _summary_row(label: str, stat_fn) -> str:
        cells = [f"    {label}"]
        for enc in ENCODINGS:
            h = stat_fn(human_cols[enc]) if human_cols[enc] else float("nan")
            mo = stat_fn(mouse_cols[enc]) if mouse_cols[enc] else float("nan")
            m = stat_fn(mixed_cols[enc]) if mixed_cols[enc] else float("nan")
            human_str = _fmt(h)
            mouse_str = _fmt(mo)
            mixed_str = _fmt(m)
            # Per-column significance (same convention as the per-cell values):
            # bold for significant improvement, italics for significant
            # degradation, plain otherwise.
            #
            # NOTE: the dash rule that hides non-significant values in Table 2
            # (``tab:wilcoxon_sig``) is deliberately NOT applied here.  The Mean
            # and Median summary rows always show their numeric values in both
            # tables, retaining only the bold/italic significance formatting.
            sig_mo = summary_sig[enc]["mouse"]
            if sig_mo["is_sig"] and sig_mo["is_improve"]:
                mouse_str = f"\\textbf{{{mouse_str}}}"
            elif sig_mo["is_sig"] and sig_mo["is_degrade"]:
                mouse_str = f"\\textit{{{mouse_str}}}"
            sig = summary_sig[enc]["mixed"]
            if sig["is_sig"] and sig["is_improve"]:
                mixed_str = f"\\textbf{{{mixed_str}}}"
            elif sig["is_sig"] and sig["is_degrade"]:
                mixed_str = f"\\textit{{{mixed_str}}}"
            cells.append(f" & {human_str} & {mouse_str} & {mixed_str}")
        cells.append(" \\\\")
        return "".join(cells)

    def _build_table(label: str, caption: str, dash_nonsig: bool):
        lines = [
            "\\begin{table*}[htb]",
            "  \\centering",
            "  \\small",
            f"  \\caption{{{caption}}}",
            f"  \\label{{{label}}}",
            "  \\resizebox{\\textwidth}{!}{%",
            "  \\begin{tabular}{l" + "rrr" * len(ENCODINGS) + "}",
            "    \\toprule",
        ]

        # Encoding group header.
        header = ["    "]
        for enc in ENCODINGS:
            header.append(f"& \\multicolumn{{3}}{{c}}{{{ENCODING_NAMES[enc]}}}")
        lines.append(" ".join(header) + " \\\\")

        # cmidrule under each encoding group.
        cmid = "    "
        for i in range(len(ENCODINGS)):
            lo = 2 + 3 * i
            hi = lo + 2
            cmid += f"\\cmidrule(lr){{{lo}-{hi}}}"
        lines.append(cmid)

        # Sub-header: human / mouse / mixed per encoding.
        sub = ["    Model"]
        for _ in ENCODINGS:
            sub.append("& human & mouse & mixed")
        lines.append(" ".join(sub) + " \\\\")
        lines.append("    \\midrule")

        n_sig_improve = 0
        n_sig_degrade = 0
        best_sig_delta = 0.0
        best_sig_model = ""
        best_sig_enc = ""
        best_sig_p = 1.0

        for model in MODELS_ORDERED:
            model_short = MODEL_NAMES_SHORT.get(model, model)
            if model not in lookup:
                continue
            cells = [f"    {model_short}"]
            for enc in ENCODINGS:
                rec = lookup[model].get(enc)
                if rec is None:
                    cells.append(" & --- & --- & ---")
                    continue

                human = rec["human_mean"]
                mouse = rec.get("mouse_mean", float("nan"))
                mixed = rec["mixed_mean"]
                delta = rec["delta_mean"]
                p = rec["p_value"]
                mouse_delta = rec.get("mouse_delta_mean", float("nan"))
                mouse_p = rec.get("mouse_p_value", float("nan"))

                is_sig = p < 0.05
                is_improve = delta > 0
                is_degrade = delta < 0

                mouse_is_sig = mouse_p < 0.05
                mouse_is_improve = mouse_delta > 0
                mouse_is_degrade = mouse_delta < 0

                human_str = _fmt(human)
                mouse_str = _fmt(mouse)
                mixed_str = _fmt(mixed)

                # Mouse-only vs human-only significance (same convention).
                if mouse_is_sig and mouse_is_improve:
                    mouse_str = f"\\textbf{{{mouse_str}}}"
                elif mouse_is_sig and mouse_is_degrade:
                    mouse_str = f"\\textit{{{mouse_str}}}"

                if is_sig and is_improve:
                    mixed_str = f"\\textbf{{{mixed_str}}}"
                    n_sig_improve += 1
                    if abs(delta) > abs(best_sig_delta):
                        best_sig_delta = delta
                        best_sig_model = model_short
                        best_sig_enc = ENCODING_NAMES.get(enc, enc)
                        best_sig_p = p
                elif is_sig and is_degrade:
                    mixed_str = f"\\textit{{{mixed_str}}}"
                    n_sig_degrade += 1

                # Table 2: hide non-significant values behind a dash.
                if dash_nonsig and not mouse_is_sig:
                    mouse_str = "-"
                if dash_nonsig and not is_sig:
                    mixed_str = "-"

                cells.append(f" & {human_str} & {mouse_str} & {mixed_str}")
            cells.append(" \\\\")
            lines.append("".join(cells))

        lines.append("    \\midrule")
        lines.append(_summary_row("Mean", np.mean))
        lines.append(_summary_row("Median", np.median))
        lines.extend([
            "    \\bottomrule",
            "  \\end{tabular}%",
            "  }",
            "\\end{table*}",
            "",
        ])

        stats = {
            "n_sig_improve": n_sig_improve,
            "n_sig_degrade": n_sig_degrade,
            "best_sig_delta": best_sig_delta,
            "best_sig_model": best_sig_model,
            "best_sig_enc": best_sig_enc,
            "best_sig_p": best_sig_p,
        }
        return lines, stats

    caption_full = (
        "Mouse-only and mixed vs.\\ human-only training: mean macro \\fone{} "
        "under human-only (human), mouse-only (mouse) and mixed (mixed) training "
        "for each model--encoding combination ($n=10$ seed-averaged pairs per "
        "condition; $\\alpha=0.05$). Significant improvements ($p<0.05$, "
        "mouse/mixed $>$ human) are shown in bold; significant degradations are "
        "italicised. The \\emph{Mean} and \\emph{Median} rows summarise each "
        "encoding column across all models; their significance is assessed per "
        "column with a single two-sided Wilcoxon signed-rank test on the pooled "
        "paired differences (mouse/mixed $-$ human-only) over all runs (all "
        "models, seeds and folds), paired by run identity."
    )
    caption_sig = (
        "Mouse-only and mixed vs.\\ human-only training: mean macro \\fone{} "
        "under human-only (human), mouse-only (mouse) and mixed (mixed) training "
        "for each model--encoding combination ($n=10$ seed-averaged pairs per "
        "condition; $\\alpha=0.05$). Only mouse and mixed values that differ "
        "significantly from human ($p<0.05$) are shown; non-significant mouse and "
        "mixed values are replaced by a dash (--). Significant improvements are "
        "shown in bold; significant degradations are italicised. The \\emph{Mean} "
        "and \\emph{Median} rows always report their numeric values (the dash rule "
        "does not apply to them) and summarise each encoding column across all "
        "models; their significance is assessed per column with a single "
        "two-sided Wilcoxon signed-rank test on the pooled paired differences "
        "(mouse/mixed $-$ human-only) over all runs (all models, seeds and folds), "
        "paired by run identity."
    )

    lines_full, stats = _build_table("tab:wilcoxon", caption_full, dash_nonsig=False)
    lines_sig, _ = _build_table("tab:wilcoxon_sig", caption_sig, dash_nonsig=True)

    with open(output_path / "wilcoxon.tex", "w") as f:
        f.write("\n".join(lines_full + lines_sig))
    print(f"  Wrote {output_path / 'wilcoxon.tex'}")

    # Return summary stats for stats.tex
    return stats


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


def _perclass_paired_diffs(
    df: pd.DataFrame, enc: str, metric: str, cond: str, model: Optional[str] = None
) -> np.ndarray:
    """Paired per-run differences (``cond - human_only``) for one class metric.

    Mirrors :func:`compute_summary_row_deltas`: runs are paired by the run
    identity ``(model, base_seed, fold)``, where ``base_seed = seed // 1000``
    (the v3 runner encodes condition and fold into the seed).  When ``model``
    is given, only that model's runs are used (per-cell test); otherwise all
    models are pooled (summary-row test).
    """
    work = df[df["encoding"] == enc]
    if model is not None:
        work = work[work["model"] == model]
    if work.empty:
        return np.array([], dtype=float)
    work = work.copy()
    work["base_seed"] = work["seed"] // 1000
    key_cols = ["model", "base_seed", "fold"]
    human = work[work["condition"] == "human_only"]
    other = work[work["condition"] == cond]
    if human.empty or other.empty:
        return np.array([], dtype=float)
    h = human.groupby(key_cols)[metric].mean()
    o = other.groupby(key_cols)[metric].mean()
    joined = pd.concat([h.rename("human"), o.rename("other")], axis=1, join="inner")
    return (joined["other"] - joined["human"]).to_numpy(dtype=float)


def _perclass_sig(diffs: np.ndarray) -> dict:
    """Two-sided Wilcoxon signed-rank test on paired differences (alpha=0.05)."""
    diffs = np.asarray(diffs, dtype=float)
    if diffs.size == 0:
        return {
            "is_sig": False,
            "is_improve": False,
            "is_degrade": False,
            "p_value": 1.0,
            "delta": 0.0,
        }
    try:
        _, p = wilcoxon(diffs, alternative="two-sided")
    except ValueError:
        # All differences are zero.
        p = 1.0
    delta = float(diffs.mean())
    return {
        "is_sig": p < 0.05,
        "is_improve": delta > 0,
        "is_degrade": delta < 0,
        "p_value": p,
        "delta": delta,
    }


def _format_sig_cell(value: float, sig: dict, dash_nonsig: bool = True) -> str:
    """Format a mouse/mixed cell using the ``wilcoxon.tex`` convention.

    Bold = significant improvement, italic = significant degradation, and
    ``-`` = no significant difference (when ``dash_nonsig`` is true).  Summary
    rows pass ``dash_nonsig=False`` so they always show their numeric value.
    """
    s = f"{value:.2f}"
    if sig["is_sig"] and sig["is_improve"]:
        return f"\\textbf{{{s}}}"
    if sig["is_sig"] and sig["is_degrade"]:
        return f"\\textit{{{s}}}"
    return "-" if dash_nonsig else s


def generate_perclass_table(df: pd.DataFrame, records: list, output_path: Path):
    """
    Generate one per-class F1 table per encoding.

    Each table uses the same significance convention as ``wilcoxon.tex``: rows
    are models, column groups are the three functional classes (LoF, NnE, GoF),
    and each group has human / mouse / mixed sub-columns, with Mean and Median
    summary rows. Values are seed- and fold-averaged. Mouse and mixed cells are
    compared with human-only using a two-sided Wilcoxon signed-rank test on
    paired per-run differences (paired by run identity, ``alpha=0.05``):
    significant improvements are bold, significant degradations are italicised,
    and non-significant differences are shown as ``-``. The Mean/Median rows
    always show numeric values and carry only the bold/italic formatting.

    Files written (one per encoding)::

        perclass_f1_ordinal.tex
        perclass_f1_onehot.tex
        perclass_f1_fullseq.tex
        perclass_f1_combined.tex
        perclass_f1_no_physchem.tex

    The No-Physchem encoding is additionally written to ``perclass_f1.tex``
    (the main-text table, label ``tab:perclass_f1``); its per-encoding copy
    uses the distinct label ``tab:perclass_f1_no_physchem``.
    """
    grouped = df.groupby(["model", "encoding", "condition"])[
        ["macro_f1", "f1_lof", "f1_nne", "f1_gof"]
    ].mean().reset_index()

    class_cols = [("f1_lof", "LoF"), ("f1_nne", "NnE"), ("f1_gof", "GoF")]
    cond_cols = [
        ("human_only", "human"),
        ("mouse_only", "mouse"),
        ("mixed", "mixed"),
    ]

    # Clean, lowercase, underscore-safe slug per encoding.
    encoding_slugs = {
        "ordinal": "ordinal",
        "onehot": "onehot",
        "fullseq": "fullseq",
        "combined": "combined",
        "combined_no_physchem": "no_physchem",
    }

    def _build(enc: str, label: str, caption: str) -> list:
        """Build the LaTeX lines for one encoding's per-class table."""
        enc_group = grouped[grouped["encoding"] == enc]
        lookup = {
            (row["model"], row["condition"]): row
            for _, row in enc_group.iterrows()
        }

        # Per-cell significance (mouse/mixed vs human-only), per model and
        # class, using the same two-sided Wilcoxon signed-rank test and
        # run-identity pairing as wilcoxon.tex.
        cell_sig = {}
        for model in MODELS_ORDERED:
            for metric, _ in class_cols:
                for cond, _ in cond_cols:
                    if cond == "human_only":
                        continue
                    diffs = _perclass_paired_diffs(
                        df, enc, metric, cond, model=model
                    )
                    cell_sig[(model, metric, cond)] = _perclass_sig(diffs)

        # Summary-row significance: pooled across all models, per class column,
        # exactly as the Mean/Median rows in wilcoxon.tex.
        summary_sig = {}
        for metric, _ in class_cols:
            for cond, _ in cond_cols:
                if cond == "human_only":
                    continue
                diffs = _perclass_paired_diffs(df, enc, metric, cond, model=None)
                summary_sig[(metric, cond)] = _perclass_sig(diffs)

        lines = [
            "\\begin{table*}[htb]",
            "  \\centering",
            "  \\small",
            f"  \\caption{{{caption}}}",
            f"  \\label{{{label}}}",
            "  \\resizebox{\\textwidth}{!}{%",
            "  \\begin{tabular}{lrrrrrrrrr}",
            "    \\toprule",
            "     & \\multicolumn{3}{c}{LoF} & \\multicolumn{3}{c}{NnE}"
            " & \\multicolumn{3}{c}{GoF} \\\\",
            "    \\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
            "    Model & human & mouse & mixed & human & mouse & mixed"
            " & human & mouse & mixed \\\\",
            "    \\midrule",
        ]

        for model in MODELS_ORDERED:
            cells = [MODEL_NAMES_SHORT.get(model, model)]
            for metric, _ in class_cols:
                for cond, _ in cond_cols:
                    row = lookup.get((model, cond))
                    if row is None:
                        cells.append("--")
                    elif cond == "human_only":
                        # Human-only is the reference: always plain numeric.
                        cells.append(f"{row[metric]:.2f}")
                    else:
                        cells.append(
                            _format_sig_cell(
                                row[metric], cell_sig[(model, metric, cond)]
                            )
                        )
            lines.append("    " + " & ".join(cells) + " \\\\")

        lines.append("    \\midrule")
        for row_label, agg in [("Mean", "mean"), ("Median", "median")]:
            cells = [row_label]
            for metric, _ in class_cols:
                for cond, _ in cond_cols:
                    vals = [
                        lookup[(m, cond)][metric]
                        for m in MODELS_ORDERED
                        if (m, cond) in lookup
                    ]
                    if not vals:
                        cells.append("--")
                        continue
                    val = (
                        float(np.mean(vals))
                        if agg == "mean"
                        else float(np.median(vals))
                    )
                    if cond == "human_only":
                        cells.append(f"{val:.2f}")
                    else:
                        # Summary rows always show numeric values; only the
                        # bold/italic significance formatting applies (no dash).
                        cells.append(
                            _format_sig_cell(
                                val,
                                summary_sig[(metric, cond)],
                                dash_nonsig=False,
                            )
                        )
            lines.append("    " + " & ".join(cells) + " \\\\")

        lines.extend([
            "    \\bottomrule",
            "  \\end{tabular}%",
            "  }",
            "\\end{table*}",
            "",
        ])
        return lines

    def _caption(enc_name: str) -> str:
        return (
            f"Per-class \\fone{{}} for each model under human-only (human),"
            f" mouse-only (mouse) and mixed (mixed) training with the"
            f" {enc_name} encoding. Classes: LoF = loss-of-function,"
            f" NnE = no-net-effect, GoF = gain-of-function. Values are seed- and"
            f" fold-averaged. Mouse and mixed values are compared with human-only"
            f" using a two-sided Wilcoxon signed-rank test on paired per-run"
            f" differences ($\\alpha=0.05$); significant improvements"
            f" (mouse/mixed $>$ human) are shown in bold, significant"
            f" degradations are italicised, and non-significant differences are"
            f" replaced by a dash (-). The \\emph{{Mean}} and \\emph{{Median}} rows"
            f" always report their numeric values (the dash rule does not apply"
            f" to them) and summarise each class column across all models; their"
            f" significance is assessed per column with a single two-sided"
            f" Wilcoxon signed-rank test on the pooled paired differences over"
            f" all runs (all models, seeds and folds), paired by run identity."
        )

    for enc in ENCODINGS:
        enc_name = ENCODING_NAMES.get(enc, enc)
        slug = encoding_slugs.get(enc, enc)
        label = f"tab:perclass_f1_{slug}"
        lines = _build(enc, label, _caption(enc_name))
        out_name = f"perclass_f1_{slug}.tex"
        with open(output_path / out_name, "w") as f:
            f.write("\n".join(lines))
        print(f"  Wrote {output_path / out_name}")

        # The main-text No-Physchem table keeps the canonical file and label.
        if enc == "combined_no_physchem":
            main_lines = _build(enc, "tab:perclass_f1", _caption("NoPhysChem"))
            with open(output_path / "perclass_f1.tex", "w") as f:
                f.write("\n".join(main_lines))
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
        ("  \\begin{tabular}{l S[table-format=1.3,round-mode=places,round-precision=3]"
         " S[table-format=1.3,round-mode=places,round-precision=3]"
         " S[table-format=+2.1,round-mode=places,round-precision=1]"
         " S[table-format=1.3,round-mode=places,round-precision=3]"
         " S[table-format=+2.1,round-mode=places,round-precision=1]"
         " S[table-format=1.3,round-mode=places,round-precision=3]"
         " S[table-format=+2.1,round-mode=places,round-precision=1]}"),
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

    # Best absolute F1 after removing physicochemical, averaged across all
    # three training conditions (human-only, mouse-only, mixed) so that this
    # macro agrees with the 3-condition mean reported in the ablation table
    # (Tab.~\ref{tab:ablation}).
    grouped_all = df.groupby(["model", "feature_group"])["macro_f1"].mean().reset_index()
    no_phys = grouped_all[grouped_all["feature_group"] == "drop_physicochemical"]
    if not no_phys.empty:
        best_idx = no_phys["macro_f1"].idxmax()
        best = no_phys.loc[best_idx]
        macros["ablBestAbsModel"] = MODEL_NAMES_SHORT.get(best["model"], best["model"])
        macros["ablBestAbsCond"] = "all"
        macros["ablBestAbsF"] = best["macro_f1"]
        full_f1_arr = grouped_all[
            (grouped_all["feature_group"] == "full")
            & (grouped_all["model"] == best["model"])
        ]["macro_f1"].values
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
         " features. $\\Delta$\\% is the relative change. Results are averaged"
         " across all three training conditions (human-only, mouse-only,"
         " mixed).}}"),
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
    # Number of outer-CV seeds in the campaign (the per-run seed encodes the
    # seed index as seed // 1000); reported as \nSeeds in stats.tex.
    n_seeds = int((st_df["seed"] // 1000).nunique()) if "seed" in st_df.columns else 0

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
    append_additional_macros(
        load_dataset_stats(),
        args.output_dir,
        n_seeds=n_seeds,
    )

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

    # Pooled, identity-paired run-level differences for the summary rows
    # (pair human_only and mixed runs by [model, base_seed, fold]).
    print("Computing pooled summary-row paired differences...")
    summary_deltas = compute_summary_row_deltas(st_df)

    print("Generating wilcoxon.tex...")
    wilcoxon_stats = generate_wilcoxon_table(records, args.output_dir, summary_deltas)

    print("Appending Wilcoxon macros to stats.tex...")
    append_wilcoxon_macros(wilcoxon_stats, args.output_dir)

    print("Generating per-class F1 tables (one per encoding)...")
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
    for _slug in ("ordinal", "onehot", "fullseq", "combined", "no_physchem"):
        print(f"  Output: {args.output_dir / f'perclass_f1_{_slug}.tex'}")
    print(f"  Output: {args.output_dir / 'best_delta.tex'}")
    print(f"  Output: {args.output_dir / 'ablation.tex'}")
    print(f"  Output: {args.output_dir / 'reduced_features.tex'}")


if __name__ == "__main__":
    main()