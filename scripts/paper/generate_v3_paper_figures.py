#!/usr/bin/env python3
"""
Generate publication-quality v3 species-transfer figures for the ENaC VEP paper.

Reads completed v3 HPC species-transfer results from
``results/zooimprovement_hpc_v3/species_transfer/`` and produces:

  1. delta_f1_heatmap.pdf            — Per-class ΔF1 heatmap (rows=10 models, cols=4 encodings)
  2. macro_delta_f1_bar.pdf           — Grouped bar chart of macro ΔF1 with 95% CI per encoding
  3. wilcoxon_heatmap.pdf             — Per-class Wilcoxon p-value significance heatmap
  4. per_class_f1_grouped.pdf         — Per-class F1 grouped bar (all models averaged)
  5. per_class_f1_best_model.pdf      — Per-class F1 for best model per encoding
  6. per_class_f1_all_three.pdf       — Per-class F1 for model with ΔF1>0 across all 3 classes
  7. encoding_comparison.pdf          — Per-class encoding-vs-encoding significance heatmap
  8. top_models_bar.pdf               — Top-3 models by macro ΔF1 per PDB/encoding

Usage
-----
    python scripts/paper/generate_v3_paper_figures.py
    python scripts/paper/generate_v3_paper_figures.py --pdb 6WTH
    python scripts/paper/generate_v3_paper_figures.py --encoding combined
    python scripts/paper/generate_v3_paper_figures.py --output-dir paper/figures/v3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Rectangle
from scipy import stats

# ── Paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "zooimprovement_hpc_v3" / "species_transfer"
DEFAULT_FIG_DIR = PROJECT_ROOT / "paper" / "figures" / "v3"

# ── Style ─────────────────────────────────────────────────────────────
sns.set_context("paper", font_scale=1.2)
sns.set_style("whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

# ── Label maps ────────────────────────────────────────────────────────
MODEL_LABELS = {
    "logistic_regression": "LR",
    "svm_rbf": "SVM-RBF",
    "svm_linear": "SVM-Lin",
    "random_forest": "RF",
    "lightgbm": "LightGBM",
    "knn": "KNN",
    "mlp": "MLP",
    "gaussian_nb": "GNB",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
}

MODEL_ORDER = [
    "logistic_regression", "svm_linear", "svm_rbf", "knn",
    "gaussian_nb", "mlp", "random_forest", "lightgbm",
    "xgboost", "catboost",
]

PDB_LABELS = {
    "6BQN": "6BQN (αβγ)",
    "6WTH": "6WTH (αβγ)",
    "6WTH_6BQN": "6WTH+6BQN",
}

from encoding_display import ENCODING_DISPLAY

ENCODING_LABELS = dict(ENCODING_DISPLAY)

ENCODING_ORDER = ["ordinal", "onehot", "fullseq", "combined", "combined_no_physchem"]

# Encodings shown in the per-class F1 "best model" figures. Only the two
# engineered-feature encodings are displayed (Features and NoPhysChem);
# the sequence-based encodings (Ordinal, Onehot, FullSeq) are omitted.
BEST_MODEL_ENCODINGS = ["combined", "combined_no_physchem"]

CLASS_LABELS = ["LoF", "NnE", "GoF"]

CONDITION_LABELS = {"human_only": "Human-only", "mixed": "Mixed"}

# ΔF1 colormap: blue (negative) → white (zero) → red (positive) — color-blind safe
DELTA_CMAP = sns.diverging_palette(250, 15, s=80, l=55, center="light", as_cmap=True)

# Encoding colours (for bar charts) — color-blind friendly (Wong palette)
ENCODING_COLORS = {
    "ordinal": "#0072B2",
    "onehot": "#D55E00",
    "fullseq": "#009E73",
    "combined": "#CC79A7",
    "combined_no_physchem": "#F0E442",
}


# ── Data loading helpers ──────────────────────────────────────────────

def discover_v3_species_dirs(base_dir, pdbs=None, tag="v3_hpc_species_ssp"):
    """Return list of (pdb, dir_path) tuples for per-encoding directories.

    The v3 species-transfer output layout when using the per-encoding
    submit script (``submit_all_v3_max_parallel.sh``) produces::

        {base_dir}/{PDB}/{tag}_{encoding}/

    Where encoding ∈ {ordinal, onehot, fullseq, combined}.

    This function discovers which PDBs have at least one valid encoding
    directory (one containing ``results.csv``) and returns the parent PDB
    directory.  The downstream loading logic scans for encoding subdirs
    and combines them into a single DataFrame.

    Only returns PDBs that have at least one valid encoding subdirectory.
    """
    if pdbs is None:
        pdbs = ["6BQN", "6WTH", "6WTH_6BQN"]
    encodings = ["ordinal", "onehot", "fullseq", "combined"]

    dirs = []
    for pdb in pdbs:
        pdb_dir = Path(base_dir) / pdb
        if not pdb_dir.is_dir():
            print(f"  WARNING: PDB directory {pdb_dir} not found, skipping")
            continue

        # Check at least one encoding subdirectory has valid results.
        has_results = False
        for enc in encodings:
            enc_dir = pdb_dir / f"{tag}_{enc}"
            if enc_dir.is_dir():
                csv_path = enc_dir / "results.csv"
                if csv_path.exists():
                    has_results = True
                else:
                    print(f"  WARNING: {enc_dir} exists but no results.csv found, skipping")
            else:
                print(f"  WARNING: {enc_dir} not found, skipping")

        # Special case: NoPhysChem layout.  These directories use the
        # ``v3_hpc`` tag (not ``v3_hpc_species_ssp``) and a single
        # results.csv per seed-group directory holding all 10 models::
        #     {pdb_dir}/v3_hpc_no_physchem_seeds{start}_{end}/results.csv
        if not has_results:
            for nd in sorted(pdb_dir.glob("v3_hpc_no_physchem_seeds*")):
                if (nd / "results.csv").exists():
                    has_results = True
                    break

        if has_results:
            dirs.append((pdb, pdb_dir))

    return dirs


def discover_v3_species_model_dirs(base_dir, pdbs=None, tag="v3_hpc_species_ssp"):
    """Return list of (pdb, dir_path) tuples for per-(model, encoding) directories.

    The v3 species-transfer output layout when using the per-(model, encoding)
    submit script (``submit_all_v3_medium_parallel.sh``) produces::

        {base_dir}/{PDB}/{tag}_{encoding}_{model}/

    Where encoding ∈ {ordinal, onehot, fullseq, combined} and model is one
    of the 10 model names.

    This function discovers which PDBs have at least one valid per-model
    directory (one containing ``results.csv``) and returns the parent PDB
    directory.  The downstream loading logic scans for per-model subdirs
    and combines them into a single DataFrame grouped by encoding.
    """
    if pdbs is None:
        pdbs = ["6BQN", "6WTH", "6WTH_6BQN"]
    encodings = ["ordinal", "onehot", "fullseq", "combined"]

    dirs = []
    for pdb in pdbs:
        pdb_dir = Path(base_dir) / pdb
        if not pdb_dir.is_dir():
            print(f"  WARNING: PDB directory {pdb_dir} not found, skipping")
            continue

        # Check at least one per-model subdirectory has valid results.
        has_results = False
        for enc in encodings:
            model_dirs = sorted(pdb_dir.glob(f"{tag}_{enc}_*"))
            for md in model_dirs:
                csv_path = md / "results.csv"
                if csv_path.exists():
                    has_results = True
                    break
            if has_results:
                break

        # Special case: NoPhysChem layout (single CSV holds all 10 models,
        # uses the ``v3_hpc`` tag rather than ``v3_hpc_species_ssp``)::
        #     {pdb_dir}/v3_hpc_no_physchem_seeds{start}_{end}/results.csv
        if not has_results:
            for nd in sorted(pdb_dir.glob("v3_hpc_no_physchem_seeds*")):
                if (nd / "results.csv").exists():
                    has_results = True
                    break

        if has_results:
            dirs.append((pdb, pdb_dir))
        else:
            print(f"  WARNING: No {tag}_* model subdirectories with results found under {pdb_dir}, skipping")

    return dirs


def load_v3_species_results(dir_path):
    """Load results.csv from a v3 output dir and parse per-class F1 JSON."""
    results_csv = Path(dir_path) / "results.csv"
    df = pd.read_csv(results_csv) if results_csv.exists() else pd.DataFrame()

    # Parse per_class_f1 JSON strings into float arrays for convenience.
    if not df.empty and "per_class_f1" in df.columns:
        parsed = []
        for val in df["per_class_f1"]:
            try:
                parsed.append(json.loads(val) if isinstance(val, str) else val)
            except (json.JSONDecodeError, TypeError):
                parsed.append([np.nan, np.nan, np.nan])
        df["per_class_f1_array"] = [np.array(p, dtype=float) for p in parsed]
    return df


def load_v3_species_summary(dir_path):
    """Load summary.json from a v3 output dir."""
    p = Path(dir_path) / "summary.json"
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {}


def _load_combined_v3_species_results(pdb_dir, tag="v3_hpc_species_ssp"):
    """Load and concatenate results.csv from per-encoding subdirectories.

    Scans ``{pdb_dir}/{tag}_{encoding}/results.csv`` for each encoding
    and concatenates them into a single DataFrame.  Encodings without a
    valid results.csv are skipped with a warning.

    The combined DataFrame has the same columns as individual results.csv
    files, including an ``encoding`` column that distinguishes rows.
    """
    encodings = ["ordinal", "onehot", "fullseq", "combined"]
    dfs = []
    for enc in encodings:
        enc_dir = pdb_dir / f"{tag}_{enc}"
        csv_path = enc_dir / "results.csv"
        if csv_path.exists():
            df_enc = pd.read_csv(csv_path)
            if not df_enc.empty:
                dfs.append(df_enc)
            print(f"  Loaded {len(df_enc)} rows from {enc_dir.name}")
        else:
            # Fall back to the per-(model, encoding, seed-group) layout::
            #     {pdb_dir}/{tag}_{encoding}_{model}[_seeds{start}_{end}]/results.csv
            # In this dataset the four main encodings are stored in this
            # layout, so the per-encoding loader must handle it too — the
            # PDB may still have been selected here because of the
            # NoPhysChem directories alone.
            model_dir_frames = []
            for md in sorted(pdb_dir.glob(f"{tag}_{enc}_*")):
                md_csv = md / "results.csv"
                if not md_csv.exists():
                    continue
                df_md = pd.read_csv(md_csv)
                if df_md.empty:
                    continue
                df_md["encoding"] = enc
                model_dir_frames.append(df_md)
            if model_dir_frames:
                n_rows = sum(len(f) for f in model_dir_frames)
                dfs.append(pd.concat(model_dir_frames, ignore_index=True))
                print(f"  Loaded {n_rows} rows from {len(model_dir_frames)} "
                      f"per-model dirs for '{enc}'")
            else:
                print(f"  WARNING: {csv_path} not found, skipping encoding '{enc}'")

    # Special case: NoPhysChem.  A single results.csv per seed-group
    # directory contains ALL 10 models (encoding = "combined_no_physchem");
    # concatenate every seed-group directory found.
    np_frames = []
    for nd in sorted(pdb_dir.glob("v3_hpc_no_physchem_seeds*")):
        csv_path = nd / "results.csv"
        if not csv_path.exists():
            print(f"  WARNING: {csv_path} not found, skipping {nd.name}")
            continue
        df_np = pd.read_csv(csv_path)
        if df_np.empty:
            continue
        df_np["encoding"] = "combined_no_physchem"
        np_frames.append(df_np)
        print(f"  Loaded {len(df_np)} rows from {nd.name} (NoPhysChem, all models)")
    if np_frames:
        dfs.append(pd.concat(np_frames, ignore_index=True))

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)

    # Parse per_class_f1 JSON strings into float arrays for convenience.
    if "per_class_f1" in combined.columns:
        parsed = []
        for val in combined["per_class_f1"]:
            try:
                parsed.append(json.loads(val) if isinstance(val, str) else val)
            except (json.JSONDecodeError, TypeError):
                parsed.append([np.nan, np.nan, np.nan])
        combined["per_class_f1_array"] = [np.array(p, dtype=float) for p in parsed]

    return combined


def _load_combined_v3_species_model_results(pdb_dir, tag="v3_hpc_species_ssp"):
    """Load and concatenate results.csv from per-(model, encoding, seed-group) subdirectories.

    Supports two layouts:
    1. Per-(model, encoding) (``submit_all_v3_max_parallel.sh``)::
           {pdb_dir}/{tag}_{encoding}_{model}/results.csv
    2. Per-(model, encoding, seed-group) (``submit_all_v3_medium_parallel.sh``)::
           {pdb_dir}/{tag}_{encoding}_{model}_seeds{start}_{end}/results.csv

    For layout 2, directories are grouped by model name (stripping ``_seeds*``
    suffix) and results from all seed groups are concatenated.
    """
    import re

    encodings = ["ordinal", "onehot", "fullseq", "combined"]
    seeds_pattern = re.compile(r"^(.*?)_seeds\d+_\d+$")

    # Group directories by (encoding, model_name) to aggregate seed groups.
    # Key: (enc, model_name) -> list of DataFrames
    grouped_dfs = {}

    for enc in encodings:
        model_dirs = sorted(pdb_dir.glob(f"{tag}_{enc}_*"))

        for md in model_dirs:
            csv_path = md / "results.csv"
            if not csv_path.exists():
                print(f"  WARNING: {csv_path} not found, skipping {md.name}")
                continue

            df_enc = pd.read_csv(csv_path)
            if df_enc.empty:
                print(f"  WARNING: Empty results.csv in {md.name}, skipping")
                continue

            # Infer model name from directory: strip "{tag}_{enc}_" prefix,
            # then strip any "_seeds{start}_{end}" suffix.
            dir_suffix = md.name[len(tag) + len(enc) + 2:]  # strip "{tag}_{enc}_"
            m = seeds_pattern.match(dir_suffix)
            model_name = m.group(1) if m else dir_suffix

            key = (enc, model_name)
            if key not in grouped_dfs:
                grouped_dfs[key] = []
            grouped_dfs[key].append(df_enc)
            print(f"  Loaded {len(df_enc)} rows from {md.name} (model={model_name})")

    # Concatenate within each (encoding, model) group, then across all groups.
    all_frames = []
    for (enc, model_name), frames in sorted(grouped_dfs.items()):
        combined_model = pd.concat(frames, ignore_index=True)
        combined_model["encoding"] = enc
        all_frames.append(combined_model)

    # Special case: NoPhysChem.  A single results.csv per seed-group directory
    # contains ALL 10 models (encoding = "combined_no_physchem"); the directory
    # uses the ``v3_hpc`` tag rather than ``v3_hpc_species_ssp``.
    for nd in sorted(pdb_dir.glob("v3_hpc_no_physchem_seeds*")):
        csv_path = nd / "results.csv"
        if not csv_path.exists():
            print(f"  WARNING: {csv_path} not found, skipping {nd.name}")
            continue
        df_np = pd.read_csv(csv_path)
        if df_np.empty:
            continue
        df_np["encoding"] = "combined_no_physchem"
        all_frames.append(df_np)
        print(f"  Loaded {len(df_np)} rows from {nd.name} (NoPhysChem, all models)")

    if not all_frames:
        return pd.DataFrame()

    combined = pd.concat(all_frames, ignore_index=True)

    # Parse per_class_f1 JSON strings into float arrays for convenience.
    if "per_class_f1" in combined.columns:
        parsed = []
        for val in combined["per_class_f1"]:
            try:
                parsed.append(json.loads(val) if isinstance(val, str) else val)
            except (json.JSONDecodeError, TypeError):
                parsed.append([np.nan, np.nan, np.nan])
        combined["per_class_f1_array"] = [np.array(p, dtype=float) for p in parsed]

    return combined


# ── Figure helpers ────────────────────────────────────────────────────

def _parse_per_class_f1(series):
    """Parse a Series of per_class_f1 JSON strings into a (n_rows, 3) array."""
    parsed = []
    for val in series:
        try:
            parsed.append(json.loads(val) if isinstance(val, str) else val)
        except (json.JSONDecodeError, TypeError):
            parsed.append([np.nan, np.nan, np.nan])
    return np.array(parsed, dtype=float)


def _wilcoxon_stars(p):
    """Return significance stars for a p-value."""
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""


def _save_fig(fig, output_dir, name, save_png=True):
    """Save a figure as PDF (and optionally PNG)."""
    fig.savefig(output_dir / f"{name}.pdf")
    if save_png:
        fig.savefig(output_dir / f"{name}.png", dpi=300)
        print(f"  → Saved {output_dir / name}.{{pdf,png}}")
    else:
        print(f"  → Saved {output_dir / name}.pdf")


def _draw_significance_bracket(ax, x1, x2, y_top, stars, bracket_height=0.015, fontsize=7, color="black"):
    """Draw a significance bracket with stars between two bar positions.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to draw on.
    x1, x2 : float
        The x-positions of the two bars being compared.
    y_top : float
        The y-coordinate of the top of the bracket (usually max bar height).
    stars : str
        Significance stars string (``*``, ``**``, ``***``, or ``ns``).
    bracket_height : float
        Vertical height of the bracket ends.
    fontsize : int
        Font size for the stars annotation.
    color : str
        Line and text color.
    """
    ax.plot([x1, x1, x2, x2],
            [y_top, y_top + bracket_height, y_top + bracket_height, y_top],
            lw=0.8, color=color)
    ax.text((x1 + x2) / 2, y_top + bracket_height + 0.005, stars,
            ha="center", va="bottom", fontsize=fontsize, color=color)


def _fisher_combine_pvalues(p_values):
    """Combine independent p-values using Fisher's method.

    Returns the combined p-value, or NaN if no valid p-values are provided.
    """
    valid = [p for p in p_values if not np.isnan(p) and 0 < p <= 1]
    if len(valid) == 0:
        return float("nan")
    # -2 * sum(log(p)) ~ chi2(2k)
    fisher_stat = -2.0 * np.sum(np.log(valid))
    combined_p = 1.0 - stats.chi2.cdf(fisher_stat, 2 * len(valid))
    return float(combined_p)


def _compute_wilcoxon(df, encoding_filter=None):
    """Compute per-class paired Wilcoxon p-values for (mixed - human_only).

    Returns a dict ``{(model, encoding): [p_lof, p_nne, p_gof]}``.
    """
    sub = df.copy()
    if encoding_filter:
        sub = sub[sub["encoding"] == encoding_filter]

    results = {}
    for (model, enc), grp in sub.groupby(["model", "encoding"]):
        human = grp[grp["condition"] == "human_only"].sort_values(["seed", "fold"])
        mixed = grp[grp["condition"] == "mixed"].sort_values(["seed", "fold"])
        if len(human) != len(mixed) or len(human) == 0:
            continue
        h_pc = _parse_per_class_f1(human["per_class_f1"])
        m_pc = _parse_per_class_f1(mixed["per_class_f1"])
        delta = m_pc - h_pc
        p_vals = []
        for k in range(3):
            if np.allclose(delta[:, k], 0):
                p_vals.append(float("nan"))
            else:
                try:
                    _, p = stats.wilcoxon(delta[:, k], zero_method="wilcox", alternative="two-sided")
                    p_vals.append(float(p))
                except (ValueError, ZeroDivisionError):
                    p_vals.append(float("nan"))
        results[(model, enc)] = p_vals
    return results


# ── Figure 1: ΔF1 heatmap (encoding dimension) ────────────────────────

def _fig_delta_f1_heatmap(all_data, output_dir):
    """Per-class ΔF1 heatmap with rows = 10 models, cols = 4 encodings."""
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]
    n_rows = len(MODEL_ORDER)
    n_cols = len(ENCODING_ORDER)

    # ── Pass 1: compute the per-PDB matrices (no plotting yet) ──
    panel_data = []  # list of (pdb, delta_mean, delta_std, p_vals) or (pdb, None, None, None)
    for pdb in pdbs_order:
        if pdb not in all_data:
            panel_data.append((pdb, None, None, None))
            continue

        df = all_data[pdb]["results_df"]
        wilcoxon_p = _compute_wilcoxon(df)

        delta_mean = np.full((n_rows, n_cols), np.nan)
        delta_std = np.full((n_rows, n_cols), np.nan)
        p_vals = np.full((n_rows, n_cols), np.nan)

        for mi, model in enumerate(MODEL_ORDER):
            for ci, enc in enumerate(ENCODING_ORDER):
                key = (model, enc)
                if key not in wilcoxon_p:
                    continue
                sub = df[(df["model"] == model) & (df["encoding"] == enc)]
                human = sub[sub["condition"] == "human_only"]["macro_f1"]
                mixed = sub[sub["condition"] == "mixed"]["macro_f1"]
                if len(human) > 0 and len(mixed) > 0:
                    deltas = mixed.values - human.values
                    delta_mean[mi, ci] = deltas.mean()
                    delta_std[mi, ci] = deltas.std(ddof=1) if len(deltas) > 1 else 0.0
                    p_vals[mi, ci] = wilcoxon_p[key][0]  # macro-level p ≈ mean of per-class

        panel_data.append((pdb, delta_mean, delta_std, p_vals))

    # ── Single global symmetric vmax across ALL PDB panels ──
    # Computed from the full data range so that a given ΔF1 maps to the same
    # colour in every panel (cross-panel comparison is valid).
    global_vmax = 0.0
    for _, delta_mean, _, _ in panel_data:
        if delta_mean is None:
            continue
        finite = delta_mean[np.isfinite(delta_mean)]
        if finite.size:
            global_vmax = max(global_vmax, float(np.max(np.abs(finite))))
    global_vmax = max(global_vmax, 0.05)

    fig, axes = plt.subplots(
        1, len(pdbs_order),
        figsize=(6 * len(pdbs_order), 5),
        squeeze=False,
    )

    im = None
    for pi, (pdb, delta_mean, delta_std, p_vals) in enumerate(panel_data):
        ax = axes[0][pi]
        if delta_mean is None:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"{PDB_LABELS.get(pdb, pdb)}")
            continue

        # Shared vmin/vmax across every panel.
        im = ax.imshow(delta_mean, cmap=DELTA_CMAP, vmin=-global_vmax, vmax=global_vmax,
                       aspect="auto", interpolation="nearest")

        # Annotate cells
        for mi in range(n_rows):
            for ci2 in range(n_cols):
                val = delta_mean[mi, ci2]
                stdv = delta_std[mi, ci2]
                pv = p_vals[mi, ci2]
                if np.isnan(val):
                    continue
                stars = _wilcoxon_stars(pv)
                txt = f"{val:.2f}±{stdv:.2f}"
                if stars:
                    txt += f"\n{stars}"
                color = "black" if abs(val) < global_vmax * 0.6 else "white"
                ax.text(ci2, mi, txt, ha="center", va="center",
                        fontsize=5.5, color=color)

        ax.set_xticks(range(n_cols))
        ax.set_xticklabels([ENCODING_LABELS.get(e, e) for e in ENCODING_ORDER], fontsize=8)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in MODEL_ORDER], fontsize=8)
        ax.set_title(f"{PDB_LABELS.get(pdb, pdb)}", fontsize=10)

    # ── ONE shared colorbar for the whole figure ──
    if im is not None:
        cbar = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.046, pad=0.04)
        cbar.set_label("Δ Macro F1 (Mixed − Human-only)", fontsize=8)

    fig.suptitle("Per-Encoding Δ Macro F1 (Mixed − Human-only)", fontsize=12, y=1.02)
    fig.tight_layout()
    _save_fig(fig, output_dir, "delta_f1_heatmap")
    plt.close(fig)


# ── Figure 2: Macro ΔF1 bar chart per encoding ────────────────────────

def _fig_macro_delta_f1_bar(all_data, output_dir):
    """Grouped bar chart of macro ΔF1 per encoding with 95% CI."""
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]

    for pdb in pdbs_order:
        if pdb not in all_data:
            continue
        fig, ax = plt.subplots(figsize=(12, 5))
        df = all_data[pdb]["results_df"]

        x = np.arange(len(MODEL_ORDER))
        width = 0.2

        for ei, enc in enumerate(ENCODING_ORDER):
            means = []
            cis = []
            for model in MODEL_ORDER:
                sub = df[(df["model"] == model) & (df["encoding"] == enc)]
                human = sub[sub["condition"] == "human_only"]["macro_f1"]
                mixed = sub[sub["condition"] == "mixed"]["macro_f1"]
                if len(human) > 0 and len(mixed) > 0:
                    deltas = mixed.values - human.values
                    mean_d = deltas.mean()
                    n = len(deltas)
                    sem = deltas.std(ddof=1) / np.sqrt(n) if n > 1 else 0
                    ci = sem * stats.t.ppf(0.975, n - 1) if n > 1 else 0
                    means.append(mean_d)
                    cis.append(ci)
                else:
                    means.append(0)
                    cis.append(0)

            offset = (ei - 1.5) * width
            ax.bar(x + offset, means, width, yerr=cis,
                   label=ENCODING_LABELS.get(enc, enc),
                   color=ENCODING_COLORS.get(enc, "#999999"),
                   capsize=3, error_kw={"linewidth": 1})

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in MODEL_ORDER],
                           rotation=45, ha="right", fontsize=9)
        ax.set_ylabel("Δ Macro F1 (Mixed − Human-only)")
        ax.set_title(f"Macro ΔF1 per Encoding — {PDB_LABELS.get(pdb, pdb)}", fontsize=11)
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        _save_fig(fig, output_dir, f"macro_delta_f1_bar_{pdb}")
        plt.close(fig)


# ── Figure 3: Wilcoxon heatmap ────────────────────────────────────────

def _fig_wilcoxon_heatmap(all_data, output_dir):
    """Per-class Wilcoxon p-value heatmap per encoding."""
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]

    for pdb in pdbs_order:
        if pdb not in all_data:
            continue
        df = all_data[pdb]["results_df"]
        wilcoxon_p = _compute_wilcoxon(df)

        n_rows = len(MODEL_ORDER)
        n_cols = len(ENCODING_ORDER)

        # ── Pass 1: compute the per-class matrices (no plotting yet) ──
        class_matrices = []  # list of (neg_log_p, raw_p) per class
        for ci, cls in enumerate(CLASS_LABELS):
            neg_log_p = np.full((n_rows, n_cols), np.nan)
            raw_p = np.full((n_rows, n_cols), np.nan)

            for mi, model in enumerate(MODEL_ORDER):
                for ei, enc in enumerate(ENCODING_ORDER):
                    key = (model, enc)
                    if key in wilcoxon_p and ci < len(wilcoxon_p[key]):
                        pv = wilcoxon_p[key][ci]
                        raw_p[mi, ei] = pv
                        neg_log_p[mi, ei] = -np.log10(np.clip(pv, 1e-15, None))

            class_matrices.append((neg_log_p, raw_p))

        # ── Single global vmax across ALL class panels ──
        # Computed from the full data range so that a given −log₁₀(p) maps to
        # the same colour in every panel (cross-panel comparison is valid).
        global_vmax_p = 0.0
        for neg_log_p, _ in class_matrices:
            finite = neg_log_p[np.isfinite(neg_log_p)]
            if finite.size:
                global_vmax_p = max(global_vmax_p, float(np.max(finite)))
        global_vmax_p = max(global_vmax_p, 1.5)

        cmap_p = sns.light_palette("navy", as_cmap=True, reverse=False)

        fig, axes = plt.subplots(
            1, len(CLASS_LABELS),
            figsize=(5 * len(CLASS_LABELS), 5),
            squeeze=False,
        )

        im = None
        for ci, cls in enumerate(CLASS_LABELS):
            ax = axes[0][ci]
            neg_log_p, raw_p = class_matrices[ci]

            # Shared vmin/vmax across every panel.
            im = ax.imshow(neg_log_p, cmap=cmap_p, vmin=0, vmax=global_vmax_p,
                           aspect="auto", interpolation="nearest")

            for mi in range(n_rows):
                for ei in range(n_cols):
                    pv = raw_p[mi, ei]
                    if np.isnan(pv):
                        continue
                    stars = _wilcoxon_stars(pv)
                    txt = f"p={pv:.3f}"
                    if stars:
                        txt += f"\n{stars}"
                    color = "white" if neg_log_p[mi, ei] > global_vmax_p * 0.6 else "black"
                    ax.text(ei, mi, txt, ha="center", va="center",
                            fontsize=6, color=color)

            ax.set_xticks(range(n_cols))
            ax.set_xticklabels([ENCODING_LABELS.get(e, e) for e in ENCODING_ORDER], fontsize=8)
            ax.set_yticks(range(n_rows))
            ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in MODEL_ORDER], fontsize=8)
            ax.set_title(f"{cls} — Wilcoxon p", fontsize=10)

        # ── ONE shared colorbar for the whole figure ──
        cbar = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.046, pad=0.04)
        cbar.set_label("−log₁₀(p)", fontsize=8)

        fig.suptitle(f"Wilcoxon Signed-Rank Test — {PDB_LABELS.get(pdb, pdb)}", fontsize=12, y=1.02)
        fig.tight_layout()
        _save_fig(fig, output_dir, f"wilcoxon_heatmap_{pdb}")
        plt.close(fig)


# ── Baseline helpers (random guess & majority class vote) ─────────────
# Class proportions from the curated dataset (paper.tex "Reference
# Classifiers"): p_LoF = 0.163, p_NnE = 0.454, p_GoF = 0.382.
# The majority class is NnE.
CLASS_PROPORTIONS = np.array([0.163, 0.454, 0.382])
MAJORITY_CLASS_IDX = 1  # NnE


def _baseline_f1_values():
    """Return per-class (random_guess_f1, majority_vote_f1) arrays.

    Random guess: a uniform random classifier predicts each class with
    probability 1/3, so per-class F1 = 2·p_i·(1/3)/(p_i + 1/3).

    Majority class vote: a classifier that always predicts the majority
    class achieves F1 = 2·p_maj/(p_maj + 1) on the majority class and
    0 on the other classes.
    """
    p = CLASS_PROPORTIONS
    random_f1 = 2.0 * p * (1.0 / 3.0) / (p + 1.0 / 3.0)
    majority_f1 = np.zeros_like(p)
    p_maj = p[MAJORITY_CLASS_IDX]
    majority_f1[MAJORITY_CLASS_IDX] = 2.0 * p_maj / (p_maj + 1.0)
    return random_f1, majority_f1


def _draw_per_class_baselines(ax, x, width):
    """Draw per-class random-guess and majority-vote F1 baseline lines.

    One line segment per class, spanning the class's bar group, so each
    baseline is visually associated with the class it belongs to.
    """
    random_f1, majority_f1 = _baseline_f1_values()
    for k in range(len(CLASS_LABELS)):
        x1 = x[k] - width
        x2 = x[k] + width
        ax.hlines(random_f1[k], x1, x2, colors="#2ca02c", linestyles="--",
                  linewidth=1.2, zorder=1,
                  label="Random guess" if k == 0 else None)
        ax.hlines(majority_f1[k], x1, x2, colors="#d62728", linestyles=":",
                  linewidth=1.2, zorder=1,
                  label="Majority vote" if k == 0 else None)


# ── Figure 4: Per-class F1 grouped bar with significance annotations ──

def _fig_per_class_f1_grouped(all_data, output_dir):
    """Grouped bar chart of per-class F1 for V4 vs V5, one panel per encoding.

    Adds paired Wilcoxon significance brackets between V4 and V5 bars.
    P-values are computed from a single paired Wilcoxon on all
    ``(model, seed, fold)`` pairs within the encoding — directly testing
    the overall effect shown by the bars.  Mean ΔF1 is shown alongside
    the significance stars so the effect size is visible.
    """
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]

    for pdb in pdbs_order:
        if pdb not in all_data:
            continue
        df = all_data[pdb]["results_df"]

        fig, axes = plt.subplots(1, len(ENCODING_ORDER),
                                 figsize=(5 * len(ENCODING_ORDER), 4.8), squeeze=False)

        for ei, enc in enumerate(ENCODING_ORDER):
            ax = axes[0][ei]
            sub = df[df["encoding"] == enc]
            if sub.empty:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(ENCODING_LABELS.get(enc, enc))
                continue

            human = sub[sub["condition"] == "human_only"]
            mixed = sub[sub["condition"] == "mixed"]

            f1_human = _parse_per_class_f1(human["per_class_f1"])
            f1_mixed = _parse_per_class_f1(mixed["per_class_f1"])

            x = np.arange(len(CLASS_LABELS))
            width = 0.3

            human_mean = np.nanmean(f1_human, axis=0) if len(f1_human) > 0 else np.zeros(3)
            human_std = np.nanstd(f1_human, axis=0, ddof=1) if len(f1_human) > 1 else np.zeros(3)
            mixed_mean = np.nanmean(f1_mixed, axis=0) if len(f1_mixed) > 0 else np.zeros(3)
            mixed_std = np.nanstd(f1_mixed, axis=0, ddof=1) if len(f1_mixed) > 1 else np.zeros(3)

            # ── Compute per-class Wilcoxon p-values (mixed vs human-only) ──
            # Pool ALL (model, seed, fold) pairs within the encoding and
            # run a single paired Wilcoxon per class.  This tests exactly
            # the same data shown in the bars and avoids Fisher's method
            # (which assumed independence across models).
            sub_sorted = sub.sort_values(["model", "seed", "fold"])
            human_s = sub_sorted[sub_sorted["condition"] == "human_only"]
            mixed_s = sub_sorted[sub_sorted["condition"] == "mixed"]

            f1_human_s = _parse_per_class_f1(human_s["per_class_f1"])
            f1_mixed_s = _parse_per_class_f1(mixed_s["per_class_f1"])

            p_per_class = [float("nan")] * 3
            delta_mean_class = [float("nan")] * 3
            for k in range(3):
                delta_k = f1_mixed_s[:, k] - f1_human_s[:, k]
                valid = delta_k[~np.isnan(delta_k)]
                if len(valid) < 2:
                    continue
                delta_mean_class[k] = float(np.nanmean(valid))
                if np.allclose(valid, 0):
                    continue
                try:
                    _, p = stats.wilcoxon(valid, zero_method="wilcox",
                                          alternative="two-sided")
                    p_per_class[k] = float(p)
                except (ValueError, ZeroDivisionError):
                    pass

            # ── Draw bars ──
            ax.bar(x - width / 2, human_mean, width, yerr=human_std,
                   label="Human-only", color="#4c72b0", capsize=3)
            ax.bar(x + width / 2, mixed_mean, width, yerr=mixed_std,
                   label="Mixed", color="#dd8452", capsize=3)

            # ── Baseline reference lines (random guess, majority vote) ──
            _draw_per_class_baselines(ax, x, width)

            # ── Draw significance brackets ──
            max_top = max(np.nanmax(human_mean + human_std),
                          np.nanmax(mixed_mean + mixed_std), 0.05)
            bracket_positions = []
            for k in range(3):
                pv = p_per_class[k]
                if np.isnan(pv):
                    continue
                stars = _wilcoxon_stars(pv)
                if not stars:
                    continue
                x1 = x[k] - width / 2 + 0.02
                x2 = x[k] + width / 2 - 0.02
                bracket_y = max_top + 0.02 + 0.035 * len(bracket_positions)
                _draw_significance_bracket(ax, x1, x2, bracket_y, stars,
                                           bracket_height=0.012, fontsize=8)
                # Show mean ΔF1 value below the stars
                delta_val = delta_mean_class[k]
                if not np.isnan(delta_val):
                    ax.text(x[k], bracket_y - 0.008, f"Δ={delta_val:+.3f}",
                            ha="center", va="top", fontsize=6, color="gray",
                            style="italic")
                bracket_positions.append(k)

            ax.set_xticks(x)
            ax.set_xticklabels(CLASS_LABELS, fontsize=9)
            ax.set_ylabel("F1 Score")
            ax.set_title(ENCODING_LABELS.get(enc, enc), fontsize=10)
            # Legend below the subplot
            ax.legend(fontsize=8, loc="upper center",
                      bbox_to_anchor=(0.5, -0.08), ncol=2)
            # Y-axis: fixed 0-1.15 range across all per-class F1 variants
            # so the three sub-figures are visually comparable.
            ax.set_ylim(0, 1.15)

        fig.suptitle(
            f"Per-Class F1 (All Models) — {PDB_LABELS.get(pdb, pdb)}\n"
            "Brackets: mixed vs human-only paired Wilcoxon  (*p<0.05, **p<0.01, ***p<0.001)",
            fontsize=10, y=1.02)
        fig.tight_layout(rect=[0, 0, 1, 0.93])  # Leave room for suptitle
        _save_fig(fig, output_dir, f"per_class_f1_grouped_{pdb}")
        _save_fig(fig, output_dir, f"per_class_f1_grouped_{pdb}")
        plt.close(fig)


# ── Figure 5a: Per-class F1 grouped — best model per encoding ─────────

def _best_model_per_encoding(df):
    """Return dict {encoding: best_model_name} based on macro ΔF1 (mixed - human_only)."""
    best = {}
    for enc in ENCODING_ORDER:
        sub = df[df["encoding"] == enc]
        model_deltas = {}
        for model in MODEL_ORDER:
            human = sub[(sub["model"] == model) & (sub["condition"] == "human_only")]["macro_f1"]
            mixed = sub[(sub["model"] == model) & (sub["condition"] == "mixed")]["macro_f1"]
            if len(human) > 0 and len(mixed) > 0:
                delta = mixed.mean() - human.mean()
                model_deltas[model] = delta
        if model_deltas:
            best[enc] = max(model_deltas, key=model_deltas.get)
    return best


def _model_improves_all_classes(df, encoding):
    """Return the first model where mixed > human_only for ALL 3 classes, or None."""
    sub = df[df["encoding"] == encoding]
    candidates = []
    for model in MODEL_ORDER:
        human = sub[(sub["model"] == model) & (sub["condition"] == "human_only")]
        mixed = sub[(sub["model"] == model) & (sub["condition"] == "mixed")]
        if len(human) == 0 or len(mixed) == 0:
            continue
        h_pc = _parse_per_class_f1(human["per_class_f1"])
        m_pc = _parse_per_class_f1(mixed["per_class_f1"])
        delta = np.nanmean(m_pc - h_pc, axis=0)
        if np.all(delta > 0) and not np.any(np.isnan(delta)):
            # Prioritise by macro ΔF1
            macro_delta = mixed["macro_f1"].mean() - human["macro_f1"].mean()
            candidates.append((macro_delta, model))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    return None


def _fig_per_class_f1_grouped_best_model(all_data, output_dir):
    """Per-class F1 grouped bar for the best model per encoding.

    The best model is selected as the one with the highest macro ΔF1
    (mixed - human_only) within each encoding.
    """
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]

    for pdb in pdbs_order:
        if pdb not in all_data:
            continue
        df = all_data[pdb]["results_df"]
        best_models = _best_model_per_encoding(df)

        fig, axes = plt.subplots(len(BEST_MODEL_ENCODINGS), 1,
                                 figsize=(6, 6), squeeze=False)

        for ei, enc in enumerate(BEST_MODEL_ENCODINGS):
            ax = axes[ei][0]
            model = best_models.get(enc)
            if model is None:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(ENCODING_LABELS.get(enc, enc))
                continue

            sub = df[(df["encoding"] == enc) & (df["model"] == model)]
            human = sub[sub["condition"] == "human_only"]
            mixed = sub[sub["condition"] == "mixed"]

            f1_human = _parse_per_class_f1(human["per_class_f1"])
            f1_mixed = _parse_per_class_f1(mixed["per_class_f1"])

            x = np.arange(len(CLASS_LABELS))
            width = 0.3

            human_mean = np.nanmean(f1_human, axis=0)
            human_std = np.nanstd(f1_human, axis=0, ddof=1) if len(f1_human) > 1 else np.zeros(3)
            mixed_mean = np.nanmean(f1_mixed, axis=0)
            mixed_std = np.nanstd(f1_mixed, axis=0, ddof=1) if len(f1_mixed) > 1 else np.zeros(3)

            # Pooled paired Wilcoxon for this single model
            sub_sorted = sub.sort_values(["seed", "fold"])
            hum_s = sub_sorted[sub_sorted["condition"] == "human_only"]
            mix_s = sub_sorted[sub_sorted["condition"] == "mixed"]

            f1_h = _parse_per_class_f1(hum_s["per_class_f1"])
            f1_m = _parse_per_class_f1(mix_s["per_class_f1"])

            p_per_class = [float("nan")] * 3
            delta_mean_class = [float("nan")] * 3
            for k in range(3):
                dk = f1_m[:, k] - f1_h[:, k]
                valid = dk[~np.isnan(dk)]
                if len(valid) >= 2 and not np.allclose(valid, 0):
                    _, p = stats.wilcoxon(valid, zero_method="wilcox", alternative="two-sided")
                    p_per_class[k] = float(p)
                    delta_mean_class[k] = float(np.nanmean(valid))

            ax.bar(x - width / 2, human_mean, width, yerr=human_std,
                   label="Human-only", color="#4c72b0", capsize=3)
            ax.bar(x + width / 2, mixed_mean, width, yerr=mixed_std,
                   label="Mixed", color="#dd8452", capsize=3)

            # Baseline reference lines (random guess, majority vote)
            _draw_per_class_baselines(ax, x, width)

            # Significance brackets
            max_top = max(np.nanmax(human_mean + human_std),
                          np.nanmax(mixed_mean + mixed_std), 0.05)
            brackets = []
            for k in range(3):
                if np.isnan(p_per_class[k]):
                    continue
                stars = _wilcoxon_stars(p_per_class[k])
                if not stars:
                    continue
                bx = x[k]
                by = max_top + 0.02 + 0.035 * len(brackets)
                _draw_significance_bracket(ax, bx - width / 2 + 0.02,
                                           bx + width / 2 - 0.02, by, stars,
                                           bracket_height=0.012, fontsize=8)
                dv = delta_mean_class[k]
                if not np.isnan(dv):
                    ax.text(bx, by - 0.008, f"Δ={dv:+.3f}",
                            ha="center", va="top", fontsize=6, color="gray", style="italic")
                brackets.append(k)

            ax.set_xticks(x)
            ax.set_xticklabels(CLASS_LABELS, fontsize=9)
            ax.set_ylabel("F1 Score")
            # Macro F1 of the best model (mixed/V5 condition — the condition
            # that defines "best" via the highest macro ΔF1).
            best_macro_f1 = mixed["macro_f1"].mean() if len(mixed) > 0 else float("nan")
            ax.set_title(
                f"{ENCODING_LABELS.get(enc, enc)}\n"
                f"best: {MODEL_LABELS.get(model, model)} "
                f"(macro F1 = {best_macro_f1:.2f})",
                fontsize=9)
            # Legend inside each subplot (vertical stacking leaves no room below)
            ax.legend(fontsize=7, loc="upper right", framealpha=0.9)
            ax.set_ylim(0, 1.15)

        fig.suptitle(
            f"Per-Class F1 (Best Model per Encoding) — {PDB_LABELS.get(pdb, pdb)}\n"
            "Best = highest macro ΔF1 (mixed − human-only)",
            fontsize=10, y=0.995)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        fig.subplots_adjust(hspace=0.55)
        _save_fig(fig, output_dir, f"per_class_f1_best_model_{pdb}")
        plt.close(fig)


# ── Figure 5b: Per-class F1 grouped — model improving all 3 classes ──

def _fig_per_class_f1_grouped_all_three(all_data, output_dir):
    """Per-class F1 grouped bar for a model where mixed > human_only for ALL 3 classes.

    If multiple models qualify, the one with the highest macro ΔF1 is shown.
    If no model qualifies for an encoding, the best overall model is shown
    with a note ``(best available)``.
    """
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]

    for pdb in pdbs_order:
        if pdb not in all_data:
            continue
        df = all_data[pdb]["results_df"]
        best_models = _best_model_per_encoding(df)

        fig, axes = plt.subplots(1, len(ENCODING_ORDER),
                                 figsize=(5 * len(ENCODING_ORDER), 4.5), squeeze=False)

        for ei, enc in enumerate(ENCODING_ORDER):
            ax = axes[0][ei]
            model = _model_improves_all_classes(df, enc)
            subtitle = ""
            if model is None:
                # Fall back to best overall model
                model = best_models.get(enc)
                if model is None:
                    ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                    ax.set_title(ENCODING_LABELS.get(enc, enc))
                    continue
                subtitle = "(best available)"

            sub = df[(df["encoding"] == enc) & (df["model"] == model)]
            human = sub[sub["condition"] == "human_only"]
            mixed = sub[sub["condition"] == "mixed"]

            f1_human = _parse_per_class_f1(human["per_class_f1"])
            f1_mixed = _parse_per_class_f1(mixed["per_class_f1"])

            x = np.arange(len(CLASS_LABELS))
            width = 0.3

            human_mean = np.nanmean(f1_human, axis=0)
            human_std = np.nanstd(f1_human, axis=0, ddof=1) if len(f1_human) > 1 else np.zeros(3)
            mixed_mean = np.nanmean(f1_mixed, axis=0)
            mixed_std = np.nanstd(f1_mixed, axis=0, ddof=1) if len(f1_mixed) > 1 else np.zeros(3)

            # Pooled paired Wilcoxon
            sub_sorted = sub.sort_values(["seed", "fold"])
            hum_s = sub_sorted[sub_sorted["condition"] == "human_only"]
            mix_s = sub_sorted[sub_sorted["condition"] == "mixed"]
            f1_h = _parse_per_class_f1(hum_s["per_class_f1"])
            f1_m = _parse_per_class_f1(mix_s["per_class_f1"])

            p_per_class = [float("nan")] * 3
            delta_mean_class = [float("nan")] * 3
            for k in range(3):
                dk = f1_m[:, k] - f1_h[:, k]
                valid = dk[~np.isnan(dk)]
                if len(valid) >= 2 and not np.allclose(valid, 0):
                    _, p = stats.wilcoxon(valid, zero_method="wilcox", alternative="two-sided")
                    p_per_class[k] = float(p)
                    delta_mean_class[k] = float(np.nanmean(valid))

            ax.bar(x - width / 2, human_mean, width, yerr=human_std,
                   label="Human-only", color="#4c72b0", capsize=3)
            ax.bar(x + width / 2, mixed_mean, width, yerr=mixed_std,
                   label="Mixed", color="#dd8452", capsize=3)

            # Baseline reference lines (random guess, majority vote)
            _draw_per_class_baselines(ax, x, width)

            max_top = max(np.nanmax(human_mean + human_std),
                          np.nanmax(mixed_mean + mixed_std), 0.05)
            brackets = []
            for k in range(3):
                if np.isnan(p_per_class[k]):
                    continue
                stars = _wilcoxon_stars(p_per_class[k])
                if not stars:
                    continue
                bx = x[k]
                by = max_top + 0.02 + 0.035 * len(brackets)
                _draw_significance_bracket(ax, bx - width / 2 + 0.02,
                                           bx + width / 2 - 0.02, by, stars,
                                           bracket_height=0.012, fontsize=8)
                dv = delta_mean_class[k]
                if not np.isnan(dv):
                    ax.text(bx, by - 0.008, f"Δ={dv:+.3f}",
                            ha="center", va="top", fontsize=6, color="gray", style="italic")
                brackets.append(k)

            ax.set_xticks(x)
            ax.set_xticklabels(CLASS_LABELS, fontsize=9)
            ax.set_ylabel("F1 Score")
            ax.set_title(f"{ENCODING_LABELS.get(enc, enc)}\n{model}: {subtitle}" if subtitle
                         else f"{ENCODING_LABELS.get(enc, enc)}\n{MODEL_LABELS.get(model, model)}",
                         fontsize=9)
            ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
            ax.set_ylim(0, 1.15)

        fig.suptitle(
            f"Per-Class F1 (All-3-Classes Model) — {PDB_LABELS.get(pdb, pdb)}\n"
            "Model with ΔF1 > 0 for LoF, NnE & GoF simultaneously",
            fontsize=10, y=1.02)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        _save_fig(fig, output_dir, f"per_class_f1_all_three_{pdb}")
        plt.close(fig)


# ── Figure 6: Encoding comparison significance heatmap ────────────────

def _fig_encoding_comparison(all_data, output_dir):
    """Per-class encoding-vs-encoding Wilcoxon significance matrix.

    For each functional class (LoF, NnE, GoF), produces an
    ``n_enc × n_enc`` heatmap (``n_enc = len(ENCODING_ORDER)``) of
    pairwise encoding comparisons using paired Wilcoxon signed-rank
    tests.

    Runs are paired on ``(model, fold, condition)`` plus the ordinal
    position of the outer-CV seed within each ``(model, encoding,
    condition)`` group.  The raw seed values are deliberately *not* used
    as a pairing key because the No-PhysChem encoding was run with an
    independently generated seed set whose values do not overlap the
    other four encodings; pairing on the raw seed would leave every
    No-PhysChem comparison blank.

    The lower triangle shows the mean ΔF1 (row - column encoding).
    The upper triangle shows significance stars only (no colour fill).
    The diagonal is a neutral grey band with no label.
    """
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]
    n_enc = len(ENCODING_ORDER)
    n_pairs = n_enc * (n_enc - 1) // 2

    for pdb in pdbs_order:
        if pdb not in all_data:
            continue
        df = all_data[pdb]["results_df"].copy()

        # No-PhysChem was run with an independently generated set of outer-CV
        # seeds, so its raw ``seed`` values do not overlap those of the other
        # four encodings.  Pair runs by the ordinal position of the seed
        # within each (model, encoding, condition) group instead, so that
        # every encoding (including No-PhysChem) participates in the matrix.
        df["seed_idx"] = (
            df.groupby(["model", "encoding", "condition"])["seed"]
            .rank(method="first")
            .astype(int)
            - 1
        )

        # ── Pass 1: compute the per-class matrices (no plotting yet) ──
        class_matrices = []  # list of (delta_mean, p_val_mat) per class
        for ci, cls_label in enumerate(CLASS_LABELS):
            # Build the n_enc × n_enc matrix: (row_enc_idx, col_enc_idx)
            delta_mean = np.full((n_enc, n_enc), np.nan)
            p_val_mat = np.full((n_enc, n_enc), np.nan)

            for ri, enc_row in enumerate(ENCODING_ORDER):
                # Diagonal: self-comparison → identity
                delta_mean[ri, ri] = 0.0
                p_val_mat[ri, ri] = 1.0

                for ci2, enc_col in enumerate(ENCODING_ORDER):
                    if ri == ci2:
                        continue

                    # Compare enc_row vs enc_col: same (model, seed_idx, fold, condition)
                    rows = df[df["encoding"] == enc_row].copy()
                    cols = df[df["encoding"] == enc_col].copy()

                    # Merge on the normalised pairing keys to get paired rows.
                    # ``seed_idx`` (ordinal seed position) replaces the raw
                    # ``seed`` because No-PhysChem used a disjoint seed set.
                    merged = pd.merge(
                        rows, cols,
                        on=["model", "seed_idx", "fold", "condition"],
                        suffixes=("_row", "_col"),
                    )
                    if len(merged) < 2:
                        continue

                    # Parse per-class F1 for both encodings
                    f1_row = _parse_per_class_f1(merged["per_class_f1_row"])
                    f1_col = _parse_per_class_f1(merged["per_class_f1_col"])

                    # Compute delta and Wilcoxon for the current class only
                    delta = f1_row[:, ci] - f1_col[:, ci]
                    delta_mean[ri, ci2] = float(np.nanmean(delta))

                    valid = delta[~np.isnan(delta)]
                    if len(valid) < 2:
                        continue

                    try:
                        _, p = stats.wilcoxon(
                            valid, zero_method="wilcox", alternative="two-sided"
                        )
                        p_val_mat[ri, ci2] = float(p)
                    except (ValueError, ZeroDivisionError):
                        pass

            class_matrices.append((delta_mean, p_val_mat))

        # ── Single global symmetric vmax across ALL class panels ──
        # Computed from the full data range so that a given ΔF1 maps to the
        # same colour in every panel (cross-panel comparison is valid).
        global_vmax = 0.0
        for delta_mean, _ in class_matrices:
            finite = delta_mean[np.isfinite(delta_mean)]
            if finite.size:
                global_vmax = max(global_vmax, float(np.max(np.abs(finite))))
        global_vmax = max(global_vmax, 0.05)

        # Colormap: red (neg) → white → blue (pos) — color-blind safe
        cmap_delta = sns.diverging_palette(15, 250, s=80, l=55, center="light", as_cmap=True)
        # Masked cells (upper triangle + diagonal) are rendered white (no colour).
        cmap_delta.set_bad("white")

        fig, axes = plt.subplots(
            1, len(CLASS_LABELS),
            figsize=(5 * len(CLASS_LABELS), 4.5),
            squeeze=False,
        )

        im = None
        for ci, cls_label in enumerate(CLASS_LABELS):
            ax = axes[0][ci]
            delta_mean, p_val_mat = class_matrices[ci]

            # Mask the upper triangle (significance region) and the diagonal so
            # that only the lower triangle carries a colour fill.
            delta_display = np.array(delta_mean, dtype=float)
            delta_display[np.triu(np.ones_like(delta_display, dtype=bool))] = np.nan

            # Shared vmin/vmax across every panel.
            im = ax.imshow(delta_display, cmap=cmap_delta,
                           vmin=-global_vmax, vmax=global_vmax,
                           aspect="auto", interpolation="nearest")

            # Diagonal: neutral grey background, no label.
            for ri in range(n_enc):
                ax.add_patch(Rectangle(
                    (ri - 0.5, ri - 0.5), 1, 1,
                    facecolor="lightgray", edgecolor="none", zorder=1,
                ))

            # Grid lines on cell boundaries (half-integer positions) rather
            # than through the cell centres.  The global "whitegrid" style
            # would otherwise draw major grid lines at the integer tick
            # positions, i.e. straight through the values and stars.
            ax.grid(False)
            for edge in np.arange(-0.5, n_enc, 1.0):
                ax.axhline(edge, color="white", linewidth=0.8,
                           alpha=0.9, zorder=2)
                ax.axvline(edge, color="white", linewidth=0.8,
                           alpha=0.9, zorder=2)

            for ri in range(n_enc):
                for ci2 in range(n_enc):
                    if ri == ci2:
                        # Diagonal: no text/annotation.
                        continue
                    elif ri < ci2:
                        # Upper triangle: significance stars
                        pv = p_val_mat[ri, ci2]
                        if np.isnan(pv):
                            ax.text(ci2, ri, "—", ha="center", va="center", fontsize=7, color="gray")
                        else:
                            stars = _wilcoxon_stars(pv)
                            txt = stars if stars else "ns"
                            ax.text(ci2, ri, txt, ha="center", va="center", fontsize=9,
                                    color="black" if stars else "gray",
                                    fontweight="bold" if stars else "normal")
                    else:
                        # Lower triangle: mean ΔF1
                        val = delta_mean[ri, ci2]
                        if np.isnan(val):
                            ax.text(ci2, ri, "—", ha="center", va="center", fontsize=7, color="gray")
                        else:
                            color = "white" if abs(val) > global_vmax * 0.6 else "black"
                            ax.text(ci2, ri, f"{val:+.3f}", ha="center", va="center",
                                    fontsize=7, color=color)

            ax.set_xticks(range(n_enc))
            ax.set_xticklabels([ENCODING_LABELS.get(e, "") for e in ENCODING_ORDER],
                               fontsize=7, rotation=30, ha="right")
            ax.set_yticks(range(n_enc))
            # Only the leftmost panel carries the y tick labels; the centre
            # and right panels share the same row order, so omitting their
            # labels frees horizontal space and lets the panels sit closer.
            if ci == 0:
                ax.set_yticklabels([ENCODING_LABELS.get(e, "") for e in ENCODING_ORDER], fontsize=7)
            else:
                ax.set_yticklabels([])
            ax.set_title(f"{cls_label} — Encoding Comparison", fontsize=10)

        # Reserve the top band for the suptitle + the shared horizontal
        # colorbar so the colorbar sits directly between the title block and
        # the panel titles and never overlaps a subplot.
        fig.tight_layout(rect=[0, 0, 1, 0.72])
        # Pull the panels closer together now that the centre/right panels no
        # longer carry y tick labels.
        fig.subplots_adjust(wspace=0.05)

        # ── ONE shared, horizontal colorbar between the title blocks ──
        cbar_ax = fig.add_axes([0.35, 0.84, 0.30, 0.018])
        cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
        cbar.set_label("ΔF1 (row − col encoding)", fontsize=8)

        fig.suptitle(
            f"Encoding-Wise Comparison — {PDB_LABELS.get(pdb, pdb)}\n"
            "Upper: Wilcoxon significance  |  Lower: mean ΔF1 (row − col)\n"
            f"(*p<0.05, **p<0.01, ***p<0.001; Bonferroni: α'=0.05/{n_pairs}≈{0.05/n_pairs:.4f} for {n_pairs} pairs)",
            fontsize=10, y=0.98)
        _save_fig(fig, output_dir, f"encoding_comparison_{pdb}", save_png=False)
        plt.close(fig)


# ── Figure 6: Top models bar ──────────────────────────────────────────

def _fig_top_models_bar(all_data, output_dir):
    """Top-3 models by macro ΔF1 per encoding, horizontal bar chart."""
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]

    for pdb in pdbs_order:
        if pdb not in all_data:
            continue
        df = all_data[pdb]["results_df"]

        for enc in ENCODING_ORDER:
            sub_enc = df[df["encoding"] == enc]
            if sub_enc.empty:
                continue

            # Collect macro ΔF1 per model
            candidates = []
            for model in MODEL_ORDER:
                sub = sub_enc[sub_enc["model"] == model]
                human = sub[sub["condition"] == "human_only"]["macro_f1"]
                mixed = sub[sub["condition"] == "mixed"]["macro_f1"]
                if len(human) > 0 and len(mixed) > 0:
                    deltas = mixed.values - human.values
                    mean_d = deltas.mean()
                    n = len(deltas)
                    sem = deltas.std(ddof=1) / np.sqrt(n) if n > 1 else 0
                    ci = sem * stats.t.ppf(0.975, n - 1) if n > 1 else 0
                    candidates.append((model, mean_d, ci))

            candidates.sort(key=lambda x: x[1], reverse=True)
            top = candidates[:3]
            if not top:
                continue

            fig, ax = plt.subplots(figsize=(6, 3))
            models_top = [t[0] for t in top]
            deltas_top = [t[1] for t in top]
            cis_top = [t[2] for t in top]

            # Use grayscale for the combined encoding, color-blind palette otherwise
            if enc == "combined":
                bar_colors = ["#555555", "#777777", "#999999"][:len(models_top)]
            else:
                bar_colors = ENCODING_COLORS.get(enc, "#55a868")
            y_pos = np.arange(len(models_top))
            ax.barh(y_pos, deltas_top, 0.6, xerr=cis_top,
                    color=bar_colors,
                    capsize=3, edgecolor="gray", linewidth=0.5)
            ax.set_yticks(y_pos)
            ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in models_top], fontsize=9)
            ax.axvline(x=0, color="gray", linestyle="--", linewidth=0.8)
            ax.set_xlabel("Δ Macro F1 (Mixed − Human-only)")
            ax.set_title(f"Top-3 Models — {PDB_LABELS.get(pdb, pdb)} / {ENCODING_LABELS.get(enc, enc)}",
                         fontsize=10)

            xmin = min(0, min(deltas_top) - max(cis_top) - 0.05)
            xmax = max(deltas_top) + max(cis_top) + 0.15
            ax.set_xlim(xmin, xmax)

            fig.tight_layout()
            _save_fig(fig, output_dir, f"top_models_bar_{pdb}_{enc}")
            plt.close(fig)


# ── Figure 9: Human-only F1 heatmap (per PDB) ────────────────────────

def _fig_human_f1_heatmap(all_data, output_dir):
    """Heatmap of human-only macro F1 for all 10 models x 4 encodings.

    Generates per-PDB figures (``human_f1_heatmap_{pdb}.pdf``) and the
    primary ``human_f1_heatmap.pdf`` using the 6WTH_6BQN structure.
    """
    random_baseline = 0.33
    vmin, vmax = 0.15, 0.50
    norm = plt.matplotlib.colors.TwoSlopeNorm(
        vmin=vmin, vcenter=random_baseline, vmax=vmax
    )
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]

    for pdb in pdbs_order:
        if pdb not in all_data:
            continue
        df = all_data[pdb]["results_df"]

        # Filter to human-only training and compute mean macro_f1 per (model, encoding)
        sub = df[df["condition"] == "human_only"]
        grouped = sub.groupby(["model", "encoding"], observed=True)["macro_f1"].mean().reset_index()
        pivot = grouped.pivot(index="model", columns="encoding", values="macro_f1")
        pivot = pivot.reindex(index=MODEL_ORDER, columns=ENCODING_ORDER)
        pivot.index = [MODEL_LABELS.get(m, m) for m in pivot.index]
        pivot.columns = [ENCODING_LABELS.get(e, e) for e in pivot.columns]

        annot_arr = pivot.map(lambda v: f"{v:.3f}" if pd.notna(v) else "")

        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(
            pivot,
            annot=annot_arr,
            fmt="",
            cmap="viridis",
            norm=norm,
            linewidths=0.5,
            cbar_kws={"label": r"Macro $F_1$"},
            ax=ax,
        )
        ax.set_xlabel("Encoding")
        ax.set_ylabel("Model")
        ax.set_title(f"Human-Only Training: Macro $F_1$ — {PDB_LABELS.get(pdb, pdb)}")
        fig.tight_layout()

        # Save per-PDB version
        _save_fig(fig, output_dir, f"human_f1_heatmap_{pdb}")

        # Also save as the generic path for the 6WTH_6BQN structure
        if pdb == "6WTH_6BQN":
            ax.set_title(r"Human-Only Training: Macro $F_1$")
            fig.savefig(output_dir / "human_f1_heatmap.pdf")
            fig.savefig(output_dir / "human_f1_heatmap.png", dpi=300)
            print(f"  → Saved {output_dir / 'human_f1_heatmap'}.{{pdf,png}}")

        plt.close(fig)

    print("  → human_f1_heatmap (per PDB) done")


# ── Figure 10: Mouse-transfer F1 heatmap (per PDB) ────────────────────

def _fig_mouse_transfer_heatmap(all_data, output_dir):
    """Heatmap of mouse-only macro F1 for all 10 models x 4 encodings.

    Generates per-PDB figures (``mouse_transfer_heatmap_{pdb}.pdf``) and
    the primary ``mouse_transfer_heatmap.pdf`` using the 6WTH_6BQN structure.
    """
    random_baseline = 0.33
    vmin, vmax = 0.15, 0.50
    norm = plt.matplotlib.colors.TwoSlopeNorm(
        vmin=vmin, vcenter=random_baseline, vmax=vmax
    )
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]

    for pdb in pdbs_order:
        if pdb not in all_data:
            continue
        df = all_data[pdb]["results_df"]

        # Filter to mouse-only training and compute mean macro_f1 per (model, encoding)
        sub = df[df["condition"] == "mouse_only"]
        if sub.empty:
            print(f"  WARNING: No mouse_only rows for {pdb}, skipping")
            continue
        grouped = sub.groupby(["model", "encoding"], observed=True)["macro_f1"].mean().reset_index()
        pivot = grouped.pivot(index="model", columns="encoding", values="macro_f1")
        pivot = pivot.reindex(index=MODEL_ORDER, columns=ENCODING_ORDER)
        pivot.index = [MODEL_LABELS.get(m, m) for m in pivot.index]
        pivot.columns = [ENCODING_LABELS.get(e, e) for e in pivot.columns]

        annot_arr = pivot.map(lambda v: f"{v:.3f}" if pd.notna(v) else "")

        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(
            pivot,
            annot=annot_arr,
            fmt="",
            cmap="viridis",
            norm=norm,
            linewidths=0.5,
            cbar_kws={"label": r"Macro $F_1$"},
            ax=ax,
        )
        ax.set_xlabel("Encoding")
        ax.set_ylabel("Model")
        ax.set_title(f"Mouse-Only → Human Test: Macro $F_1$ — {PDB_LABELS.get(pdb, pdb)}")
        fig.tight_layout()

        # Save per-PDB version
        _save_fig(fig, output_dir, f"mouse_transfer_heatmap_{pdb}")

        # Also save as the generic path for the 6WTH_6BQN structure
        if pdb == "6WTH_6BQN":
            ax.set_title(r"Mouse-Only $\rightarrow$ Human Test: Macro $F_1$")
            fig.savefig(output_dir / "mouse_transfer_heatmap.pdf")
            fig.savefig(output_dir / "mouse_transfer_heatmap.png", dpi=300)
            print(f"  → Saved {output_dir / 'mouse_transfer_heatmap'}.{{pdf,png}}")

        plt.close(fig)

    print("  → mouse_transfer_heatmap (per PDB) done")


# ── Figure 11: Combined 3-panel heatmap ───────────────────────────────

def _fig_combined_heatmap(all_data, output_dir):
    """Combined 3-panel heatmap: human-only, mouse-only and mixed → human test.

    Side-by-side comparison of macro F1 across the three training conditions
    using the 6WTH_6BQN structure.

    Colour scheme
    -------------
    * Left panel  (human-only, absolute macro F1) is rendered as a *neutral*
      annotated grid — a single grey fill with no colour mapping — so it does
      not compete visually with the delta panels.
    * Middle and right panels are coloured by the delta versus human-only
      training (mouse − human and mixed − human respectively).  Both share a
      zero-centred, colourblind-friendly diverging colormap (``vlag``: a
      perceptually uniform blue ↔ neutral ↔ red palette that avoids the
      problematic red-green axis) so that positive and negative deltas are
      symmetric and easy to distinguish.
    """
    pdb = "6WTH_6BQN"
    if pdb not in all_data:
        print(f"  WARNING: {pdb} not in data, skipping combined heatmap")
        return

    df = all_data[pdb]["results_df"]

    def _pivot_for(cond):
        """Return a (models × encodings) macro-F1 pivot, or ``None`` if absent."""
        sub = df[df["condition"] == cond]
        if sub.empty:
            return None
        grouped = (
            sub.groupby(["model", "encoding"], observed=True)["macro_f1"]
            .mean()
            .reset_index()
        )
        piv = grouped.pivot(index="model", columns="encoding", values="macro_f1")
        piv = piv.reindex(index=MODEL_ORDER, columns=ENCODING_ORDER)
        piv.index = [MODEL_LABELS.get(m, m) for m in piv.index]
        piv.columns = [ENCODING_LABELS.get(e, e) for e in piv.columns]
        return piv

    human = _pivot_for("human_only")
    if human is None:
        print("  WARNING: human_only condition not in data, skipping combined heatmap")
        return
    mouse = _pivot_for("mouse_only")
    mixed = _pivot_for("mixed")

    delta_mouse = mouse - human if mouse is not None else None
    delta_mixed = mixed - human if mixed is not None else None

    # Shared symmetric, zero-centred norm across both delta panels so that the
    # two panels are directly comparable and positive/negative are symmetric.
    delta_absmax = 0.0
    for d in (delta_mouse, delta_mixed):
        if d is not None and not d.empty:
            arr = d.to_numpy(dtype=float)
            if np.isfinite(arr).any():
                delta_absmax = max(delta_absmax, float(np.nanmax(np.abs(arr))))
    if delta_absmax == 0.0:
        delta_absmax = 0.05
    delta_norm = plt.matplotlib.colors.TwoSlopeNorm(
        vmin=-delta_absmax, vcenter=0.0, vmax=delta_absmax
    )

    # Colourblind-friendly diverging palette (red ↔ neutral ↔ blue).
    delta_cmap = sns.color_palette("vlag_r", as_cmap=True)
    # Single neutral grey fill — no colormap — for the human-only panel.
    neutral_cmap = plt.matplotlib.colors.ListedColormap(["#e6e6e6"])

    panels = [
        {
            "data": human,
            "title": "Human-only → Human test",
            "is_delta": False,
            "cmap": neutral_cmap,
        },
        {
            "data": delta_mouse,
            "title": "Mouse-only − Human-only (ΔF1)",
            "is_delta": True,
            "cmap": delta_cmap,
        },
        {
            "data": delta_mixed,
            "title": "Mixed − Human-only (ΔF1)",
            "is_delta": True,
            "cmap": delta_cmap,
        },
    ]

    # Wider canvas so the horizontal (rotation = 0) encoding labels do not clash.
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

    for ax_idx, spec in enumerate(panels):
        ax = axes[ax_idx]
        data = spec["data"]

        if data is None or data.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=12)
            ax.set_title(spec["title"], fontsize=11)
            continue

        if spec["is_delta"]:
            annot_arr = data.map(
                lambda v: f"{v:+.3f}".replace("-0.000", "0.000")
                if pd.notna(v) else ""
            )
        else:
            annot_arr = data.map(lambda v: f"{v:.3f}" if pd.notna(v) else "")

        # Only the rightmost (delta) panel carries the shared colourbar.
        show_cbar = spec["is_delta"] and ax_idx == len(panels) - 1

        sns.heatmap(
            data,
            annot=annot_arr,
            fmt="",
            cmap=spec["cmap"],
            norm=delta_norm if spec["is_delta"] else None,
            linewidths=0.5,
            linecolor="white",
            cbar=show_cbar,
            cbar_kws={"label": r"$\Delta F_1$ vs. human-only"} if show_cbar else None,
            annot_kws={"fontsize": 8},
            ax=ax,
        )

        ax.set_xlabel("Encoding")
        ax.set_ylabel("Model" if ax_idx == 0 else "")
        ax.set_title(spec["title"], fontsize=11, fontweight="bold")

        # Horizontal x-axis tick labels in EVERY panel.
        ax.tick_params(axis="x", rotation=0, labelsize=8)
        plt.setp(ax.get_xticklabels(), rotation=0, ha="center")

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.08)

    _save_fig(fig, output_dir, "combined_heatmap")
    plt.close(fig)
    print("  → combined_heatmap done")


# ── Figure 12: PDB structure comparison strip plot (macro + per-class) ─

def _fig_structure_pdb_comparison_strip(all_data, output_dir):
    """Faceted strip plot comparing ΔF1 across 3 PDBs for macro + 3 classes.

    Features (combined) encoding only. 1×4 layout:
      Macro F1 | LoF ΔF1 | NnE ΔF1 | GoF ΔF1
    Each dot is one model's mean ΔF1. Large diamond = mean across 10 models.
    """
    encoding = "combined"
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]
    CLASS_LABELS_LOCAL = ["LoF", "NnE", "GoF"]

    # Color-blind friendly palette for PDBs
    pdb_colors = {
        "6BQN": "#0072B2",
        "6WTH": "#D55E00",
        "6WTH_6BQN": "#009E73",
    }

    # Metric names: "Macro" + per-class
    metric_names = ["Macro"] + CLASS_LABELS_LOCAL

    # Collect Δ per metric per model per PDB
    records = []
    for pdb in pdbs_order:
        if pdb not in all_data:
            print(f"  WARNING: {pdb} not in data, skipping PDB comparison")
            continue
        df = all_data[pdb]["results_df"]
        sub = df[df["encoding"] == encoding]
        if sub.empty:
            print(f"  WARNING: No {encoding} data for {pdb}, skipping")
            continue

        for model in MODEL_ORDER:
            msub = sub[sub["model"] == model]
            human = msub[msub["condition"] == "human_only"]
            mixed = msub[msub["condition"] == "mixed"]
            if len(human) == 0 or len(mixed) == 0:
                continue

            # Macro ΔF1
            macro_d = (mixed["macro_f1"].values - human["macro_f1"].values).mean()
            records.append({
                "pdb": pdb, "model": model,
                "model_label": MODEL_LABELS.get(model, model),
                "metric": "Macro", "delta": macro_d,
            })

            # Per-class ΔF1
            h_pc = _parse_per_class_f1(human["per_class_f1"])
            m_pc = _parse_per_class_f1(mixed["per_class_f1"])
            if len(h_pc) > 0 and len(m_pc) > 0:
                for ci, cls in enumerate(CLASS_LABELS_LOCAL):
                    d_per_class = (m_pc[:, ci] - h_pc[:, ci]).mean()
                    records.append({
                        "pdb": pdb, "model": model,
                        "model_label": MODEL_LABELS.get(model, model),
                        "metric": cls, "delta": d_per_class,
                    })

    if not records:
        print("  WARNING: No data for PDB comparison strip plot")
        return

    plot_df = pd.DataFrame(records)

    # ── 1×4 faceted plot ──
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), sharey=True)

    np.random.seed(42)
    x_positions = {pdb: i for i, pdb in enumerate(pdbs_order)}
    jitter_width = 0.2

    for ax_idx, metric in enumerate(metric_names):
        ax = axes[ax_idx]
        sub_df = plot_df[plot_df["metric"] == metric]

        # Per-PDB means
        pdb_means = sub_df.groupby("pdb")["delta"].mean()

        for pdb in pdbs_order:
            psub = sub_df[sub_df["pdb"] == pdb]
            if psub.empty:
                continue
            x_base = x_positions[pdb]
            jittered = x_base + np.random.uniform(-jitter_width, jitter_width, size=len(psub))
            ax.scatter(jittered, psub["delta"].values,
                       color=pdb_colors[pdb], alpha=0.7, s=45,
                       edgecolors="gray", linewidth=0.5, zorder=3)
            # Mean diamond
            if pdb in pdb_means.index:
                ax.scatter(x_base, pdb_means[pdb], marker="D", s=100,
                           color=pdb_colors[pdb], edgecolors="black",
                           linewidth=1.2, zorder=4)

        ax.set_xticks(list(range(len(pdbs_order))))
        ax.set_xticklabels([PDB_LABELS.get(p, p) for p in pdbs_order],
                           fontsize=9, rotation=20, ha="right")
        ax.set_title(metric, fontsize=12, fontweight="bold")
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8,
                   zorder=0, alpha=0.6)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_axisbelow(True)

        if ax_idx == 0:
            ax.set_ylabel(r"$\Delta$ F1 (Mixed − Human-only)", fontsize=10)

    # Shared y-axis limits across all panels
    all_deltas = plot_df["delta"].values
    y_max = max(abs(np.nanmin(all_deltas)), abs(np.nanmax(all_deltas))) + 0.03
    y_max = max(y_max, 0.10)
    for ax in axes:
        ax.set_ylim(-y_max, y_max)

    # Global legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555",
               markersize=8, label="One model (mean ΔF1)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#555555",
               markersize=10, label="Mean across 10 models"),
    ]
    fig.legend(handles=legend_elements, fontsize=9, loc="lower center",
               ncol=2, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(
        "Species Transfer Effect Across PDB Structures — Features Encoding\n"
        "$\\Delta$F1 (Mixed $-$ Human-only) for 6BQN, 6WTH, and 6WTH+6BQN",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.12, wspace=0.08)
    _save_fig(fig, output_dir, "pdb_structure_comparison_strip")
    plt.close(fig)
    print("  → pdb_structure_comparison_strip done")


# ── Main ──────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate v3 species-transfer figures for the ENaC VEP paper."
    )
    parser.add_argument(
        "--results-dir", type=str, default=None,
        help="Override base results directory",
    )
    parser.add_argument(
        "--output-dir", type=str, default=str(DEFAULT_FIG_DIR),
        help="Output directory for figures",
    )
    parser.add_argument(
        "--pdb", type=str, nargs="+", default=None,
        choices=["6BQN", "6WTH", "6WTH_6BQN"],
        help="PDB IDs to include",
    )
    parser.add_argument(
        "--tag", type=str, default="v3_hpc_species_ssp",
        help="Results subdirectory tag (default: v3_hpc_species_ssp)",
    )
    parser.add_argument(
        "--verbose", action="store_true", default=False,
        help="Print progress",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    results_dir = Path(args.results_dir) if args.results_dir else DEFAULT_RESULTS_DIR
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdbs = args.pdb

    # Discover data directories — try per-encoding layout first, then per-model layout
    dirs = discover_v3_species_dirs(results_dir, pdbs=pdbs, tag=args.tag)
    use_model_layout = False
    if not dirs:
        dirs = discover_v3_species_model_dirs(results_dir, pdbs=pdbs, tag=args.tag)
        use_model_layout = True

    if not dirs:
        print(f"ERROR: No v3 species-transfer results found under {results_dir}")
        print(f"Expected layout: {{results_dir}}/{{PDB}}/{args.tag}_* or {args.tag}_*_*")
        sys.exit(1)

    if args.verbose:
        layout_name = "per-(model, encoding)" if use_model_layout else "per-encoding"
        print(f"Found {len(dirs)} v3 species-transfer result directories ({layout_name} layout):")
        for pdb, d in dirs:
            print(f"  PDB={pdb}: {d}")

    # Load all data
    all_data = {}
    for pdb, d in dirs:
        if use_model_layout:
            df = _load_combined_v3_species_model_results(d, tag=args.tag)
        else:
            df = _load_combined_v3_species_results(d, tag=args.tag)
        if df.empty:
            print(f"  WARNING: No valid results for {pdb}, skipping")
            continue
        all_data[pdb] = {
            "results_df": df,
            "summary": {},
        }
        if args.verbose:
            n_enc = df["encoding"].nunique() if "encoding" in df.columns else 1
            print(f"  Loaded {len(df)} rows, {n_enc} encoding(s) from {d}")

    # Generate figures
    print("\nGenerating figures...")

    print("  [1/8] ΔF1 heatmap (encodings × models)...")
    _fig_delta_f1_heatmap(all_data, output_dir)

    print("  [2/8] Macro ΔF1 bar chart per encoding...")
    _fig_macro_delta_f1_bar(all_data, output_dir)

    print("  [3/8] Wilcoxon heatmap...")
    _fig_wilcoxon_heatmap(all_data, output_dir)

    print("  [4/8] Per-class F1 grouped (all models averaged)...")
    _fig_per_class_f1_grouped(all_data, output_dir)

    print("  [5/8] Per-class F1 grouped (best model per encoding)...")
    _fig_per_class_f1_grouped_best_model(all_data, output_dir)

    print("  [6/8] Per-class F1 grouped (model improving all 3 classes)...")
    _fig_per_class_f1_grouped_all_three(all_data, output_dir)

    print("  [7/8] Encoding comparison heatmap...")
    _fig_encoding_comparison(all_data, output_dir)

    print("  [8/8] Top models bar...")
    _fig_top_models_bar(all_data, output_dir)

    print("  [9/9] Combined 3-panel heatmap (human / mouse / mixed → human test)...")
    _fig_combined_heatmap(all_data, output_dir)

    print("  [10/10] PDB structure comparison strip plot...")
    _fig_structure_pdb_comparison_strip(all_data, output_dir)

    print(f"\nAll figures saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()