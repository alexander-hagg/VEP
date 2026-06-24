#!/usr/bin/env python3
"""
Generate publication-quality v3 species-transfer figures for the ENaC VEP paper.

Reads completed v3 HPC species-transfer results from
``results/zooimprovement_hpc_v3/species_transfer/`` and produces:

  1. delta_f1_heatmap.pdf       — Per-class ΔF1 heatmap (rows=10 models, cols=4 encodings)
  2. macro_delta_f1_bar.pdf     — Grouped bar chart of macro ΔF1 with 95% CI per encoding
  3. wilcoxon_heatmap.pdf       — Per-class Wilcoxon p-value significance heatmap
  4. per_class_f1_grouped.pdf   — Grouped bar chart of per-class F1 (V4 vs V5)
  5. top_models_bar.pdf         — Top-3 models by macro ΔF1 per PDB/encoding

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

ENCODING_LABELS = {
    "ordinal": "Ordinal",
    "onehot": "OneHot",
    "fullseq": "FullSeq",
    "combined": "Combined",
}

ENCODING_ORDER = ["ordinal", "onehot", "fullseq", "combined"]

CLASS_LABELS = ["LoF", "NnE", "GoF"]

CONDITION_LABELS = {"human_only": "V4 (human-only)", "mixed": "V5 (mixed)"}

# ΔF1 colormap: red (negative) → white (zero) → green (positive)
DELTA_CMAP = sns.diverging_palette(10, 130, s=80, l=55, center="light", as_cmap=True)

# Encoding colours (for bar charts)
ENCODING_COLORS = {
    "ordinal": "#4c72b0",
    "onehot": "#dd8452",
    "fullseq": "#55a868",
    "combined": "#c44e52",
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

        if has_results:
            dirs.append((pdb, pdb_dir))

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
            print(f"  WARNING: {csv_path} not found, skipping encoding '{enc}'")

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


def _save_fig(fig, output_dir, name):
    """Save a figure as both PDF and PNG."""
    fig.savefig(output_dir / f"{name}.pdf")
    fig.savefig(output_dir / f"{name}.png", dpi=300)
    print(f"  → Saved {output_dir / name}.{{pdf,png}}")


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

    fig, axes = plt.subplots(
        1, len(pdbs_order),
        figsize=(6 * len(pdbs_order), 5),
        squeeze=False,
    )

    for pi, pdb in enumerate(pdbs_order):
        ax = axes[0][pi]
        if pdb not in all_data:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"{PDB_LABELS.get(pdb, pdb)}")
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
                human = sub[sub["condition"] == "human_only"]["test_macro_f1"]
                mixed = sub[sub["condition"] == "mixed"]["test_macro_f1"]
                if len(human) > 0 and len(mixed) > 0:
                    deltas = mixed.values - human.values
                    delta_mean[mi, ci] = deltas.mean()
                    delta_std[mi, ci] = deltas.std(ddof=1) if len(deltas) > 1 else 0.0
                    p_vals[mi, ci] = wilcoxon_p[key][0]  # macro-level p ≈ mean of per-class

        vmax = max(abs(np.nanmin(delta_mean)), abs(np.nanmax(delta_mean))) or 0.3
        vmax = max(vmax, 0.05)

        im = ax.imshow(delta_mean, cmap=DELTA_CMAP, vmin=-vmax, vmax=vmax,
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
                color = "black" if abs(val) < vmax * 0.6 else "white"
                ax.text(ci2, mi, txt, ha="center", va="center",
                        fontsize=5.5, color=color)

        ax.set_xticks(range(n_cols))
        ax.set_xticklabels([ENCODING_LABELS.get(e, e) for e in ENCODING_ORDER], fontsize=8)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in MODEL_ORDER], fontsize=8)
        ax.set_title(f"{PDB_LABELS.get(pdb, pdb)}", fontsize=10)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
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
                human = sub[sub["condition"] == "human_only"]["test_macro_f1"]
                mixed = sub[sub["condition"] == "mixed"]["test_macro_f1"]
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

        fig, axes = plt.subplots(
            1, len(CLASS_LABELS),
            figsize=(5 * len(CLASS_LABELS), 5),
            squeeze=False,
        )

        for ci, cls in enumerate(CLASS_LABELS):
            ax = axes[0][ci]
            neg_log_p = np.full((n_rows, n_cols), np.nan)
            raw_p = np.full((n_rows, n_cols), np.nan)

            for mi, model in enumerate(MODEL_ORDER):
                for ei, enc in enumerate(ENCODING_ORDER):
                    key = (model, enc)
                    if key in wilcoxon_p and ci < len(wilcoxon_p[key]):
                        pv = wilcoxon_p[key][ci]
                        raw_p[mi, ei] = pv
                        neg_log_p[mi, ei] = -np.log10(np.clip(pv, 1e-15, None))

            vmax_p = np.nanmax(neg_log_p) if not np.all(np.isnan(neg_log_p)) else 3
            vmax_p = max(vmax_p, 1.5)

            cmap_p = sns.light_palette("navy", as_cmap=True, reverse=False)
            im = ax.imshow(neg_log_p, cmap=cmap_p, vmin=0, vmax=vmax_p,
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
                    color = "white" if neg_log_p[mi, ei] > vmax_p * 0.6 else "black"
                    ax.text(ei, mi, txt, ha="center", va="center",
                            fontsize=6, color=color)

            ax.set_xticks(range(n_cols))
            ax.set_xticklabels([ENCODING_LABELS.get(e, e) for e in ENCODING_ORDER], fontsize=8)
            ax.set_yticks(range(n_rows))
            ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in MODEL_ORDER], fontsize=8)
            ax.set_title(f"{cls} — Wilcoxon p", fontsize=10)

            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("−log₁₀(p)", fontsize=8)

        fig.suptitle(f"Wilcoxon Signed-Rank Test — {PDB_LABELS.get(pdb, pdb)}", fontsize=12, y=1.02)
        fig.tight_layout()
        _save_fig(fig, output_dir, f"wilcoxon_heatmap_{pdb}")
        plt.close(fig)


# ── Figure 4: Per-class F1 grouped bar (top model per encoding) ───────

def _fig_per_class_f1_grouped(all_data, output_dir):
    """Grouped bar chart of per-class F1 for V4 vs V5, one panel per encoding."""
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]

    for pdb in pdbs_order:
        if pdb not in all_data:
            continue
        df = all_data[pdb]["results_df"]

        fig, axes = plt.subplots(1, len(ENCODING_ORDER),
                                 figsize=(5 * len(ENCODING_ORDER), 4), squeeze=False)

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

            ax.bar(x - width / 2, human_mean, width, yerr=human_std,
                   label="V4 (human-only)", color="#4c72b0", capsize=3)
            ax.bar(x + width / 2, mixed_mean, width, yerr=mixed_std,
                   label="V5 (mixed)", color="#dd8452", capsize=3)

            ax.set_xticks(x)
            ax.set_xticklabels(CLASS_LABELS, fontsize=9)
            ax.set_ylabel("F1 Score")
            ax.set_title(ENCODING_LABELS.get(enc, enc), fontsize=10)
            ax.legend(fontsize=8)
            ax.set_ylim(0, 1)

        fig.suptitle(f"Per-Class F1 — {PDB_LABELS.get(pdb, pdb)}", fontsize=11)
        fig.tight_layout()
        _save_fig(fig, output_dir, f"per_class_f1_grouped_{pdb}")
        plt.close(fig)


# ── Figure 5: Top models bar ──────────────────────────────────────────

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
                human = sub[sub["condition"] == "human_only"]["test_macro_f1"]
                mixed = sub[sub["condition"] == "mixed"]["test_macro_f1"]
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

            y_pos = np.arange(len(models_top))
            ax.barh(y_pos, deltas_top, 0.6, xerr=cis_top,
                    color=ENCODING_COLORS.get(enc, "#55a868"),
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

    # Discover data directories
    dirs = discover_v3_species_dirs(results_dir, pdbs=pdbs, tag=args.tag)
    if not dirs:
        print(f"ERROR: No v3 species-transfer results found under {results_dir}")
        print(f"Expected layout: {{results_dir}}/{{PDB}}/{args.tag}/")
        sys.exit(1)

    if args.verbose:
        print(f"Found {len(dirs)} v3 species-transfer result directories:")
        for pdb, d in dirs:
            print(f"  PDB={pdb}: {d}")

    # Load all data
    all_data = {}
    for pdb, d in dirs:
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

    print("  [1/5] ΔF1 heatmap (encodings × models)...")
    _fig_delta_f1_heatmap(all_data, output_dir)

    print("  [2/5] Macro ΔF1 bar chart per encoding...")
    _fig_macro_delta_f1_bar(all_data, output_dir)

    print("  [3/5] Wilcoxon heatmap...")
    _fig_wilcoxon_heatmap(all_data, output_dir)

    print("  [4/5] Per-class F1 grouped bar...")
    _fig_per_class_f1_grouped(all_data, output_dir)

    print("  [5/5] Top models bar...")
    _fig_top_models_bar(all_data, output_dir)

    print(f"\nAll figures saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()