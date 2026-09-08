#!/usr/bin/env python3
"""
Generate publication-quality v3 feature-group ablation figures for the ENaC VEP paper.

Reads completed v3 HPC ablation results from
``results/zooimprovement_hpc_v3/ablation/`` and produces:

  1. ablation_relative_drop.pdf  — Bar chart of ΔF1 (full − drop_*) per model
  2. ablation_single_group.pdf   — Bar chart of F1 for only_* conditions per model
  3. ablation_heatmap.pdf        — Heatmap of all 7 conditions × 10 models

These figures mirror the v2 ablation figures produced by
``scripts/zooimprovement/cluster/analyze_ablation_results.py``.

Usage
-----
    python scripts/paper/generate_v3_ablation_figures.py
    python scripts/paper/generate_v3_ablation_figures.py --pdb 6BQN
    python scripts/paper/generate_v3_ablation_figures.py --output-dir paper/figures/v3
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

# ── Paths ─────────────────────────────────────────────────────────────
# Ensure project root is importable.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "zooimprovement_hpc_v3" / "ablation"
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

# Ablation condition labels for display
CONDITION_LABELS = {
    "full": "Full",
    "drop_physicochemical": "−Physicochem.",
    "drop_structural": "−Structural",
    "drop_sequential_evolutionary": "−Sequential",
    "only_physicochemical": "Physicochem. only",
    "only_structural": "Structural only",
    "only_sequential_evolutionary": "Sequential only",
}

CONDITION_ORDER = [
    "full",
    "drop_physicochemical",
    "drop_structural",
    "drop_sequential_evolutionary",
    "only_physicochemical",
    "only_structural",
    "only_sequential_evolutionary",
]

# Drop condition colors — color-blind friendly
DROP_COLORS = {
    "full": "#0072B2",
    "drop_physicochemical": "#D55E00",
    "drop_structural": "#E69F00",
    "drop_sequential_evolutionary": "#CC79A7",
}

ONLY_COLORS = {
    "only_physicochemical": "#009E73",
    "only_structural": "#56B4E9",
    "only_sequential_evolutionary": "#F0E442",
}

ALL_CONDITION_COLORS = {}
ALL_CONDITION_COLORS.update(DROP_COLORS)
ALL_CONDITION_COLORS.update(ONLY_COLORS)

GROUP_LABELS = {
    "physicochemical": "Physicochemical",
    "structural": "Structural",
    "sequential_evolutionary": "Sequential",
}

CLASS_LABELS = ["LoF", "NnE", "GoF"]


# ── Data loading helpers ──────────────────────────────────────────────

def discover_v3_ablation_dirs(base_dir, pdbs=None, tag="v3_hpc_ablation_featuregroup"):
    """Return list of (pdb, pdb_dir_path) tuples for PDBs that have per-model results.

    Scans for ``{tag}_*`` subdirectories under each PDB directory (the on-disk
    layout from HPC per-model parallelism).  PDBs with no matching subdirectories
    are skipped with a warning.
    """
    if pdbs is None:
        pdbs = ["6BQN", "6WTH", "6WTH_6BQN"]
    dirs = []
    for pdb in pdbs:
        pdb_dir = Path(base_dir) / pdb
        if not pdb_dir.is_dir():
            print(f"  WARNING: PDB directory {pdb_dir} does not exist, skipping")
            continue
        # Look for subdirectories matching {tag}_*
        model_dirs = sorted(pdb_dir.glob(f"{tag}_*"))
        if not model_dirs:
            print(f"  WARNING: No {tag}_* subdirectories found under {pdb_dir}, "
                  f"skipping PDB {pdb}")
            continue
        dirs.append((pdb, pdb_dir))
    return dirs


def load_v3_ablation_results(dir_path):
    """Load results.csv and summary.json from a v3 ablation output dir."""
    results_csv = Path(dir_path) / "results.csv"
    summary_json = Path(dir_path) / "summary.json"
    df = pd.read_csv(results_csv) if results_csv.exists() else pd.DataFrame()
    summary = {}
    if summary_json.exists():
        with open(summary_json) as f:
            summary = json.load(f)
    return df, summary


def _load_combined_v3_ablation_results(pdb_dir, tag, verbose=False):
    """Load and combine per-model ablation results from ``{pdb_dir}/{tag}_*``.

    The HPC ablation jobs write results into per-model subdirectories.
    Two layouts are supported:

    1. Per-model (from ``submit_all_v3_max_parallel.sh``)::
           {tag}_{model_name}/

    2. Per-(model, seed-group) (from ``submit_all_v3_medium_parallel.sh``)::
           {tag}_{model_name}_seeds{start}_{end}/

    This function:

    * Scans all ``{tag}_*`` subdirectories under *pdb_dir*.
    * Groups directories by model name (stripping any ``_seeds*`` suffix).
    * Reads ``results.csv`` from each, deduplicates by model name,
      concatenating results from both seed groups where applicable.
    * Reads ``summary.json`` from each model where available.
    * Concatenates all individual DataFrames into a single combined DataFrame.
    * Returns ``(combined_df, combined_summary_dict)``.

    The model name is read from the ``model`` column in each CSV.  As a fallback,
    if the column is missing, it is inferred from the directory name by stripping
    the ``{tag}_`` prefix and any ``_seeds{start}_{end}`` suffix.
    """
    import re

    pdb_dir = Path(pdb_dir)
    model_subdirs = sorted(pdb_dir.glob(f"{tag}_*"))
    if not model_subdirs:
        return pd.DataFrame(), {}

    # Group subdirectories by base model name, stripping _seeds* suffix.
    # Pattern matches: {tag}_{model}_seeds{start}_{end} or {tag}_{model}
    seeds_pattern = re.compile(r"^(.*?)_seeds\d+_\d+$")

    grouped = {}  # model_name -> list of subdir Paths
    for subdir in model_subdirs:
        dir_suffix = subdir.name[len(tag) + 1:]  # strip "{tag}_" prefix
        # Check if this dir has a _seeds suffix
        m = seeds_pattern.match(dir_suffix)
        model_name = m.group(1) if m else dir_suffix
        if model_name not in grouped:
            grouped[model_name] = []
        grouped[model_name].append(subdir)

    all_frames = []
    all_summaries = {}

    for model_name, subdirs in sorted(grouped.items()):
        for subdir in subdirs:
            csv_path = subdir / "results.csv"
            if not csv_path.exists():
                print(f"  WARNING: No results.csv in {subdir}, skipping")
                continue

            df = pd.read_csv(csv_path)
            if df.empty:
                print(f"  WARNING: Empty results.csv in {subdir}, skipping")
                continue

            # Ensure model column is set consistently
            df["model"] = model_name
            all_frames.append(df)

            if verbose:
                print(f"    Loaded {len(df)} rows from {subdir.name} (model={model_name})")

            # Load summary.json if available (per-subdir)
            summary_path = subdir / "summary.json"
            if summary_path.exists():
                try:
                    with open(summary_path) as f:
                        all_summaries[model_name] = json.load(f)
                except (json.JSONDecodeError, OSError) as e:
                    print(f"  WARNING: Could not load {summary_path}: {e}")

    if not all_frames:
        return pd.DataFrame(), all_summaries

    combined = pd.concat(all_frames, ignore_index=True)
    return combined, all_summaries


def _parse_per_class_f1_json(series):
    """Parse per_class_f1 JSON strings into a (n_rows, 3) float array."""
    parsed = []
    for val in series:
        try:
            parsed.append(json.loads(val) if isinstance(val, str) else val)
        except (json.JSONDecodeError, TypeError):
            parsed.append([np.nan, np.nan, np.nan])
    return np.array(parsed, dtype=float)


def _save_fig(fig, output_dir, name):
    """Save a figure as both PDF and PNG."""
    fig.savefig(output_dir / f"{name}.pdf")
    fig.savefig(output_dir / f"{name}.png", dpi=300)
    print(f"  → Saved {output_dir / name}.{{pdf,png}}")


# ── Significance helpers ──────────────────────────────────────────────

def _wilcoxon_stars(p):
    """Return significance stars for a p-value."""
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""


def _draw_significance_bracket(ax, x1, x2, y_top, stars,
                                bracket_height=0.015, fontsize=7, color="black"):
    """Draw a significance bracket with stars between two bar positions."""
    ax.plot([x1, x1, x2, x2],
            [y_top, y_top + bracket_height, y_top + bracket_height, y_top],
            lw=0.8, color=color)
    ax.text((x1 + x2) / 2, y_top + bracket_height + 0.005, stars,
            ha="center", va="bottom", fontsize=fontsize, color=color)


def _ablation_paired_wilcoxon(df, model, cond_a, cond_b, metric="test_macro_f1"):
    """Paired Wilcoxon test comparing two conditions for a given model.

    Pairs observations from *cond_a* and *cond_b* by ``(seed, fold)``.
    Returns ``(mean_delta, p_value)`` or ``(nan, nan)`` if the test
    cannot be performed.
    """
    a = df[(df["model"] == model) & (df["condition"] == cond_a)].sort_values(["seed", "fold"])
    b = df[(df["model"] == model) & (df["condition"] == cond_b)].sort_values(["seed", "fold"])
    if len(a) != len(b) or len(a) < 2:
        return float("nan"), float("nan")
    vals_a = a[metric].values
    vals_b = b[metric].values
    delta = vals_a - vals_b
    mean_delta = float(np.nanmean(delta))
    valid = delta[~np.isnan(delta)]
    if len(valid) < 2 or np.allclose(valid, 0):
        return mean_delta, float("nan")
    try:
        from scipy import stats
        _, p = stats.wilcoxon(valid, zero_method="wilcox", alternative="two-sided")
        return mean_delta, float(p)
    except (ImportError, ValueError, ZeroDivisionError):
        return mean_delta, float("nan")


def _aggregate_by_condition(df: pd.DataFrame, metric: str = "test_macro_f1"):
    """Aggregate metric by (model, condition) returning mean and std."""
    rows = []
    for (model, cond), grp in df.groupby(["model", "condition"]):
        vals = grp[metric].dropna()
        rows.append({
            "model": model,
            "condition": cond,
            "mean": vals.mean(),
            "std": vals.std(ddof=1) if len(vals) > 1 else 0.0,
            "n": len(vals),
        })
    return pd.DataFrame(rows)


# ── Figure 1: Ablation relative drop (ΔF1 = full − drop_*) ────────────

def _fig_ablation_relative_drop(all_data, output_dir):
    """Bar chart: for each model, show ΔF1 = full − drop_* condition.

    Positive Δ means the full model outperforms the ablated one
    (i.e., the dropped group contributed positively).

    Adds paired Wilcoxon significance stars above bars where the drop is
    statistically significant (full vs ablated, paired on seed/fold).
    """
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]

    for pdb in pdbs_order:
        if pdb not in all_data:
            continue
        df = all_data[pdb]["results_df"]
        agg = _aggregate_by_condition(df)
        full_means = agg[agg["condition"] == "full"].set_index("model")["mean"]

        fig, ax = plt.subplots(figsize=(12, 5.5))
        x = np.arange(len(MODEL_ORDER))
        width = 0.22

        drop_conditions = [c for c in CONDITION_ORDER if c.startswith("drop_")]

        for di, cond in enumerate(drop_conditions):
            deltas = []
            errs = []
            p_vals = []
            for model in MODEL_ORDER:
                sub = agg[(agg["model"] == model) & (agg["condition"] == cond)]
                if not sub.empty and model in full_means.index:
                    d = full_means[model] - sub.iloc[0]["mean"]
                    deltas.append(d)
                    # Propagate std in quadrature (always, regardless of sign of delta).
                    full_std = agg[(agg["model"] == model) & (agg["condition"] == "full")].iloc[0]["std"]
                    cond_std = sub.iloc[0]["std"]
                    errs.append(np.sqrt(full_std**2 + cond_std**2))
                    # Paired Wilcoxon: full vs drop_ condition
                    _, p = _ablation_paired_wilcoxon(df, model, "full", cond)
                    p_vals.append(p)
                else:
                    deltas.append(0)
                    errs.append(0)
                    p_vals.append(float("nan"))

            offset = (di - 1) * width
            bars = ax.bar(x + offset, deltas, width, yerr=errs,
                          label=CONDITION_LABELS.get(cond, cond),
                          color=DROP_COLORS.get(cond, "#999999"),
                          capsize=3, error_kw={"linewidth": 1})

            # Add significance stars above bars where Δ > 0 and p < 0.05
            for mi, (dv, pv) in enumerate(zip(deltas, p_vals)):
                if np.isnan(pv) or dv <= 0:
                    continue
                stars = _wilcoxon_stars(pv)
                if not stars:
                    continue
                bar_x = x[mi] + offset
                bar_height = dv + errs[mi]
                ax.text(bar_x, bar_height + 0.005, stars,
                        ha="center", va="bottom", fontsize=7, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in MODEL_ORDER],
                           rotation=45, ha="right", fontsize=9)
        ax.set_ylabel("Δ Macro F1 (Full − Ablated)")
        ax.set_title(
            f"Feature Ablation Impact — {PDB_LABELS.get(pdb, pdb)}\n"
            "Stars: full vs ablated paired Wilcoxon (*p<0.05, **p<0.01, ***p<0.001)",
            fontsize=10)
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8)
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        _save_fig(fig, output_dir, f"ablation_relative_drop_{pdb}")
        plt.close(fig)


# ── Figure 2: Single-group performance (only_*) ───────────────────────

def _fig_ablation_single_group(all_data, output_dir):
    """Bar chart: F1 score for each only_* condition per model, with full model as reference.

    Shows how well each feature group performs in isolation compared to the full model.
    Adds significance stars indicating whether the single-group F1 differs
    significantly from the full model (paired Wilcoxon on seed/fold).
    """
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]

    for pdb in pdbs_order:
        if pdb not in all_data:
            continue
        df = all_data[pdb]["results_df"]
        agg = _aggregate_by_condition(df)

        fig, ax = plt.subplots(figsize=(12, 5.5))
        x = np.arange(len(MODEL_ORDER))
        width = 0.18

        # Include "full" as the first condition, then only_* conditions
        conditions_to_plot = ["full"] + [c for c in CONDITION_ORDER if c.startswith("only_")]

        for ci, cond in enumerate(conditions_to_plot):
            means = []
            stds = []
            p_vals = []
            for model in MODEL_ORDER:
                sub = agg[(agg["model"] == model) & (agg["condition"] == cond)]
                if not sub.empty:
                    means.append(sub.iloc[0]["mean"])
                    stds.append(sub.iloc[0]["std"])
                    if cond != "full":
                        # Paired Wilcoxon: full vs only_ condition
                        # (tests whether the single-group differs from the full model)
                        _, p = _ablation_paired_wilcoxon(df, model, "full", cond)
                        p_vals.append(p)
                    else:
                        p_vals.append(float("nan"))
                else:
                    means.append(0)
                    stds.append(0)
                    p_vals.append(float("nan"))

            offset = (ci - 1.5) * width
            bars = ax.bar(x + offset, means, width, yerr=stds,
                          label=CONDITION_LABELS.get(cond, cond),
                          color=ALL_CONDITION_COLORS.get(cond, "#999999"),
                          capsize=3, error_kw={"linewidth": 1})

            # Add significance stars above bars where p < 0.05
            for mi, (mv, pv) in enumerate(zip(means, p_vals)):
                if np.isnan(pv):
                    continue
                stars = _wilcoxon_stars(pv)
                if not stars:
                    continue
                bar_x = x[mi] + offset
                bar_height = mv + stds[mi]
                ax.text(bar_x, bar_height + 0.005, stars,
                        ha="center", va="bottom", fontsize=7, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in MODEL_ORDER],
                           rotation=45, ha="right", fontsize=9)
        ax.set_ylabel("Macro F1")
        ax.set_title(
            f"Single Feature Group Performance — {PDB_LABELS.get(pdb, pdb)}\n"
            "Stars: only-* vs full model paired Wilcoxon (*p<0.05, **p<0.01, ***p<0.001)",
            fontsize=10)
        ax.legend(fontsize=8, loc="best")
        ax.set_ylim(0, 1)
        fig.tight_layout()
        _save_fig(fig, output_dir, f"ablation_single_group_{pdb}")
        plt.close(fig)


# ── Figure 3: Ablation heatmap (all 7 conditions × 10 models) ─────────

def _fig_ablation_heatmap(all_data, output_dir):
    """Heatmap: rows = 10 models, columns = 7 conditions.

    Cell value = macro F1 (mean across seeds/folds).
    """
    pdbs_order = ["6BQN", "6WTH", "6WTH_6BQN"]

    for pdb in pdbs_order:
        if pdb not in all_data:
            continue
        df = all_data[pdb]["results_df"]
        agg = _aggregate_by_condition(df)

        n_rows = len(MODEL_ORDER)
        n_cols = len(CONDITION_ORDER)

        f1_matrix = np.full((n_rows, n_cols), np.nan)

        for mi, model in enumerate(MODEL_ORDER):
            for ci, cond in enumerate(CONDITION_ORDER):
                sub = agg[(agg["model"] == model) & (agg["condition"] == cond)]
                if not sub.empty:
                    f1_matrix[mi, ci] = sub.iloc[0]["mean"]

        vmin = max(0, np.nanmin(f1_matrix) - 0.05) if not np.all(np.isnan(f1_matrix)) else 0
        vmax = min(1, np.nanmax(f1_matrix) + 0.05) if not np.all(np.isnan(f1_matrix)) else 1

        fig, ax = plt.subplots(figsize=(10, 5.5))

        cmap = sns.light_palette("navy", as_cmap=True)
        im = ax.imshow(f1_matrix, cmap=cmap, vmin=vmin, vmax=vmax,
                       aspect="auto", interpolation="nearest")

        # Annotate cells
        for mi in range(n_rows):
            for ci in range(n_cols):
                val = f1_matrix[mi, ci]
                if not np.isnan(val):
                    color = "white" if val > (vmin + vmax) / 2 else "black"
                    ax.text(ci, mi, f"{val:.3f}", ha="center", va="center",
                            fontsize=8, color=color)

        ax.set_xticks(range(n_cols))
        ax.set_xticklabels([CONDITION_LABELS.get(c, c) for c in CONDITION_ORDER],
                           fontsize=8, rotation=45, ha="right")
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([MODEL_LABELS.get(m, m) for m in MODEL_ORDER], fontsize=8)
        ax.set_title(f"Ablation Heatmap — {PDB_LABELS.get(pdb, pdb)}", fontsize=11)

        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Macro F1", fontsize=9)

        fig.tight_layout()
        _save_fig(fig, output_dir, f"ablation_heatmap_{pdb}")
        plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate v3 ablation figures for the ENaC VEP paper."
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
        "--tag", type=str, default="v3_hpc_ablation_featuregroup",
        help="Results subdirectory tag (default: v3_hpc_ablation_featuregroup)",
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

    # Discover ablation directories
    dirs = discover_v3_ablation_dirs(results_dir, pdbs=args.pdb, tag=args.tag)
    if not dirs:
        print(f"ERROR: No v3 ablation results found under {results_dir}")
        print(f"Expected layout: {{results_dir}}/{{PDB}}/{args.tag}/")
        sys.exit(1)

    if args.verbose:
        print(f"Found {len(dirs)} PDBs with per-model ablation subdirectories:")
        for pdb, d in dirs:
            model_dirs = sorted(d.glob(f"{args.tag}_*"))
            print(f"  PDB={pdb}: {len(model_dirs)} model subdirs under {d}")

    # Load all data (combined from per-model subdirectories)
    all_data = {}
    for pdb, pdb_dir in dirs:
        df, summary = _load_combined_v3_ablation_results(
            pdb_dir, tag=args.tag, verbose=args.verbose,
        )
        if df.empty:
            print(f"  WARNING: No ablation results could be loaded for PDB {pdb}, "
                  f"skipping")
            continue
        # Verify the condition column exists.
        if "condition" not in df.columns:
            print(f"  WARNING: Combined DataFrame for {pdb} has no 'condition' "
                  f"column; skipping (old ablation format)")
            continue
        all_data[pdb] = {"results_df": df, "summary": summary}
        if args.verbose:
            n_cond = df["condition"].nunique()
            print(f"  Combined {len(df)} rows, {n_cond} conditions for PDB {pdb}")

    # Generate figures
    print("\nGenerating ablation figures...")

    print("  [1/3] Ablation relative drop (full − drop_*)...")
    _fig_ablation_relative_drop(all_data, output_dir)

    print("  [2/3] Single-group performance (only_*)...")
    _fig_ablation_single_group(all_data, output_dir)

    print("  [3/3] Ablation heatmap (7 conditions × 10 models)...")
    _fig_ablation_heatmap(all_data, output_dir)

    print(f"\nAll figures saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()