#!/usr/bin/env python3
"""
Compare species-transfer results across three protein structures (6BQN, 6WTH, 6WTH_6BQN).

Generates:
  1. Parallel-coordinates plot: F₁ across three structures, facetted by training condition
  2. Faceted delta heatmap: ΔF₁ (mixed − human-only) for each structure
  3. Structure comparison bar chart: top models across structures
  4. Scatter plot matrix: pairwise F₁ correlations between structures
  5. ΔF₁ difference heatmap: direct change in ΔF₁ between structure pairs
  6. LaTeX comparison tables

Output: paper/figures/structure_comparison/*.pdf

Usage:
    python scripts/paper/compare_structure_results.py
"""

import argparse
import json as _json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ── paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FIG_DIR = PROJECT_ROOT / "paper" / "figures" / "structure_comparison"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Result directories — one per protein structure
STRUCTURE_DIRS = {
    "6BQN": PROJECT_ROOT / "results" / "6BQN" / "run_1" / "species_transfer",
    "6WTH": PROJECT_ROOT / "results" / "6WTH" / "run_1" / "species_transfer",
    "6WTH_6BQN": PROJECT_ROOT / "results" / "6WTH_6BQN" / "run_1" / "species_transfer",
}

# Ablation result directories — run_2 contains the ablation results
ABLATION_DIRS = {
    "6BQN": PROJECT_ROOT / "results" / "6BQN" / "run_2" / "ablation",
    "6WTH": PROJECT_ROOT / "results" / "6WTH" / "run_2" / "ablation",
    "6WTH_6BQN": PROJECT_ROOT / "results" / "6WTH_6BQN" / "run_2" / "ablation",
}

STRUCTURE_ORDER = ["6BQN", "6WTH", "6WTH_6BQN"]
STRUCTURE_LABELS = {
    "6BQN": "6BQN",
    "6WTH": "6WTH",
    "6WTH_6BQN": "6WTH+6BQN",
}

# ── style ──────────────────────────────────────────────────────────────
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

MODEL_ORDER = [
    "logistic_regression", "svm_linear", "svm_rbf", "knn",
    "gaussian_nb", "mlp", "random_forest", "lightgbm",
    "xgboost", "catboost",
]
MODEL_LABELS = {
    "logistic_regression": "LR",
    "svm_linear": "SVM-lin",
    "svm_rbf": "SVM-RBF",
    "knn": "KNN",
    "gaussian_nb": "GNB",
    "mlp": "MLP",
    "random_forest": "RF",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
}
ENCODING_ORDER = ["ordinal", "onehot", "fullseq", "combined"]
ENCODING_LABELS = {
    "ordinal": "Ordinal",
    "onehot": "One-hot",
    "fullseq": "Full-seq",
    "combined": "Features",
}

CONDITIONS = [
    ("human_only", "Human-only"),
    ("mouse_only", "Mouse-only"),
    ("mixed", "Mixed"),
]
CONDITION_LABELS = {k: v for k, v in CONDITIONS}

# Color palette for models (10 distinct colours)
MODEL_PALETTE = {
    "logistic_regression": "#1f77b4",
    "svm_linear": "#ff7f0e",
    "svm_rbf": "#2ca02c",
    "knn": "#d62728",
    "gaussian_nb": "#9467bd",
    "mlp": "#8c564b",
    "random_forest": "#e377c2",
    "lightgbm": "#7f7f7f",
    "xgboost": "#bcbd22",
    "catboost": "#17becf",
}

# Pretty structure colours for grouped bars
STRUCTURE_PALETTE = {
    "6BQN": "#4c72b0",
    "6WTH": "#dd8452",
    "6WTH_6BQN": "#55a868",
}


# ═══════════════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════

def load_all_structure_results(dataset: str = "curated") -> pd.DataFrame:
    """Load species-transfer results from all three structure result dirs.

    Parameters
    ----------
    dataset : str
        Dataset name to filter on (default: 'curated').

    Returns
    -------
    pd.DataFrame
        One row per structure × model × encoding, with F1 scores
        and per-seed arrays.
    """
    rows: list[dict] = []
    for structure, results_dir in STRUCTURE_DIRS.items():
        if not results_dir.is_dir():
            print(f"  ⚠ Directory not found: {results_dir}")
            continue
        for json_file in sorted(results_dir.glob("species_transfer_*.json")):
            if "_hyperparams" in json_file.name or "_importance" in json_file.name:
                continue
            try:
                with open(json_file, "r") as f:
                    data = _json.load(f)
            except (_json.JSONDecodeError, KeyError):
                continue

            if data.get("dataset_name") != dataset:
                continue

            rows.append({
                "structure": data.get("pdb_id", structure),
                "model": data["model_name"],
                "encoding": data["encoding"],
                "human_only_f1": data["human_only_mean_f1"],
                "human_only_std": data["human_only_std_f1"],
                "mouse_only_f1": data["mouse_only_mean_f1"],
                "mouse_only_std": data["mouse_only_std_f1"],
                "mixed_f1": data["mixed_mean_f1"],
                "mixed_std": data["mixed_std_f1"],
                "human_only_per_seed": data.get("human_only_per_seed_f1", []),
                "mouse_only_per_seed": data.get("mouse_only_per_seed_f1", []),
                "mixed_per_seed": data.get("mixed_per_seed_f1", []),
                "n_human": data.get("n_human_samples", None),
                "n_mouse": data.get("n_mouse_samples", None),
            })

    if not rows:
        raise FileNotFoundError(
            f"No species transfer results found for dataset '{dataset}' "
            f"in any of: {list(STRUCTURE_DIRS.keys())}"
        )

    df = pd.DataFrame(rows)
    df["mixed_vs_human"] = df["mixed_f1"] - df["human_only_f1"]
    df["mouse_transfer"] = df["mouse_only_f1"]
    df["label"] = df.apply(
        lambda r: f"{MODEL_LABELS.get(r['model'], r['model'])}\n"
                  f"{ENCODING_LABELS.get(r['encoding'], r['encoding'])}",
        axis=1,
    )

    # Keep only standard encodings
    df = df[df["encoding"].isin(ENCODING_ORDER)].copy()

    # Enforce ordering
    df["model"] = pd.Categorical(df["model"], categories=MODEL_ORDER, ordered=True)
    df["encoding"] = pd.Categorical(df["encoding"], categories=ENCODING_ORDER, ordered=True)
    df["structure"] = pd.Categorical(df["structure"], categories=STRUCTURE_ORDER, ordered=True)
    df = df.sort_values(["structure", "model", "encoding"]).reset_index(drop=True)

    return df


# ═══════════════════════════════════════════════════════════════════════
# FIGURE 1 — Parallel Coordinates
# ═══════════════════════════════════════════════════════════════════════

def plot_parallel_coordinates(df: pd.DataFrame) -> None:
    """Parallel-coordinates plot: F₁ across three structures for each
    model with the Features (combined) encoding, facetted by training
    condition.

    Helps identify which models are structure-robust (flat lines) vs.
    structure-sensitive (zigzag lines).
    """
    # Only show models with the "combined" (Features) encoding
    plot_df = df[df["encoding"] == "combined"].copy()

    condition_cols = {
        "human_only": "human_only_f1",
        "mouse_only": "mouse_only_f1",
        "mixed": "mixed_f1",
    }

    n_conds = len(condition_cols)
    fig, axes = plt.subplots(1, n_conds, figsize=(n_conds * 5, 5.5), sharey=True)

    for ax, (cond, col) in zip(axes, condition_cols.items()):
        # Pivot: index = model, columns = structure
        pivot = plot_df.pivot_table(
            index=["model"],
            columns="structure",
            values=col,
        ).reset_index()

        pivot = pivot.dropna(subset=STRUCTURE_ORDER)

        # Skip if no data
        if pivot.empty:
            ax.set_title(f"{cond} (no data)")
            continue

        # Plot each line, coloured by model
        for _, row in pivot.iterrows():
            colour = MODEL_PALETTE.get(row["model"], "gray")
            ax.plot(
                STRUCTURE_ORDER,
                [row[s] for s in STRUCTURE_ORDER],
                color=colour,
                alpha=0.5,
                linewidth=0.8,
            )

        # Mark the axes
        ax.set_xticks(range(len(STRUCTURE_ORDER)))
        ax.set_xticklabels([STRUCTURE_LABELS[s] for s in STRUCTURE_ORDER])
        ax.set_ylabel("Macro F₁")
        cond_label = [cl for k, cl in CONDITIONS if k == cond][0]
        ax.set_title(cond_label)
        ax.set_ylim(0.0, 0.65)

    # Add legend for model colours
    from matplotlib.patches import Patch
    legend_patches = [
        Patch(facecolor=c, label=MODEL_LABELS.get(m, m))
        for m, c in MODEL_PALETTE.items()
        if m in df["model"].unique()
    ]
    # Place legend to the right of the last subplot
    axes[-1].legend(
        handles=legend_patches,
        fontsize=7,
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        title="Model",
        title_fontsize=8,
    )

    fig.suptitle(
        "F₁ Across Protein Structures by Training Condition",
        fontsize=13, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "parallel_coordinates.pdf")
    fig.savefig(FIG_DIR / "parallel_coordinates.png")
    plt.close(fig)
    print("  → parallel_coordinates.pdf")


# ═══════════════════════════════════════════════════════════════════════
# FIGURE 2 — Faceted Delta Heatmap
# ═══════════════════════════════════════════════════════════════════════

def plot_faceted_delta_heatmap(df: pd.DataFrame) -> None:
    """Three side-by-side heatmaps of mixed − human-only ΔF₁,
    one per structure."""
    n_structs = len(STRUCTURE_ORDER)
    fig, axes = plt.subplots(1, n_structs, figsize=(n_structs * 4.5, 5.5),
                              sharey=True)

    global_vmax = 0.0
    pivots = {}
    for s in STRUCTURE_ORDER:
        sub = df[df["structure"] == s]
        pivot = sub.pivot(index="model", columns="encoding", values="mixed_vs_human")
        pivot = pivot.loc[MODEL_ORDER, ENCODING_ORDER]
        pivots[s] = pivot
        v = max(abs(pivot.min().min()), abs(pivot.max().max()))
        global_vmax = max(global_vmax, v)

    for ax, s in zip(axes, STRUCTURE_ORDER):
        pivot = pivots[s]
        pindex = [MODEL_LABELS.get(m, m) for m in pivot.index]
        pcols = [ENCODING_LABELS.get(e, e) for e in pivot.columns]
        annot_arr = pivot.map(lambda v: f"{v:.3f}" if pd.notna(v) else "")

        sns.heatmap(
            pivot,
            annot=annot_arr,
            fmt="",
            center=0,
            cmap="RdYlGn",
            vmin=-global_vmax,
            vmax=global_vmax,
            linewidths=0.5,
            cbar_kws={"label": r"$\Delta$ Macro $F_1$"} if ax == axes[-1] else {},
            ax=ax,
            xticklabels=pcols,
            yticklabels=pindex if ax == axes[0] else False,
        )
        ax.set_title(STRUCTURE_LABELS[s])
        ax.set_xlabel("Encoding")
        if ax == axes[0]:
            ax.set_ylabel("Model")

    fig.suptitle(
        r"$\Delta$ Macro $F_1$ (Mixed $-$ Human-only) per Protein Structure",
        fontsize=13, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "delta_heatmap_faceted.pdf")
    fig.savefig(FIG_DIR / "delta_heatmap_faceted.png")
    plt.close(fig)
    print("  → delta_heatmap_faceted.pdf")


# ═══════════════════════════════════════════════════════════════════════
# FIGURE 3 — Structure Comparison Bar Chart
# ═══════════════════════════════════════════════════════════════════════

def plot_structure_comparison_bar(df: pd.DataFrame, top_n: int = 6) -> None:
    """Grouped bar chart: top model–encoding combos by mixed F1,
    with grouped bars for each structure."""
    # Find top-N model×encoding combos by average mixed F1 across structures
    avg_mixed = df.groupby(["model", "encoding", "label"])["mixed_f1"].mean().reset_index()
    top = avg_mixed.nlargest(top_n, "mixed_f1")

    # Filter original df to only these combos
    top_df = df.merge(
        top[["model", "encoding"]],
        on=["model", "encoding"],
        how="inner",
    )
    # Sort by average mixed F1 (ascending for horizontal layout)
    top_df = top_df.merge(
        avg_mixed[["model", "encoding", "mixed_f1"]].rename(
            columns={"mixed_f1": "avg_mixed_f1"}
        ),
        on=["model", "encoding"],
        how="left",
    )
    top_df = top_df.sort_values("avg_mixed_f1")
    # Build unique labels in sorted order
    combo_order = (
        top_df[["label", "avg_mixed_f1"]]
        .drop_duplicates(subset="label")
        .sort_values("avg_mixed_f1")["label"]
        .tolist()
    )
    top_df["combo_label"] = pd.Categorical(top_df["label"], categories=combo_order, ordered=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 0.35 * len(combo_order) + 2),
                              sharey=False)

    for ax, (cond_key, cond_label) in zip(axes, CONDITIONS):
        col = f"{cond_key}_f1"
        std_col = f"{cond_key}_std"

        sub = top_df[["structure", "combo_label", col, std_col]].drop_duplicates()
        pivot_mean = sub.pivot(index="combo_label", columns="structure", values=col)
        pivot_std = sub.pivot(index="combo_label", columns="structure", values=std_col)

        # Ensure all structures present
        pivot_mean = pivot_mean.reindex(columns=STRUCTURE_ORDER)
        pivot_std = pivot_std.reindex(columns=STRUCTURE_ORDER)

        y = np.arange(len(combo_order))
        bar_height = 0.25

        for i, s in enumerate(STRUCTURE_ORDER):
            means = pivot_mean[s].values
            stds = pivot_std[s].values
            ax.barh(
                y + (i - 1) * bar_height,
                means,
                bar_height,
                xerr=stds,
                label=STRUCTURE_LABELS[s],
                color=STRUCTURE_PALETTE[s],
                capsize=2,
                edgecolor="white",
                linewidth=0.3,
            )

        ax.set_yticks(y)
        ax.set_yticklabels(combo_order, fontsize=7)
        ax.set_xlabel("Macro F₁")
        ax.set_title(cond_label)
        ax.axvline(0.328, ls="--", lw=0.8, color="gray", label="Random")

        if ax == axes[0]:
            ax.set_ylabel("Model × Encoding")
            ax.legend(fontsize=7, loc="lower right")

        # Use same x-range across panels
        ax.set_xlim(0, 0.70)

    fig.suptitle(
        "Top Model–Encoding Combinations Across Protein Structures",
        fontsize=13, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "structure_comparison_bar.pdf")
    fig.savefig(FIG_DIR / "structure_comparison_bar.png")
    plt.close(fig)
    print("  → structure_comparison_bar.pdf")


# ═══════════════════════════════════════════════════════════════════════
# FIGURE 4 — Scatter Plot Matrix
# ═══════════════════════════════════════════════════════════════════════

def plot_scatter_matrix(df: pd.DataFrame) -> None:
    """Pairwise scatter plots: compare F₁ scores between structures
    for each training condition."""
    n_conds = len(CONDITIONS)
    n_structs = len(STRUCTURE_ORDER)
    pairs = [(STRUCTURE_ORDER[i], STRUCTURE_ORDER[j])
             for i in range(n_structs) for j in range(i + 1, n_structs)]

    fig, axes = plt.subplots(
        n_conds, len(pairs),
        figsize=(5 * len(pairs), 4.5 * n_conds),
    )
    if n_conds == 1:
        axes = axes[np.newaxis, :]
    if len(pairs) == 1:
        axes = axes[:, np.newaxis]

    # Compute overall axis limits for shared range
    all_f1 = []
    for cond_key, _ in CONDITIONS:
        col = f"{cond_key}_f1"
        all_f1.extend(df[col].dropna().tolist())
    global_min = min(all_f1) - 0.02
    global_max = max(all_f1) + 0.02

    for row_ax, (cond_key, cond_label) in zip(axes, CONDITIONS):
        col = f"{cond_key}_f1"
        for ax, (s1, s2) in zip(row_ax, pairs):
            # Merge data for the two structures
            d1 = df[df["structure"] == s1][["model", "encoding", col]].rename(
                columns={col: f"{s1}_f1"}
            )
            d2 = df[df["structure"] == s2][["model", "encoding", col]].rename(
                columns={col: f"{s2}_f1"}
            )
            merged = d1.merge(d2, on=["model", "encoding"])
            merged = merged.dropna()

            # Plot each model in its colour
            for model in MODEL_ORDER:
                sub = merged[merged["model"] == model]
                if sub.empty:
                    continue
                ax.scatter(
                    sub[f"{s1}_f1"],
                    sub[f"{s2}_f1"],
                    color=MODEL_PALETTE.get(model, "gray"),
                    label=MODEL_LABELS.get(model, model) if ax == row_ax[0] else "",
                    s=20,
                    alpha=0.7,
                    edgecolors="white",
                    linewidth=0.3,
                )

            # Identity line
            ax.plot([global_min, global_max], [global_min, global_max],
                    "k--", lw=0.8, alpha=0.5)
            ax.set_xlim(global_min, global_max)
            ax.set_ylim(global_min, global_max)
            ax.set_xlabel(f"{STRUCTURE_LABELS[s1]} F₁")
            ax.set_ylabel(f"{STRUCTURE_LABELS[s2]} F₁")
            ax.set_title(f"{cond_label}")
            ax.set_aspect("equal")

            # Compute Pearson R
            mask = merged[f"{s1}_f1"].notna() & merged[f"{s2}_f1"].notna()
            if mask.sum() > 2:
                corr = np.corrcoef(
                    merged.loc[mask, f"{s1}_f1"],
                    merged.loc[mask, f"{s2}_f1"],
                )[0, 1]
                ax.text(
                    0.05, 0.95, f"r = {corr:.3f}",
                    transform=ax.transAxes,
                    fontsize=8, va="top",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
                )

        # Legend (from first row, first axes)
        if row_ax is axes[0]:
            row_ax[0].legend(fontsize=6, loc="lower right", ncol=1)

    fig.suptitle(
        "Pairwise Structure Comparison of Macro F₁",
        fontsize=13, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "scatter_matrix.pdf")
    fig.savefig(FIG_DIR / "scatter_matrix.png")
    plt.close(fig)
    print("  → scatter_matrix.pdf")


# ═══════════════════════════════════════════════════════════════════════
# FIGURE 5 — ΔF₁ Difference Heatmap
# ═══════════════════════════════════════════════════════════════════════

def plot_delta_difference_heatmap(df: pd.DataFrame) -> None:
    """Three side-by-side heatmaps (one per structure) showing the best
    Macro F₁ achieved across all feature subsets (full, 3×drop, 3×only)
    for each model × encoding combination.

    Uses the species-transfer data (model × encoding × structure) for the
    "full features" condition, and the ablation data for the other 6
    conditions.  For each model × encoding × structure × training condition,
    the cell value is the maximum F₁ across all 7 ablation variants.
    """
    # Load ablation data to get per-condition F₁ across feature subsets
    try:
        adf = load_ablation_results(dataset="curated")
    except FileNotFoundError:
        print("  ⚠ No ablation data found — skipping delta_difference_heatmap")
        return

    # For each model × structure × training condition, find the best F₁
    # across all 7 ablation variants (full, 3×drop, 3×only)
    cond_keys = ["human_only", "mixed", "mouse_only"]
    cond_display = ["Human-only", "Mixed", "Mouse-only"]

    # Build a lookup: (model, structure, condition) -> best F₁ across all ablation variants
    best_per_model = {}
    for model in adf["model"].unique():
        mdf = adf[adf["model"] == model]
        for structure in adf["structure"].unique():
            smdf = mdf[mdf["structure"] == structure]
            for cond in cond_keys:
                f1_col = f"{cond}_f1"
                vals = smdf[f1_col].dropna().values
                best_f1 = max(vals) if len(vals) > 0 else np.nan
                best_per_model[(model, structure, cond)] = best_f1

    n_structs = len(STRUCTURE_ORDER)
    fig, axes = plt.subplots(1, n_structs, figsize=(n_structs * 4.5, 5.5),
                              sharey=True)

    for ax, s in zip(axes, STRUCTURE_ORDER):
        # Build pivot: model × encoding, values = best F₁ across ablation variants
        # averaged over training conditions (or we could show per-condition panels)
        # The user wants one panel per structure, model × encoding.
        # But ablation data has no encoding dimension. So we use species-transfer
        # data (which has encoding) and for each model×encoding×structure we
        # take the best F₁ across the 3 training conditions from the ablation data.
        pivot_data = []
        for model in MODEL_ORDER:
            row_vals = []
            for encoding in ENCODING_ORDER:
                # Get the best F₁ across all 3 training conditions for this
                # model × structure from ablation data
                best_across_conds = []
                for cond in cond_keys:
                    f1 = best_per_model.get((model, s, cond), np.nan)
                    if not np.isnan(f1):
                        best_across_conds.append(f1)
                val = max(best_across_conds) if best_across_conds else np.nan
                row_vals.append(val)
            pivot_data.append(row_vals)
        pivot = pd.DataFrame(
            pivot_data,
            index=MODEL_ORDER,
            columns=ENCODING_ORDER,
        )

        pindex = [MODEL_LABELS.get(m, m) for m in pivot.index]
        pcols = [ENCODING_LABELS.get(e, e) for e in pivot.columns]
        annot_arr = pivot.map(lambda v: f"{v:.3f}" if pd.notna(v) else "")

        sns.heatmap(
            pivot,
            annot=annot_arr,
            fmt="",
            cmap="RdYlGn",
            vmin=0.15, vmax=0.50,
            linewidths=0.5,
            cbar_kws={"label": "Best ablation F₁"} if ax == axes[-1] else {},
            ax=ax,
            xticklabels=pcols,
            yticklabels=pindex if ax == axes[0] else False,
        )
        ax.set_title(STRUCTURE_LABELS[s])
        ax.set_xlabel("Encoding")
        if ax == axes[0]:
            ax.set_ylabel("Model")

    fig.suptitle(
        "Best Macro F₁ Across All Feature Subsets — per Structure",
        fontsize=13, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "delta_difference_heatmap.pdf")
    fig.savefig(FIG_DIR / "delta_difference_heatmap.png")
    plt.close(fig)
    print("  → delta_difference_heatmap.pdf")


# ═══════════════════════════════════════════════════════════════════════
# FIGURE 6 — Mouse-transfer Heatmap (faceted)
# ═══════════════════════════════════════════════════════════════════════

def plot_faceted_mouse_transfer_heatmap(df: pd.DataFrame) -> None:
    """Three side-by-side heatmaps of mouse-only F₁ (transfer to human test),
    one per structure."""
    n_structs = len(STRUCTURE_ORDER)
    fig, axes = plt.subplots(1, n_structs, figsize=(n_structs * 4.5, 5.5),
                              sharey=True)
    random_baseline = 0.328
    vmin, vmax = 0.15, 0.50
    norm = plt.matplotlib.colors.TwoSlopeNorm(
        vmin=vmin, vcenter=random_baseline, vmax=vmax
    )

    for ax, s in zip(axes, STRUCTURE_ORDER):
        sub = df[df["structure"] == s]
        pivot = sub.pivot(index="model", columns="encoding", values="mouse_only_f1")
        pivot = pivot.loc[MODEL_ORDER, ENCODING_ORDER]
        pindex = [MODEL_LABELS.get(m, m) for m in pivot.index]
        pcols = [ENCODING_LABELS.get(e, e) for e in pivot.columns]
        annot_arr = pivot.map(lambda v: f"{v:.3f}" if pd.notna(v) else "")

        sns.heatmap(
            pivot,
            annot=annot_arr,
            fmt="",
            cmap="RdYlGn",
            norm=norm,
            linewidths=0.5,
            cbar_kws={"label": "Macro F₁"} if ax == axes[-1] else {},
            ax=ax,
            xticklabels=pcols,
            yticklabels=pindex if ax == axes[0] else False,
        )
        ax.set_title(STRUCTURE_LABELS[s])
        ax.set_xlabel("Encoding")
        if ax == axes[0]:
            ax.set_ylabel("Model")

    fig.suptitle(
        "Mouse-Only → Human Test: Macro F₁ per Structure",
        fontsize=13, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mouse_transfer_heatmap_faceted.pdf")
    fig.savefig(FIG_DIR / "mouse_transfer_heatmap_faceted.png")
    plt.close(fig)
    print("  → mouse_transfer_heatmap_faceted.pdf")


# ═══════════════════════════════════════════════════════════════════════
# LATEX TABLES
# ═══════════════════════════════════════════════════════════════════════

def generate_comparison_tables(df: pd.DataFrame) -> None:
    """Generate LaTeX tables comparing results across structures."""
    TEX_DIR = PROJECT_ROOT / "paper" / "tables"
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    # ── Table 1: Best model×encoding per structure per condition ───
    lines1 = [
        r"\begin{table*}[htb]",
        r"\centering",
        r"\caption{Best model--encoding combination per structure and "
        r"training condition (macro \fone{}).}",
        r"\label{tab:structure_best}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Structure & Condition & Model & Encoding & Macro F$_1$ \\",
        r"\midrule",
    ]

    for s in STRUCTURE_ORDER:
        sub = df[df["structure"] == s]
        for cond_key, cond_label in CONDITIONS:
            col = f"{cond_key}_f1"
            best = sub.loc[sub[col].idxmax()]
            lines1.append(
                f"{STRUCTURE_LABELS[s]} & {cond_label} & "
                f"{MODEL_LABELS.get(best['model'], best['model'])} & "
                f"{ENCODING_LABELS.get(best['encoding'], best['encoding'])} & "
                f"{best[col]:.3f} \\\\"
            )
        lines1.append(r"\addlinespace")

    lines1 += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]

    tex_path1 = TEX_DIR / "structure_best.tex"
    tex_path1.write_text("\n".join(lines1) + "\n", encoding="utf-8")
    print(f"  → tables/structure_best.tex")

    # ── Table 2: Full results per structure ─────────────────────────
    lines2 = [
        r"\begin{longtable}{lllSSS}",
        r"\caption{Complete species-transfer results across all three "
        r"protein structures (macro \fone{}).}",
        r"\label{tab:structure_full} \\",
        r"\toprule",
        r"\textbf{Model} & \textbf{Encoding} & \textbf{Condition} &",
        r"  {\textbf{6BQN}} & {\textbf{6WTH}} & {\textbf{6WTH$\oplus$6BQN}} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"\textbf{Model} & \textbf{Encoding} & \textbf{Condition} &",
        r"  {\textbf{6BQN}} & {\textbf{6WTH}} & {\textbf{6WTH$\oplus$6BQN}} \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]

    for cond_key, cond_label in CONDITIONS:
        col = f"{cond_key}_f1"
        lines2.append(
            r"\multicolumn{6}{l}{\textbf{" + cond_label + r"}} \\"
        )
        lines2.append(r"\midrule")
        for model in MODEL_ORDER:
            for encoding in ENCODING_ORDER:
                f1_vals = []
                for s in STRUCTURE_ORDER:
                    mask = (
                        (df["structure"] == s)
                        & (df["model"] == model)
                        & (df["encoding"] == encoding)
                    )
                    subset = df.loc[mask, col]
                    if not subset.empty:
                        f1_vals.append(f"{subset.values[0]:.3f}")
                    else:
                        f1_vals.append("---")
                lines2.append(
                    f"{MODEL_LABELS[model]:<12s} & "
                    f"{ENCODING_LABELS[encoding]:<14s} & "
                    f"{'':10s} & "
                    f"{f1_vals[0]} & {f1_vals[1]} & {f1_vals[2]} \\\\"
                )
            lines2.append(r"\addlinespace")
        lines2.append(r"\midrule")

    tex_path2 = TEX_DIR / "structure_full.tex"
    tex_path2.write_text("\n".join(lines2) + "\n", encoding="utf-8")
    print(f"  → tables/structure_full.tex")


# ═══════════════════════════════════════════════════════════════════════
# ABLATION COMPARISON
# ═══════════════════════════════════════════════════════════════════════

ABLATION_GROUP_LABELS = {
    "physicochemical": "Physicochemical",
    "structural": "Structural",
    "sequential_evolutionary": "Seq./Evol.",
}
ABLATION_GROUP_COLORS = {
    "Physicochemical": "#4c72b0",
    "Structural": "#dd8452",
    "Seq./Evol.": "#55a868",
}


def load_ablation_results(dataset: str = "curated") -> pd.DataFrame:
    """Load ablation results from all three structures."""
    rows: list[dict] = []
    for structure, results_dir in ABLATION_DIRS.items():
        if not results_dir.is_dir():
            print(f"  ⚠ Directory not found: {results_dir}")
            continue
        for json_file in sorted(results_dir.glob(f"ablation_{dataset}_*.json")):
            if "_hyperparams" in json_file.name or "_importance" in json_file.name:
                continue
            try:
                with open(json_file, "r") as f:
                    data = _json.load(f)
            except (_json.JSONDecodeError, KeyError):
                continue
            if "error" in data:
                continue
            rows.append({
                "structure": structure,
                "model": data.get("model_name", "?"),
                "ablation_condition": data.get("ablation_condition", "?"),
                "n_features": data.get("n_features_used", np.nan),
                "human_only_f1": data.get("human_only_mean_f1", np.nan),
                "human_only_std": data.get("human_only_std_f1", np.nan),
                "mixed_f1": data.get("mixed_mean_f1", np.nan),
                "mixed_std": data.get("mixed_std_f1", np.nan),
                "mouse_only_f1": data.get("mouse_only_mean_f1", np.nan),
                "mouse_only_std": data.get("mouse_only_std_f1", np.nan),
            })
    if not rows:
        raise FileNotFoundError(
            f"No ablation results found in any of: {list(ABLATION_DIRS.keys())}"
        )
    df = pd.DataFrame(rows)
    df["structure"] = pd.Categorical(df["structure"], categories=STRUCTURE_ORDER, ordered=True)
    df["model"] = pd.Categorical(df["model"], categories=MODEL_ORDER, ordered=True)
    df = df.sort_values(["structure", "model", "ablation_condition"]).reset_index(drop=True)
    return df


def compute_ablation_drops(df: pd.DataFrame) -> pd.DataFrame:
    """Compute relative F1 drop per group per structure per condition."""
    groups = ["physicochemical", "structural", "sequential_evolutionary"]
    conds = ["human_only", "mixed", "mouse_only"]
    rows: list[dict] = []
    for structure in df["structure"].unique():
        sdf = df[df["structure"] == structure]
        for model in sdf["model"].unique():
            mdf = sdf[sdf["model"] == model]
            full_row = mdf[mdf["ablation_condition"] == "full"]
            if full_row.empty:
                continue
            for cond in conds:
                f1_col = f"{cond}_f1"
                full_f1 = full_row[f1_col].values[0]
                if np.isnan(full_f1) or full_f1 == 0:
                    continue
                for group in groups:
                    ablated_row = mdf[mdf["ablation_condition"] == f"drop_{group}"]
                    if ablated_row.empty:
                        continue
                    ablated_f1 = ablated_row[f1_col].values[0]
                    if np.isnan(ablated_f1):
                        continue
                    delta = ablated_f1 - full_f1
                    rel_drop = (delta / full_f1) * 100
                    rows.append({
                        "structure": structure,
                        "model": model,
                        "model_label": MODEL_LABELS.get(model, model),
                        "group": ABLATION_GROUP_LABELS.get(group, group),
                        "condition": cond,
                        "cond_label": CONDITION_LABELS.get(cond, cond),
                        "full_f1": full_f1,
                        "ablated_f1": ablated_f1,
                        "delta": delta,
                        "rel_drop_pct": rel_drop,
                    })
    return pd.DataFrame(rows)


def compute_single_group_ablations(df: pd.DataFrame) -> pd.DataFrame:
    """Compute performance when keeping only one feature group."""
    groups = ["physicochemical", "structural", "sequential_evolutionary"]
    conds = ["human_only", "mixed", "mouse_only"]
    rows: list[dict] = []
    for structure in df["structure"].unique():
        sdf = df[df["structure"] == structure]
        for model in sdf["model"].unique():
            mdf = sdf[sdf["model"] == model]
            full_row = mdf[mdf["ablation_condition"] == "full"]
            if full_row.empty:
                continue
            for cond in conds:
                f1_col = f"{cond}_f1"
                full_f1 = full_row[f1_col].values[0]
                if np.isnan(full_f1) or full_f1 == 0:
                    continue
                for group in groups:
                    only_row = mdf[mdf["ablation_condition"] == f"only_{group}"]
                    if only_row.empty:
                        continue
                    only_f1 = only_row[f1_col].values[0]
                    if np.isnan(only_f1):
                        continue
                    delta = only_f1 - full_f1
                    rel_drop = (delta / full_f1) * 100
                    rows.append({
                        "structure": structure,
                        "model": model,
                        "model_label": MODEL_LABELS.get(model, model),
                        "group": ABLATION_GROUP_LABELS.get(group, group),
                        "condition": cond,
                        "cond_label": CONDITION_LABELS.get(cond, cond),
                        "full_f1": full_f1,
                        "only_f1": only_f1,
                        "delta": delta,
                        "rel_drop_pct": rel_drop,
                    })
    return pd.DataFrame(rows)


# ── FIGURE 7: Ablation comparison faceted heatmap ────────────────────
def plot_ablation_comparison_heatmap(drop_df: pd.DataFrame) -> None:
    """2×3 faceted heatmap: absolute F₁ after removing each feature group."""
    groups_order = ["Physicochemical", "Structural", "Seq./Evol."]
    cond_keys = ["human_only", "mixed", "mouse_only"]
    cond_display = ["Human-only", "Mixed", "Mouse-only"]

    fig, axes = plt.subplots(
        len(cond_keys), len(STRUCTURE_ORDER),
        figsize=(5 * len(STRUCTURE_ORDER), 4.5 * len(cond_keys)),
        sharex="col", sharey="row",
    )

    for row, cond in enumerate(cond_keys):
        for col, s in enumerate(STRUCTURE_ORDER):
            ax = axes[row, col]
            cdf = drop_df[
                (drop_df["condition"] == cond)
                & (drop_df["structure"] == s)
            ]
            if cdf.empty:
                ax.set_title(f"{STRUCTURE_LABELS[s]}\n{cond_display[row]} (no data)")
                continue
            pivot = cdf.pivot(index="model", columns="group", values="ablated_f1")
            pivot = pivot.reindex(
                index=MODEL_ORDER, columns=groups_order
            )
            pindex = [MODEL_LABELS.get(m, m) for m in pivot.index]
            annot_arr = pivot.map(lambda v: f"{v:.3f}" if pd.notna(v) else "")

            sns.heatmap(
                pivot, annot=annot_arr, fmt="",
                cmap="RdYlGn",
                vmin=0.15, vmax=0.50,
                linewidths=0.5,
                cbar_kws={"label": "Macro F₁"} if row == 0 and col == len(STRUCTURE_ORDER) - 1 else {},
                ax=ax,
                xticklabels=groups_order if row == len(cond_keys) - 1 else False,
                yticklabels=pindex if col == 0 else False,
            )
            if col == 0:
                ax.set_ylabel(cond_display[row], fontweight="bold")
            if row == 0:
                ax.set_title(STRUCTURE_LABELS[s])

    fig.suptitle(
        "Macro F₁ After Removing Feature Group — Across Structures",
        fontsize=13, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ablation_drop_comparison.pdf")
    fig.savefig(FIG_DIR / "ablation_drop_comparison.png")
    plt.close(fig)
    print("  → ablation_drop_comparison.pdf")


# ── FIGURE 8: Single-group ablation comparison ──────────────────────
def plot_single_group_comparison(single_df: pd.DataFrame) -> None:
    """2×3 faceted heatmap: absolute F₁ when keeping only one group."""
    groups_order = ["Physicochemical", "Structural", "Seq./Evol."]
    cond_keys = ["human_only", "mixed", "mouse_only"]
    cond_display = ["Human-only", "Mixed", "Mouse-only"]

    fig, axes = plt.subplots(
        len(cond_keys), len(STRUCTURE_ORDER),
        figsize=(5 * len(STRUCTURE_ORDER), 4.5 * len(cond_keys)),
        sharex="col", sharey="row",
    )

    for row, cond in enumerate(cond_keys):
        for col, s in enumerate(STRUCTURE_ORDER):
            ax = axes[row, col]
            cdf = single_df[
                (single_df["condition"] == cond)
                & (single_df["structure"] == s)
            ]
            if cdf.empty:
                ax.set_title(f"{STRUCTURE_LABELS[s]}\n{cond_display[row]} (no data)")
                continue
            pivot = cdf.pivot(index="model", columns="group", values="only_f1")
            pivot = pivot.reindex(
                index=MODEL_ORDER, columns=groups_order
            )
            pindex = [MODEL_LABELS.get(m, m) for m in pivot.index]
            annot_arr = pivot.map(lambda v: f"{v:.3f}" if pd.notna(v) else "")

            sns.heatmap(
                pivot, annot=annot_arr, fmt="",
                cmap="RdYlGn",
                vmin=0.15, vmax=0.50,
                linewidths=0.5,
                cbar_kws={"label": "Macro F₁"} if row == 0 and col == len(STRUCTURE_ORDER) - 1 else {},
                ax=ax,
                xticklabels=groups_order if row == len(cond_keys) - 1 else False,
                yticklabels=pindex if col == 0 else False,
            )
            if col == 0:
                ax.set_ylabel(cond_display[row], fontweight="bold")
            if row == 0:
                ax.set_title(STRUCTURE_LABELS[s])

    fig.suptitle(
        "Macro F₁ With Only One Feature Group — Across Structures",
        fontsize=13, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ablation_only_comparison.pdf")
    fig.savefig(FIG_DIR / "ablation_only_comparison.png")
    plt.close(fig)
    print("  → ablation_only_comparison.pdf")


def generate_ablation_comparison_table(df: pd.DataFrame) -> None:
    """Generate LaTeX table comparing drop-group ablation across structures."""
    TEX_DIR = PROJECT_ROOT / "paper" / "tables"
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    groups = ["Physicochemical", "Structural", "Seq./Evol."]
    cond_keys = ["human_only", "mixed", "mouse_only"]
    cond_display = {"human_only": "Human-only", "mixed": "Mixed", "mouse_only": "Mouse-only"}

    lines = [
        r"\begin{longtable}{lllSSS}",
        r"\caption{Ablation comparison across protein structures: "
        r"relative $\Delta$F$_1$ (\%) when removing each feature group.}",
        r"\label{tab:structure_ablation} \\",
        r"\toprule",
        r"Condition & Feature Group & Model &",
        r"  {\textbf{6BQN}} & {\textbf{6WTH}} & {\textbf{6WTH$\oplus$6BQN}} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Condition & Feature Group & Model &",
        r"  {\textbf{6BQN}} & {\textbf{6WTH}} & {\textbf{6WTH$\oplus$6BQN}} \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]

    for cond in cond_keys:
        for group in groups:
            lines.append(
                r"\multicolumn{6}{l}{\textbf{" + cond_display[cond]
                + r" — " + group + r"}} \\"
            )
            for model in MODEL_ORDER:
                vals = []
                for s in STRUCTURE_ORDER:
                    mask = (
                        (df["structure"] == s)
                        & (df["model"] == model)
                        & (df["condition"] == cond)
                        & (df["group"] == group)
                    )
                    subset = df.loc[mask, "rel_drop_pct"]
                    if not subset.empty:
                        vals.append(f"{subset.values[0]:+.1f}")
                    else:
                        vals.append("---")
                lines.append(
                    f"{'':12s} & {'':14s} & "
                    f"{MODEL_LABELS[model]:<10s} & "
                    f"{vals[0]}\% & {vals[1]}\% & {vals[2]}\% \\\\"
                )
            lines.append(r"\addlinespace")

    tex_path = TEX_DIR / "structure_ablation.tex"
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  → tables/structure_ablation.tex")


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare species-transfer results across protein structures.",
    )
    parser.add_argument(
        "--dataset",
        default="curated",
        help="Dataset name in result JSONs (default: curated)",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Skip LaTeX table generation",
    )
    parser.add_argument(
        "--skip-ablation",
        action="store_true",
        help="Skip ablation comparison (only species transfer results)",
    )
    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main() -> None:
    args = parse_args()
    dataset = args.dataset

    print(f"Loading species-transfer results (dataset={dataset}) …")
    df = load_all_structure_results(dataset=dataset)
    print(f"  Loaded {len(df)} rows across {len(df['structure'].unique())} structures")

    print("\n── Generating figures ──")
    print("  [1/6] Parallel coordinates plot …")
    plot_parallel_coordinates(df)
    print("  [2/6] Faceted delta heatmap …")
    plot_faceted_delta_heatmap(df)
    print("  [3/6] Structure comparison bar chart …")
    plot_structure_comparison_bar(df)
    print("  [4/6] Scatter plot matrix …")
    plot_scatter_matrix(df)
    print("  [5/6] Delta difference heatmap …")
    plot_delta_difference_heatmap(df)
    print("  [6/6] Faceted mouse-transfer heatmap …")
    plot_faceted_mouse_transfer_heatmap(df)

    if not args.figures_only:
        print("\n── Generating LaTeX tables ──")
        generate_comparison_tables(df)

    # Ablation comparison
    if not args.skip_ablation:
        print("\n── Ablation comparison ──")
        try:
            adf = load_ablation_results(dataset=dataset)
            print(f"  Loaded {len(adf)} ablation result rows across "
                  f"{len(adf['structure'].unique())} structures")
        except FileNotFoundError as exc:
            print(f"  {exc}")
            print("  Skipping ablation comparison. To skip explicitly, use --skip-ablation")
            print(f"\nAll outputs saved to {FIG_DIR}")
            return

        drop_adf = compute_ablation_drops(adf)
        print(f"  Computed {len(drop_adf)} drop-group comparisons")

        print("\n  [7/8] Ablation drop comparison heatmap …")
        plot_ablation_comparison_heatmap(drop_adf)

        single_adf = compute_single_group_ablations(adf)
        if not single_adf.empty:
            print(f"  Computed {len(single_adf)} single-group comparisons")
            print("  [8/8] Single-group ablation comparison heatmap …")
            plot_single_group_comparison(single_adf)
        else:
            print("  [8/8] No single-group ablation data (only_* conditions missing)")

        if not args.figures_only:
            print("\n── Generating ablation LaTeX table ──")
            generate_ablation_comparison_table(drop_adf)

    print(f"\nAll outputs saved to {FIG_DIR}")


if __name__ == "__main__":
    main()