#!/usr/bin/env python3
# %%
"""
Generate publication-quality figures for the ENaC VEP paper.

Reads results/species_transfer/species_transfer_summary.csv and creates:
  1. Heatmap of Δ macro F1 (mixed − human-only) for all model×encoding
  2. Grouped bar chart of top models across training conditions
  3. Encoding comparison panel (box/strip plot per encoding)

Output: paper/figures/*.pdf

Usage:
    python scripts/generate_paper_figures.py
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ── paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_CSV = PROJECT_ROOT / "results" / "species_transfer" / "species_transfer_summary.csv"
FIG_DIR = PROJECT_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── style ──────────────────────────────────────────────────────────────
sns.set_context("paper", font_scale=1.2)
sns.set_style("whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

# Pretty labels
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
ENCODING_ORDER = [
    "ordinal", "onehot", "fullseq", "combined",
]
ENCODING_LABELS = {
    "ordinal": "Ordinal",
    "onehot": "One-hot",
    "fullseq": "Full-seq",
    "combined": "Combined",
}

# ── load data ──────────────────────────────────────────────────────────
df = pd.read_csv(RESULTS_CSV)
print(f"Loaded {len(df)} rows from {RESULTS_CSV.name}")

# Keep only the four encodings used in the paper
df = df[df["encoding"].isin(ENCODING_ORDER)].copy()
print(f"Filtered to {len(df)} rows (4 encodings)")

# Ensure ordering
df["model"] = pd.Categorical(df["model"], categories=MODEL_ORDER, ordered=True)
df["encoding"] = pd.Categorical(df["encoding"], categories=ENCODING_ORDER, ordered=True)
df = df.sort_values(["model", "encoding"]).reset_index(drop=True)


# %% ── Figure 1: Delta heatmap ────────────────────────────────────────
def plot_delta_heatmap(df: pd.DataFrame) -> None:
    """Heatmap of mixed − human-only macro F1 for every model×encoding."""
    pivot = df.pivot(index="model", columns="encoding", values="mixed_vs_human")
    pivot = pivot.loc[MODEL_ORDER, ENCODING_ORDER]
    pivot.index = [MODEL_LABELS[m] for m in pivot.index]
    pivot.columns = [ENCODING_LABELS[e] for e in pivot.columns]

    fig, ax = plt.subplots(figsize=(7, 5))
    vmax = max(abs(pivot.values.min()), abs(pivot.values.max()))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        center=0,
        cmap="RdYlGn",
        vmin=-vmax,
        vmax=vmax,
        linewidths=0.5,
        cbar_kws={"label": r"$\Delta$ Macro $F_1$"},
        ax=ax,
    )
    ax.set_xlabel("Encoding")
    ax.set_ylabel("Model")
    ax.set_title(r"$\Delta$ Macro $F_1$ (Mixed $-$ Human-only)")
    fig.savefig(FIG_DIR / "delta_heatmap.pdf")
    fig.savefig(FIG_DIR / "delta_heatmap.png")
    plt.close(fig)
    print("  → delta_heatmap.pdf")


# %% ── Figure 2: Grouped bar chart of top models ──────────────────────
def plot_top_models_bar(df: pd.DataFrame, top_n: int = 6) -> None:
    """Grouped bar chart: top model-encoding combos across conditions."""
    # Select top_n by mixed F1
    top = df.nlargest(top_n, "mixed_f1").copy()
    top["label"] = top.apply(
        lambda r: f"{MODEL_LABELS[r['model']]}\n{ENCODING_LABELS[r['encoding']]}",
        axis=1,
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(top))
    width = 0.25

    colors = ["#4c72b0", "#dd8452", "#55a868"]
    for i, (col, std_col, label, color) in enumerate([
        ("human_only_f1", "human_only_std", "Human-only", colors[0]),
        ("mouse_only_f1", "mouse_only_std", "Mouse-only", colors[1]),
        ("mixed_f1", "mixed_std", "Mixed", colors[2]),
    ]):
        ax.bar(
            x + i * width,
            top[col].values,
            width,
            yerr=top[std_col].values,
            label=label,
            color=color,
            capsize=3,
            edgecolor="white",
            linewidth=0.5,
        )

    # Baselines
    ax.axhline(0.328, ls="--", lw=0.8, color="gray", label="Random baseline")
    ax.axhline(0.206, ls=":", lw=0.8, color="gray", label="Majority baseline")

    ax.set_xticks(x + width)
    ax.set_xticklabels(top["label"].values, fontsize=8)
    ax.set_ylabel(r"Macro $F_1$")
    ax.set_ylim(0, 0.65)
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    ax.set_title("Top Model–Encoding Combinations by Training Condition")
    fig.savefig(FIG_DIR / "top_models_bar.pdf")
    fig.savefig(FIG_DIR / "top_models_bar.png")
    plt.close(fig)
    print("  → top_models_bar.pdf")


# %% ── Figure 3: Encoding comparison ──────────────────────────────────
def plot_encoding_comparison(df: pd.DataFrame) -> None:
    """Strip/box plot of mixed F1 grouped by encoding."""
    plot_df = df.copy()
    plot_df["encoding_label"] = plot_df["encoding"].map(ENCODING_LABELS)
    plot_df["encoding_label"] = pd.Categorical(
        plot_df["encoding_label"],
        categories=[ENCODING_LABELS[e] for e in ENCODING_ORDER],
        ordered=True,
    )

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    conditions = [
        ("human_only_f1", "Human-only"),
        ("mouse_only_f1", "Mouse-only"),
        ("mixed_f1", "Mixed"),
    ]

    for ax, (col, title) in zip(axes, conditions):
        sns.boxplot(
            data=plot_df, x="encoding_label", y=col,
            ax=ax, color="lightblue", fliersize=0, width=0.5,
        )
        sns.stripplot(
            data=plot_df, x="encoding_label", y=col,
            ax=ax, color="black", size=4, alpha=0.6, jitter=0.15,
        )
        ax.axhline(0.328, ls="--", lw=0.8, color="gray")
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel(r"Macro $F_1$" if ax == axes[0] else "")
        ax.tick_params(axis="x", rotation=35)

    fig.suptitle("Encoding Performance Across Training Conditions", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "encoding_comparison.pdf")
    fig.savefig(FIG_DIR / "encoding_comparison.png")
    plt.close(fig)
    print("  → encoding_comparison.pdf")


# %% ── Figure 4: Mouse transfer heatmap ──────────────────────────────
def plot_mouse_transfer_heatmap(df: pd.DataFrame) -> None:
    """Heatmap of mouse-only F1 on human test folds."""
    pivot = df.pivot(index="model", columns="encoding", values="mouse_only_f1")
    pivot = pivot.loc[MODEL_ORDER, ENCODING_ORDER]
    pivot.index = [MODEL_LABELS[m] for m in pivot.index]
    pivot.columns = [ENCODING_LABELS[e] for e in pivot.columns]

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        vmin=0.15,
        vmax=0.50,
        linewidths=0.5,
        cbar_kws={"label": r"Macro $F_1$"},
        ax=ax,
    )
    ax.set_xlabel("Encoding")
    ax.set_ylabel("Model")
    ax.set_title(r"Mouse-Only $\rightarrow$ Human Test: Macro $F_1$")
    fig.savefig(FIG_DIR / "mouse_transfer_heatmap.pdf")
    fig.savefig(FIG_DIR / "mouse_transfer_heatmap.png")
    plt.close(fig)
    print("  → mouse_transfer_heatmap.pdf")


# %% ── LaTeX table: top results ──────────────────────────────────────
def generate_top_results_table(df: pd.DataFrame, top_n: int = 5) -> None:
    """Generate LaTeX table with top results + largest Δ rows."""
    TEX_DIR = PROJECT_ROOT / "paper" / "tables"
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    # Top by mixed F1
    top_mixed = df.nlargest(top_n, "mixed_f1")
    # Top by delta (mixed − human)
    top_delta = df.nlargest(3, "mixed_vs_human")

    lines = [
        r"\begin{table*}[htb]",
        r"\centering",
        r"\caption{Top five model--encoding combinations by macro \fone{}",
        r"  for each training condition, evaluated on human test folds.",
        r"  $\Delta = \text{mixed} - \text{human-only}$.",
        r"  Baselines: random = 0.328, majority = 0.206.}",
        r"\label{tab:top_results}",
        r"\sisetup{round-mode=places, round-precision=3}",
        r"\begin{tabular}{llSSS[round-precision=3]S}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Encoding} &",
        r"  {\textbf{Human-only}} & {\textbf{Mouse-only}} &",
        r"  {\textbf{Mixed}} & {$\boldsymbol{\Delta}$} \\",
        r"\midrule",
    ]

    def _fmt_row(row: pd.Series) -> str:
        m = MODEL_LABELS[row["model"]]
        e = ENCODING_LABELS[row["encoding"]]
        delta_str = f"{row['mixed_vs_human']:+.3f}"
        return (
            f"{m:<12s} & {e:<14s} & "
            f"{row['human_only_f1']:.3f} & "
            f"{row['mouse_only_f1']:.3f} & "
            f"{row['mixed_f1']:.3f} & "
            f"{delta_str} \\\\"
        )

    for _, row in top_mixed.iterrows():
        lines.append(_fmt_row(row))

    lines.append(r"\midrule")
    lines.append(
        r"\multicolumn{6}{l}{\emph{Largest $\Delta$ (mixed vs.\ human-only):}} \\"
    )
    for _, row in top_delta.iterrows():
        lines.append(_fmt_row(row))

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
    ]

    tex_path = TEX_DIR / "top_results.tex"
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  → tables/top_results.tex")


# %% ── LaTeX table: full results (Supporting Info Table S1) ──────────
def generate_full_results_table(df: pd.DataFrame) -> None:
    """Generate LaTeX table with all 60 model×encoding results."""
    TEX_DIR = PROJECT_ROOT / "paper" / "tables"
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    lines = [
        r"\begin{longtable}{llSSSS}",
        r"\caption{Complete species-transfer results: macro \fone{} for all",
        r"  40 model--encoding combinations (mean $\pm$ SD across 50 runs).}",
        r"\label{tab:full_results} \\",
        r"\toprule",
        r"\textbf{Model} & \textbf{Encoding} &",
        r"  {\textbf{Human-only}} & {\textbf{Mouse-only}} &",
        r"  {\textbf{Mixed}} & {$\boldsymbol{\Delta}$} \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"\textbf{Model} & \textbf{Encoding} &",
        r"  {\textbf{Human-only}} & {\textbf{Mouse-only}} &",
        r"  {\textbf{Mixed}} & {$\boldsymbol{\Delta}$} \\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endfoot",
    ]

    sorted_df = df.sort_values(["model", "encoding"])
    prev_model = None
    for _, row in sorted_df.iterrows():
        m = MODEL_LABELS[row["model"]]
        e = ENCODING_LABELS[row["encoding"]]
        delta_str = f"{row['mixed_vs_human']:+.3f}"
        if prev_model is not None and row["model"] != prev_model:
            lines.append(r"\addlinespace")
        prev_model = row["model"]
        lines.append(
            f"{m:<12s} & {e:<14s} & "
            f"{row['human_only_f1']:.3f} & "
            f"{row['mouse_only_f1']:.3f} & "
            f"{row['mixed_f1']:.3f} & "
            f"{delta_str} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{longtable}",
    ]

    tex_path = TEX_DIR / "full_results.tex"
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  → tables/full_results.tex")


# %% ── Summary statistics (for inline paper numbers) ─────────────────
def generate_summary_stats(df: pd.DataFrame) -> None:
    """Write key statistics as LaTeX \\newcommand macros."""
    TEX_DIR = PROJECT_ROOT / "paper" / "tables"
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    best_mixed = df.loc[df["mixed_f1"].idxmax()]
    best_human = df.loc[df["human_only_f1"].idxmax()]
    best_delta = df.loc[df["mixed_vs_human"].idxmax()]
    best_mouse = df.loc[df["mouse_only_f1"].idxmax()]
    n_positive_delta = int((df["mixed_vs_human"] > 0).sum())
    n_total = len(df)
    mean_delta = df["mixed_vs_human"].mean()

    cmds = [
        "% Auto-generated by scripts/generate_paper_figures.py",
        "% Do not edit manually — re-run the script instead.",
        "",
        f"\\newcommand{{\\bestMixedModel}}{{{MODEL_LABELS[best_mixed['model']]}}}",
        f"\\newcommand{{\\bestMixedEncoding}}{{{ENCODING_LABELS[best_mixed['encoding']]}}}",
        f"\\newcommand{{\\bestMixedF}}{{${best_mixed['mixed_f1']:.3f} \\pm {best_mixed['mixed_std']:.3f}$}}",
        "",
        f"\\newcommand{{\\bestHumanModel}}{{{MODEL_LABELS[best_human['model']]}}}",
        f"\\newcommand{{\\bestHumanEncoding}}{{{ENCODING_LABELS[best_human['encoding']]}}}",
        f"\\newcommand{{\\bestHumanF}}{{${best_human['human_only_f1']:.3f} \\pm {best_human['human_only_std']:.3f}$}}",
        "",
        f"\\newcommand{{\\bestDeltaModel}}{{{MODEL_LABELS[best_delta['model']]}}}",
        f"\\newcommand{{\\bestDeltaEncoding}}{{{ENCODING_LABELS[best_delta['encoding']]}}}",
        f"\\newcommand{{\\bestDeltaVal}}{{${best_delta['mixed_vs_human']:+.3f}$}}",
        f"\\newcommand{{\\bestDeltaFrom}}{{${best_delta['human_only_f1']:.3f}$}}",
        f"\\newcommand{{\\bestDeltaTo}}{{${best_delta['mixed_f1']:.3f}$}}",
        "",
        f"\\newcommand{{\\bestMouseModel}}{{{MODEL_LABELS[best_mouse['model']]}}}",
        f"\\newcommand{{\\bestMouseEncoding}}{{{ENCODING_LABELS[best_mouse['encoding']]}}}",
        f"\\newcommand{{\\bestMouseF}}{{${best_mouse['mouse_only_f1']:.3f}$}}",
        "",
        f"\\newcommand{{\\nPositiveDelta}}{{{n_positive_delta}}}",
        f"\\newcommand{{\\nTotalConfigs}}{{{n_total}}}",
        f"\\newcommand{{\\meanDelta}}{{${mean_delta:+.3f}$}}",
    ]

    tex_path = TEX_DIR / "stats.tex"
    tex_path.write_text("\n".join(cmds) + "\n", encoding="utf-8")
    print(f"  → tables/stats.tex")


# %% ── Main ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating paper figures …")
    plot_delta_heatmap(df)
    plot_top_models_bar(df)
    plot_encoding_comparison(df)
    plot_mouse_transfer_heatmap(df)
    print("\nGenerating LaTeX tables …")
    generate_top_results_table(df)
    generate_full_results_table(df)
    generate_summary_stats(df)
    print(f"\nAll outputs saved to {FIG_DIR.parent}")
