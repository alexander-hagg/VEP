#!/usr/bin/env python3
# %%
"""
Generate publication-quality figures for the ENaC VEP paper.

Reads individual JSON result files from results/species_transfer/ and creates:
  1. Heatmap of Δ macro F1 (mixed − human-only) for all model×encoding
  2. Grouped bar chart of top models across training conditions
  3. Encoding comparison panel (box/strip plot per encoding)

Output: paper/figures/*.pdf

Usage:
    python scripts/generate_paper_figures.py                   # default: cleaned_nodup
    python scripts/generate_paper_figures.py --dataset noah     # use noah dataset
"""

import argparse
import json as _json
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
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
# v2 plumbing: honour the ``OUTPUT_SUBDIR`` env var (set by the HPC
# bash scripts and the smoke-test ``--output-subdir`` flag) so the v2
# figures read from ``results/<output_subdir>/<PDB_ID>/`` instead of
# the v1 ``results/species_transfer/`` subfolder.  ``PDB_ID`` is
# imported from ``vep.config`` (which reads the env var) and matches
# the v2 ``resolve_outdir.py`` layout (one PDB_ID subfolder per
# structure so the three weekend HPC runs sit side-by-side under a
# single ``OUTPUT_SUBDIR``).  The ``--results-dir`` CLI override
# (lines ~830) wins over this env-var lookup.
import os as _os
from vep.config import PDB_ID as _PDB_ID
_SUB_DIR = _os.environ.get("OUTPUT_SUBDIR", "species_transfer")
RESULTS_DIR = PROJECT_ROOT / "results" / _SUB_DIR / _PDB_ID
FIG_DIR = PROJECT_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
del _os, _SUB_DIR, _PDB_ID

AVAILABLE_DATASETS = ["cleaned_nodup", "noah"]

# ── style ──────────────────────────────────────────────────────────────
sns.set_context("paper", font_scale=1.2)
sns.set_style("whitegrid")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,      # TrueType fonts → editable text in Illustrator
    "ps.fonttype": 42,       # same for PS pipeline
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
    "combined": "Features",
}

# ── load data ──────────────────────────────────────────────────────────
def load_species_transfer_results(dataset: str) -> pd.DataFrame:
    """Load species transfer results from individual JSON files for a given dataset.

    Parameters
    ----------
    dataset : str
        Dataset name to filter on (e.g. 'cleaned_nodup' or 'noah').

    Returns
    -------
    pd.DataFrame
        One row per model×encoding, with F1 scores and improvement metrics.
    """
    if not isinstance(dataset, str):
        raise TypeError(f"dataset is {type(dataset)}, but expected str")

    rows: list[dict] = []
    for json_file in sorted(RESULTS_DIR.glob("species_transfer_*.json")):
        # Skip hyperparams / importance sidecars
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
            "model": data["model_name"],
            "encoding": data["encoding"],
            "human_only_f1": data["human_only_mean_f1"],
            "human_only_std": data["human_only_std_f1"],
            "mouse_only_f1": data["mouse_only_mean_f1"],
            "mouse_only_std": data["mouse_only_std_f1"],
            "mixed_f1": data["mixed_mean_f1"],
            "mixed_std": data["mixed_std_f1"],
            "n_human": data["n_human_samples"],
            "n_mouse": data["n_mouse_samples"],
        })

    if not rows:
        raise FileNotFoundError(
            f"No species transfer results found for dataset '{dataset}' in {RESULTS_DIR}"
        )

    df = pd.DataFrame(rows)
    df["mixed_vs_human"] = df["mixed_f1"] - df["human_only_f1"]
    df["mouse_transfer"] = df["mouse_only_f1"]

    # Keep only the four encodings used in the paper
    df = df[df["encoding"].isin(ENCODING_ORDER)].copy()

    # Ensure ordering
    df["model"] = pd.Categorical(df["model"], categories=MODEL_ORDER, ordered=True)
    df["encoding"] = pd.Categorical(df["encoding"], categories=ENCODING_ORDER, ordered=True)
    df = df.sort_values(["model", "encoding"]).reset_index(drop=True)

    return df


# %% ── Figure 1: Delta heatmap ────────────────────────────────────────
def plot_delta_heatmap(df: pd.DataFrame) -> None:
    """Heatmap of mixed − human-only macro F1 for every model×encoding."""
    pivot = df.pivot(index="model", columns="encoding", values="mixed_vs_human")
    pivot = pivot.loc[MODEL_ORDER, ENCODING_ORDER]
    pivot.index = [MODEL_LABELS[m] for m in pivot.index]
    pivot.columns = [ENCODING_LABELS[e] for e in pivot.columns]

    fig, ax = plt.subplots(figsize=(7, 5))
    vmax = max(abs(np.nanmin(pivot.values)), abs(np.nanmax(pivot.values)))
    annot_arr = pivot.map(lambda v: f"{v:.3f}" if pd.notna(v) else "")
    sns.heatmap(
        pivot,
        annot=annot_arr,
        fmt="",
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

    # Diverging colormap centred on the random baseline (0.328)
    random_baseline = 0.328
    vmin, vmax = 0.15, 0.50
    norm = plt.matplotlib.colors.TwoSlopeNorm(
        vmin=vmin, vcenter=random_baseline, vmax=vmax
    )

    # Build annotation array that gracefully handles NaN cells
    annot_arr = pivot.map(lambda v: f"{v:.3f}" if pd.notna(v) else "")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        pivot,
        annot=annot_arr,
        fmt="",
        cmap="RdYlGn",
        norm=norm,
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


# %% ── Figure 4b: Human-only F1 heatmap ──────────────────────────────
def plot_human_F1_heatmap(df: pd.DataFrame) -> None:
    """Heatmap of human-only macro F1 for every model×encoding."""
    pivot = df.pivot(index="model", columns="encoding", values="human_only_f1")
    pivot = pivot.loc[MODEL_ORDER, ENCODING_ORDER]
    pivot.index = [MODEL_LABELS[m] for m in pivot.index]
    pivot.columns = [ENCODING_LABELS[e] for e in pivot.columns]

    # Diverging colormap centred on the random baseline (0.328)
    random_baseline = 0.328
    vmin, vmax = 0.15, 0.50
    norm = plt.matplotlib.colors.TwoSlopeNorm(
        vmin=vmin, vcenter=random_baseline, vmax=vmax
    )

    annot_arr = pivot.map(lambda v: f"{v:.3f}" if pd.notna(v) else "")

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        pivot,
        annot=annot_arr,
        fmt="",
        cmap="RdYlGn",
        norm=norm,
        linewidths=0.5,
        cbar_kws={"label": r"Macro $F_1$"},
        ax=ax,
    )
    ax.set_xlabel("Encoding")
    ax.set_ylabel("Model")
    ax.set_title(r"Human-Only Training: Macro $F_1$")
    fig.savefig(FIG_DIR / "human_f1_heatmap.pdf")
    fig.savefig(FIG_DIR / "human_f1_heatmap.png")
    plt.close(fig)
    print("  → human_f1_heatmap.pdf")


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
    worst_delta = df.loc[df["mixed_vs_human"].idxmin()]
    best_mouse = df.loc[df["mouse_only_f1"].idxmax()]
    n_positive_delta = int((df["mixed_vs_human"] > 0).sum())
    n_total = len(df)
    mean_delta = df["mixed_vs_human"].mean()

    cmds = [
        "% Auto-generated by scripts/generate_paper_figures.py and scripts/generate_stats_tables.py",
        "% Do not edit manually — re-run the scripts instead.",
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
        f"\\newcommand{{\\worstDeltaVal}}{{${worst_delta['mixed_vs_human']:+.3f}$}}",
        f"\\newcommand{{\\nPositiveDelta}}{{{n_positive_delta}}}",
        f"\\newcommand{{\\nTotalConfigs}}{{{n_total}}}",
        f"\\newcommand{{\\meanDelta}}{{${mean_delta:+.3f}$}}",
    ]

    tex_path = TEX_DIR / "stats.tex"
    tex_path.write_text("\n".join(cmds) + "\n", encoding="utf-8")
    print(f"  → tables/stats.tex (performance macros)")


# %% ── Dataset statistics macros ─────────────────────────────────────
def generate_dataset_stats() -> None:
    """Append dataset count macros to paper/tables/stats.tex.

    Reads:
      data/mutant_data.csv                      → raw entry count
      data/processed/cleaned_mutations.csv      → post-filter count
      data/processed/cleaned_mutations_nodup.csv → final deduplicated dataset

    Appended macros
    ---------------
    \\nTotal, \\nHuman, \\nMouse
    \\nAlpha, \\nBeta, \\nGamma
    \\nGoF, \\nLoF, \\nNnE, \\pctGoF, \\pctLoF, \\pctNnE
    \\nRaw, \\nCleaned, \\nDedupRemoved
    \\nUniqPos, \\nSources
    \\nElectrophys, \\nNaSelf
    """
    import pandas as pd

    raw   = pd.read_csv(PROJECT_ROOT / "data" / "mutant_data.csv", sep=";")
    clean = pd.read_csv(
        PROJECT_ROOT / "data" / "processed" / "cleaned_mutations.csv", sep=";"
    )
    nodup = pd.read_csv(
        PROJECT_ROOT / "data" / "processed" / "cleaned_mutations_nodup.csv",
        sep=";",
    )

    n = len(nodup)
    n_gof = int((nodup["effect"] == "gain-of-function").sum())
    n_lof = int((nodup["effect"] == "loss-of-function").sum())
    n_nne = int((nodup["effect"] == "no-net-effect").sum())

    # Per-species class counts (for per-class analysis in Results)
    human = nodup[nodup["species"] == "human"]
    n_human_gof = int((human["effect"] == "gain-of-function").sum())
    n_human_lof = int((human["effect"] == "loss-of-function").sum())
    n_human_nne = int((human["effect"] == "no-net-effect").sum())

    cmds = [
        "",
        "% Dataset statistics — auto-generated by generate_dataset_stats()",
        f"\\newcommand{{\\nTotal}}{{{n}}}",
        f"\\newcommand{{\\nHuman}}{{{int((nodup['species'] == 'human').sum())}}}",
        f"\\newcommand{{\\nMouse}}{{{int((nodup['species'] == 'mouse').sum())}}}",
        "",
        f"\\newcommand{{\\nAlpha}}{{{int((nodup['protein_subunit'] == 'alpha').sum())}}}",
        f"\\newcommand{{\\nBeta}}{{{int((nodup['protein_subunit'] == 'beta').sum())}}}",
        f"\\newcommand{{\\nGamma}}{{{int((nodup['protein_subunit'] == 'gamma').sum())}}}",
        "",
        f"\\newcommand{{\\nGoF}}{{{n_gof}}}",
        f"\\newcommand{{\\nLoF}}{{{n_lof}}}",
        f"\\newcommand{{\\nNnE}}{{{n_nne}}}",
        f"\\newcommand{{\\pctGoF}}{{{100 * n_gof / n:.1f}}}",
        f"\\newcommand{{\\pctLoF}}{{{100 * n_lof / n:.1f}}}",
        f"\\newcommand{{\\pctNnE}}{{{100 * n_nne / n:.1f}}}",
        "",
        f"% Per-species class counts (human only)",
        f"\\newcommand{{\\nHumanGoF}}{{{n_human_gof}}}",
        f"\\newcommand{{\\nHumanLoF}}{{{n_human_lof}}}",
        f"\\newcommand{{\\nHumanNnE}}{{{n_human_nne}}}",
        "",
        f"\\newcommand{{\\nRaw}}{{{len(raw)}}}",
        f"\\newcommand{{\\nCleaned}}{{{len(clean)}}}",
        f"\\newcommand{{\\nConflicting}}{{{len(clean) - n}}}",
        f"\\newcommand{{\\nUniqPos}}{{{nodup['mutation_position'].nunique()}}}",
        f"\\newcommand{{\\nSources}}{{{nodup['pmid'].nunique()}}}",
        "",
        f"\\newcommand{{\\nElectrophys}}"
        f"{{{int((nodup['measuring_technique'] == 'electrophysiology').sum())}}}",
        f"\\newcommand{{\\nNaSelf}}"
        f"{{{int((nodup['measuring_technique'] == 'Na-self-inhibition').sum())}}}",
    ]

    TEX_DIR = PROJECT_ROOT / "paper" / "tables"
    tex_path = TEX_DIR / "stats.tex"
    tex_path.write_text(
        tex_path.read_text(encoding="utf-8") + "\n".join(cmds) + "\n",
        encoding="utf-8",
    )
    print(f"  → tables/stats.tex (dataset macros)")


# %% ── Figure 5: Feature importance (SHAP) ───────────────────────────

# Feature group mapping for features encoding (50 deduplicated features)
# Note: mapping includes the 18 dropped eng_ features as well so that
# the lookup still works if old (pre-dedup) importance files are loaded.
_COMBINED_GROUPS: dict[str, str] = {}
# Engineered physicochemical (24)
for prefix in ("eng_wt_", "eng_mt_", "eng_diff_"):
    for prop in (
        "hydrophobicity", "polarity", "volume", "molecular_weight",
        "charge", "isoelectric_point", "aromaticity",
        "secondary_structure_preference",
    ):
        _COMBINED_GROUPS[f"{prefix}{prop}"] = "Physicochemical"
# Noah physicochemical (15)
for prefix in ("noah_wildtype_aa_", "noah_variant_aa_", "noah_aa_"):
    for prop in (
        "hydrophobicity", "net_charge", "molecular_weight", "polarity",
        "bulkiness",
    ):
        _COMBINED_GROUPS[f"{prefix}{prop}"] = "Physicochemical"
for suffix in ("_change",):
    for prop in ("hydrophobicity", "net_charge", "molecular_weight",
                 "polarity", "bulkiness"):
        _COMBINED_GROUPS[f"noah_aa_{prop}{suffix}"] = "Physicochemical"
# Noah propensities → Physicochemical (9, reclassified from structural)
for prefix in ("noah_wildtype_aa_", "noah_variant_aa_", "noah_aa_"):
    for prop in ("flexibility", "alpha_helix_propensity",
                 "beta_sheet_propensity"):
        _COMBINED_GROUPS[f"{prefix}{prop}"] = "Physicochemical"
for suffix in ("_change",):
    for prop in ("flexibility", "alpha_helix_propensity",
                 "beta_sheet_propensity"):
        _COMBINED_GROUPS[f"noah_aa_{prop}{suffix}"] = "Physicochemical"
# Engineered structural (5 — 2 dropped as duplicates, 3 DSSP kept)
for f in ("eng_rsa", "eng_bfactor", "eng_dssp_helix", "eng_dssp_sheet",
          "eng_dssp_coil"):
    _COMBINED_GROUPS[f] = "Structural"
# Noah structural (5)
for f in ("noah_rsa", "noah_cbeta_density", "noah_b_factor", "noah_ss_dssp",
          "noah_is_unmappable"):
    _COMBINED_GROUPS[f] = "Structural"
# Engineered sequential/evolutionary (8)
for f in ("eng_blosum_score", "eng_blosum_normalized",
          "eng_position_normalized", "eng_subunit_alpha",
          "eng_subunit_beta", "eng_subunit_gamma",
          "eng_species_mouse", "eng_species_human"):
    _COMBINED_GROUPS[f] = "Seq./Evol."
# Noah sequential (2)
for f in ("noah_blosum62_score", "noah_aligned_position"):
    _COMBINED_GROUPS[f] = "Seq./Evol."

GROUP_COLORS = {
    "Physicochemical": "#4c72b0",
    "Structural": "#dd8452",
    "Seq./Evol.": "#55a868",
}

# Prettier feature labels
def _pretty_feature(name: str) -> str:
    """Shorten feature names for display."""
    name = name.replace("eng_", "").replace("noah_", "n:")
    name = name.replace("wildtype_aa_", "wt_").replace("variant_aa_", "var_")
    name = name.replace("aa_", "").replace("_change", "_Δ")
    name = name.replace("secondary_structure_preference", "ss_pref")
    name = name.replace("alpha_helix_propensity", "α-helix_prop")
    name = name.replace("beta_sheet_propensity", "β-sheet_prop")
    name = name.replace("isoelectric_point", "pI")
    name = name.replace("molecular_weight", "MW")
    name = name.replace("position_normalized", "pos_norm")
    name = name.replace("aligned_position", "aln_pos")
    name = name.replace("blosum_normalized", "blosum_norm")
    name = name.replace("blosum_score", "blosum")
    name = name.replace("blosum62_score", "blosum62")
    name = name.replace("cbeta_density", "Cβ_dens")
    name = name.replace("is_unmappable", "unmappable")
    name = name.replace("_", " ")
    return name


# Preference order for feature importance model selection
_IMPORTANCE_MODEL_PREFERENCE = ["catboost", "xgboost", "lightgbm", "random_forest"]


def _find_importance_model(
    dataset: str,
    preferred: str = "catboost",
) -> str:
    """Find the best available tree model with importance files.

    Falls back through ``_IMPORTANCE_MODEL_PREFERENCE`` when the preferred
    model has no importance JSONs for the given dataset.
    """
    results_dir = RESULTS_DIR
    candidates = (
        [preferred] + [m for m in _IMPORTANCE_MODEL_PREFERENCE if m != preferred]
    )
    for model in candidates:
        pattern = f"species_transfer_combined_{model}_{dataset}_*_importance.json"
        if list(results_dir.glob(pattern)):
            if model != preferred:
                print(f"  ⚠ {preferred} importance not found; falling back to {model}")
            return model
    return preferred  # will show "no data" panels


def plot_feature_importance(
    model: str = "catboost",
    dataset: str = "cleaned_nodup",
    top_n: int = 15,
) -> None:
    """Top-N SHAP feature importance for a model across 3 training conditions."""
    import json

    model = _find_importance_model(dataset, preferred=model)
    results_dir = RESULTS_DIR
    conditions = [
        ("human_only", "Human-only"),
        ("mouse_only", "Mouse-only"),
        ("mixed", "Mixed"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5), sharey=False)
    global_xmax = 0.0
    for ax, (cond, title) in zip(axes, conditions):
        fname = results_dir / f"species_transfer_combined_{model}_{dataset}_{cond}_importance.json"
        if not fname.exists():
            ax.set_title(f"{title}\n(no data)")
            continue
        with open(fname) as f:
            data = json.load(f)
        names = data["feature_names"]
        means = np.array(data["importance_mean"])
        stds = np.array(data["importance_std"])

        # Sort by importance, take top_n
        order = np.argsort(means)[::-1][:top_n][::-1]  # reverse for horizontal
        top_names = [names[i] for i in order]
        top_means = means[order]
        top_stds = stds[order]
        top_groups = [_COMBINED_GROUPS.get(names[i], "Unknown") for i in order]
        top_colors = [GROUP_COLORS.get(g, "gray") for g in top_groups]
        top_labels = [_pretty_feature(n) for n in top_names]

        y = np.arange(len(top_names))
        ax.barh(y, top_means, xerr=top_stds, color=top_colors,
                edgecolor="white", linewidth=0.5, capsize=2, height=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels(top_labels, fontsize=7.5)
        ax.set_xlabel("Mean |SHAP|")
        ax.set_title(title)

        # Track maximum x value across panels for shared range
        panel_xmax = (top_means + top_stds).max() if len(top_means) > 0 else 0
        global_xmax = max(global_xmax, panel_xmax)

    # Apply shared x-axis range across all panels
    for ax in axes:
        ax.set_xlim(0, global_xmax * 1.05)

    # Legend
    from matplotlib.patches import Patch
    legend_patches = [Patch(facecolor=c, label=g)
                      for g, c in GROUP_COLORS.items()]
    axes[-1].legend(handles=legend_patches, fontsize=7, loc="lower right")

    model_label = MODEL_LABELS.get(model, model)
    fig.suptitle(
        f"Feature Importance ({model_label}, Features Encoding, SHAP)",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance.pdf")
    fig.savefig(FIG_DIR / "feature_importance.png")
    plt.close(fig)
    print("  → feature_importance.pdf")


def plot_feature_group_importance(
    dataset: str = "cleaned_nodup",
) -> None:
    """Aggregate importance by feature group across models and conditions."""
    import json

    results_dir = RESULTS_DIR
    models_to_use = ["catboost", "xgboost", "random_forest", "lightgbm"]
    conditions = ["human_only", "mouse_only", "mixed"]
    cond_labels = {"human_only": "Human-only", "mouse_only": "Mouse-only",
                   "mixed": "Mixed"}
    groups = ["Physicochemical", "Structural", "Seq./Evol."]

    rows = []
    for model in models_to_use:
        for cond in conditions:
            fname = (results_dir /
                     f"species_transfer_combined_{model}_{dataset}_{cond}_importance.json")
            if not fname.exists():
                continue
            with open(fname) as f:
                data = json.load(f)
            names = data["feature_names"]
            means = np.array(data["importance_mean"])
            for g in groups:
                mask = [_COMBINED_GROUPS.get(n) == g for n in names]
                rows.append({
                    "Model": MODEL_LABELS[model],
                    "Condition": cond_labels[cond],
                    "Group": g,
                    "Importance": means[mask].sum(),
                })
    gdf = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    gdf_pivot = gdf.pivot_table(
        index=["Model", "Condition"], columns="Group",
        values="Importance",
    )[groups]
    gdf_pivot.plot.barh(stacked=True, ax=ax,
                        color=[GROUP_COLORS[g] for g in groups],
                        edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Total SHAP Importance")
    ax.set_title("Feature Group Importance (Features Encoding)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_group_importance.pdf")
    fig.savefig(FIG_DIR / "feature_group_importance.png")
    plt.close(fig)
    print("  → feature_group_importance.pdf")


# %% ── CLI ────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate publication-quality figures for the ENaC VEP paper.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        default="cleaned_nodup",
        help="Which dataset's results to use (default: cleaned_nodup)",
    )
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Path to species-transfer results directory (default: results/species_transfer)",
    )
    return parser.parse_args()


# %% ── Main ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    dataset = args.dataset

    if args.results_dir is not None:
        import sys as _sys
        _mod = _sys.modules[__name__]
        RESULTS_DIR = Path(args.results_dir)
        _mod.RESULTS_DIR = RESULTS_DIR

    print(f"Generating paper figures (dataset={dataset}) …")
    print(f"  Results dir: {RESULTS_DIR}")
    df = load_species_transfer_results(dataset)
    print(f"  Loaded {len(df)} rows for '{dataset}'")

    plot_delta_heatmap(df)
    plot_top_models_bar(df)
    plot_encoding_comparison(df)
    plot_mouse_transfer_heatmap(df)
    plot_human_F1_heatmap(df)
    print("\nGenerating feature importance figures …")
    plot_feature_importance(dataset=dataset)
    plot_feature_group_importance(dataset=dataset)
    print("\nGenerating LaTeX tables …")
    generate_top_results_table(df)
    generate_full_results_table(df)
    generate_summary_stats(df)   # writes stats.tex from scratch
    generate_dataset_stats()     # appends dataset count macros
    print(f"\nAll outputs saved to {FIG_DIR.parent}")
