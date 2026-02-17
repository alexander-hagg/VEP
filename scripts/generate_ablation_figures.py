#!/usr/bin/env python3
# %%
"""
Generate ablation study figures and LaTeX tables for the ENaC VEP paper.

Reads results/ablation/ JSON files produced by ``run_ablation.py`` and creates:
  1. Grouped bar chart showing performance drop when each feature group is
     removed (leave-one-group-out ablation).
  2. LaTeX table with full and ablated macro F1 scores + relative change.

Output: paper/figures/ablation_*.pdf, paper/tables/ablation.tex

Usage
-----
    python scripts/generate_ablation_figures.py
    python scripts/generate_ablation_figures.py --data-source cleaned_nodup
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ── paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "ablation"
FIG_DIR = PROJECT_ROOT / "paper" / "figures"
TABLE_DIR = PROJECT_ROOT / "paper" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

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

MODEL_LABELS = {
    "logistic_regression": "LR",
    "svm_rbf": "SVM-RBF",
    "svm_linear": "SVM-Lin",
    "random_forest": "RF",
    "lightgbm": "LightGBM",
    "knn": "KNN",
    "gaussian_nb": "GNB",
    "mlp": "MLP",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
}

GROUP_LABELS = {
    "physicochemical": "Physicochemical",
    "structural": "Structural",
    "sequential_evolutionary": "Seq./Evol.",
}

GROUP_COLORS = {
    "Physicochemical": "#4c72b0",
    "Structural": "#dd8452",
    "Seq./Evol.": "#55a868",
}

CONDITION_LABELS = {
    "human_only": "Human-only",
    "mixed": "Mixed",
    "mouse_only": "Mouse-only",
}


# ── data loading ──────────────────────────────────────────────────────

def load_ablation_results(
    data_source: str = "cleaned_nodup",
    encoding: str = "combined",
) -> pd.DataFrame:
    """Load all ablation JSON results into a DataFrame.

    Parameters
    ----------
    data_source : str
        Dataset identifier (must match filenames in results/ablation/).
    encoding : str
        Encoding used in the ablation experiment.

    Returns
    -------
    pd.DataFrame
        Columns: model, ablation_condition, n_features,
        human_only_f1, human_only_std, mixed_f1, mixed_std,
        mouse_only_f1, mouse_only_std
    """
    rows: list[dict] = []
    pattern = f"ablation_{data_source}_{encoding}_*.json"
    files = sorted(RESULTS_DIR.glob(pattern))

    if not files:
        # Also try loading from the summary CSV
        csv_path = RESULTS_DIR / f"ablation_summary_{data_source}.csv"
        if csv_path.exists():
            print(f"  Loading from summary CSV: {csv_path}")
            return pd.read_csv(csv_path)
        raise FileNotFoundError(
            f"No ablation results found matching {pattern} in {RESULTS_DIR}"
        )

    for fpath in files:
        with open(fpath) as f:
            data = json.load(f)
        if "error" in data:
            continue
        rows.append({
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

    return pd.DataFrame(rows)


# ── plotting ──────────────────────────────────────────────────────────

def compute_relative_drop(df: pd.DataFrame) -> pd.DataFrame:
    """Compute relative F1 drop when a feature group is removed.

    Returns a DataFrame with columns:
        model, group, condition, full_f1, ablated_f1, delta, rel_drop_pct
    """
    groups = ["physicochemical", "structural", "sequential_evolutionary"]
    conditions = ["human_only", "mixed", "mouse_only"]

    rows: list[dict] = []
    for model in df["model"].unique():
        mdf = df[df["model"] == model]

        full_row = mdf[mdf["ablation_condition"] == "full"]
        if full_row.empty:
            continue

        for cond in conditions:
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
                    "model": model,
                    "model_label": MODEL_LABELS.get(model, model),
                    "group": GROUP_LABELS.get(group, group),
                    "condition": CONDITION_LABELS.get(cond, cond),
                    "full_f1": full_f1,
                    "ablated_f1": ablated_f1,
                    "delta": delta,
                    "rel_drop_pct": rel_drop,
                })

    return pd.DataFrame(rows)


def plot_ablation_bar(drop_df: pd.DataFrame) -> None:
    """Grouped bar chart: relative F1 drop per feature group, per model."""
    groups_order = ["Physicochemical", "Structural", "Seq./Evol."]

    for cond in drop_df["condition"].unique():
        cdf = drop_df[drop_df["condition"] == cond]
        if cdf.empty:
            continue

        fig, ax = plt.subplots(figsize=(8, 4))

        model_order = sorted(cdf["model_label"].unique())
        x = np.arange(len(model_order))
        width = 0.25

        for i, group in enumerate(groups_order):
            gdf = cdf[cdf["group"] == group]
            vals = []
            for m in model_order:
                row = gdf[gdf["model_label"] == m]
                vals.append(row["rel_drop_pct"].values[0] if not row.empty else 0)
            ax.bar(
                x + i * width, vals, width,
                label=group,
                color=GROUP_COLORS[group],
                edgecolor="white", linewidth=0.5,
            )

        ax.set_ylabel("Relative $\\Delta$ F$_1$ (%)")
        ax.set_xlabel("Model")
        ax.set_xticks(x + width)
        ax.set_xticklabels(model_order, rotation=45, ha="right")
        ax.axhline(0, color="black", linewidth=0.8, linestyle="-")
        ax.legend(fontsize=9, loc="lower left")
        ax.set_title(f"Feature Group Ablation — {cond}")
        fig.tight_layout()

        fname = f"ablation_{cond.lower().replace('-', '_').replace(' ', '_')}"
        fig.savefig(FIG_DIR / f"{fname}.pdf")
        fig.savefig(FIG_DIR / f"{fname}.png")
        plt.close(fig)
        print(f"  → {fname}.pdf")


def plot_ablation_combined(drop_df: pd.DataFrame) -> None:
    """Single figure with subplots for each training condition."""
    conditions = ["Human-only", "Mixed", "Mouse-only"]
    groups_order = ["Physicochemical", "Structural", "Seq./Evol."]

    available = [c for c in conditions if c in drop_df["condition"].values]
    if not available:
        print("  No data for any training condition — skipping combined plot.")
        return

    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4.5),
                             sharey=True)
    if len(available) == 1:
        axes = [axes]

    for ax, cond in zip(axes, available):
        cdf = drop_df[drop_df["condition"] == cond]
        model_order = sorted(cdf["model_label"].unique())
        x = np.arange(len(model_order))
        width = 0.25

        for i, group in enumerate(groups_order):
            gdf = cdf[cdf["group"] == group]
            vals = []
            for m in model_order:
                row = gdf[gdf["model_label"] == m]
                vals.append(row["rel_drop_pct"].values[0] if not row.empty else 0)
            ax.bar(
                x + i * width, vals, width,
                label=group,
                color=GROUP_COLORS[group],
                edgecolor="white", linewidth=0.5,
            )

        ax.set_xlabel("Model")
        ax.set_xticks(x + width)
        ax.set_xticklabels(model_order, rotation=45, ha="right")
        ax.axhline(0, color="black", linewidth=0.8, linestyle="-")
        ax.set_title(cond)

    axes[0].set_ylabel("Relative $\\Delta$ F$_1$ (%)")
    axes[-1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ablation_combined.pdf")
    fig.savefig(FIG_DIR / "ablation_combined.png")
    plt.close(fig)
    print("  → ablation_combined.pdf")


# ── LaTeX table ──────────────────────────────────────────────────────

def generate_ablation_table(
    df: pd.DataFrame,
    drop_df: pd.DataFrame,
) -> None:
    """Generate a LaTeX table summarising ablation results.

    Columns: Model | Full F1 | −Physchem F1 (Δ%) | −Structural F1 (Δ%) |
             −Seq/Evol F1 (Δ%)
    Rows: one per model, using mixed-training F1 scores.
    """
    groups = ["Physicochemical", "Structural", "Seq./Evol."]
    condition = "Mixed"
    cdf = drop_df[drop_df["condition"] == condition]
    if cdf.empty:
        # fall back to human-only
        condition = "Human-only"
        cdf = drop_df[drop_df["condition"] == condition]

    if cdf.empty:
        print("  No ablation data available for table generation.")
        return

    models = sorted(cdf["model"].unique())

    lines = [
        r"\begin{table}[htb]",
        r"  \centering",
        r"  \caption{Leave-one-group-out feature ablation for the combined",
        r"    encoding (" + condition + r" training). $\Delta$ denotes the",
        r"    relative change in macro \fone{} when the feature group is removed.}",
        r"  \label{tab:ablation}",
        r"  \sisetup{round-mode=places, round-precision=3}",
        r"  \begin{tabular}{l S[table-format=1.3]" +
        r" S[table-format=1.3] S[table-format=+2.1]" * len(groups) + r"}",
        r"    \toprule",
        r"    & {Full} " +
        "".join(f"& {{$-${g}}} & {{$\\Delta$\\%}}" for g in groups) + r" \\",
        r"    \midrule",
    ]

    for model in models:
        mdf = cdf[cdf["model"] == model]
        label = MODEL_LABELS.get(model, model)

        full_row = df[(df["model"] == model) & (df["ablation_condition"] == "full")]
        f1_col = f"{condition.lower().replace('-', '_').replace(' ', '_')}_f1"
        full_f1 = full_row[f1_col].values[0] if not full_row.empty else np.nan

        cells = [f"    {label} & {full_f1:.3f}"]
        for g in groups:
            grow = mdf[mdf["group"] == g]
            if not grow.empty:
                abl_f1 = grow["ablated_f1"].values[0]
                rel = grow["rel_drop_pct"].values[0]
                cells.append(f" & {abl_f1:.3f} & {rel:+.1f}")
            else:
                cells.append(r" & {--} & {--}")

        lines.append("".join(cells) + r" \\")

    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ]

    tex_path = TABLE_DIR / "ablation.tex"
    tex_path.write_text("\n".join(lines) + "\n")
    print(f"  → {tex_path.relative_to(PROJECT_ROOT)}")


# ── main ──────────────────────────────────────────────────────────────

def main(data_source: str = "cleaned_nodup", encoding: str = "combined") -> None:
    print("Loading ablation results …")
    try:
        df = load_ablation_results(data_source, encoding)
    except FileNotFoundError as exc:
        print(f"  {exc}")
        print("  Run  scripts/run_ablation.py  first (or wait for HPC job).")
        return

    print(f"  Loaded {len(df)} result rows")

    drop_df = compute_relative_drop(df)
    if drop_df.empty:
        print("  Could not compute relative drops — missing 'full' baselines?")
        return

    print(f"  Computed {len(drop_df)} drop comparisons")

    print("\nGenerating ablation figures …")
    plot_ablation_bar(drop_df)
    plot_ablation_combined(drop_df)

    print("\nGenerating ablation LaTeX table …")
    generate_ablation_table(df, drop_df)

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate ablation figures/tables")
    parser.add_argument("--data-source", default="cleaned_nodup")
    parser.add_argument("--encoding", default="combined")
    args = parser.parse_args()
    main(args.data_source, args.encoding)
