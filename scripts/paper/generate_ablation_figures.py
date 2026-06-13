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
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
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
    "pdf.fonttype": 42,      # TrueType fonts → editable text in Illustrator
    "ps.fonttype": 42,       # same for PS pipeline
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
            csv_df = pd.read_csv(csv_path)
            # Normalise column name: CSV uses "condition", JSON path uses
            # "ablation_condition".  The rest of the code expects the latter.
            if "condition" in csv_df.columns and "ablation_condition" not in csv_df.columns:
                csv_df = csv_df.rename(columns={"condition": "ablation_condition"})
            return csv_df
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


def compute_single_group_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Compute absolute and relative performance when keeping only one feature
    group (i.e., dropping the other two).

    Returns a DataFrame with columns:
        model, group, condition, full_f1, only_group_f1, delta, rel_drop_pct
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
                only_row = mdf[mdf["ablation_condition"] == f"only_{group}"]
                if only_row.empty:
                    continue
                only_f1 = only_row[f1_col].values[0]
                if np.isnan(only_f1):
                    continue

                delta = only_f1 - full_f1
                rel_drop = (delta / full_f1) * 100

                rows.append({
                    "model": model,
                    "model_label": MODEL_LABELS.get(model, model),
                    "group": GROUP_LABELS.get(group, group),
                    "condition": CONDITION_LABELS.get(cond, cond),
                    "full_f1": full_f1,
                    "only_f1": only_f1,
                    "delta": delta,
                    "rel_drop_pct": rel_drop,
                })

    return pd.DataFrame(rows)


def plot_ablation_merged(drop_df: pd.DataFrame, single_df: pd.DataFrame) -> None:
    """Merged 2-row × 4-column figure covering the entire ablation study.

    Row 1: Absolute F₁ when removing one feature group (3 conditions + mean).
    Row 2: Absolute F₁ when keeping only one feature group (3 conditions + mean).
    All panels use the same 0–0.70 y-axis for direct comparison.
    """
    conditions = ["Human-only", "Mixed", "Mouse-only"]
    groups_order = ["Physicochemical", "Structural", "Seq./Evol."]
    n_conds = len(conditions)

    fig, axes = plt.subplots(
        2, n_conds + 1,
        figsize=(5.2 * (n_conds + 1), 8.5),
        sharex="col", sharey="row",
    )

    # ── Row 0: drop-group (F₁ after removing one group) ────────────────
    for col, cond in enumerate(conditions):
        ax = axes[0, col]
        cdf = drop_df[drop_df["condition"] == cond]
        model_order = sorted(cdf["model_label"].unique())
        x = np.arange(len(model_order))
        width = 0.25

        for i, group in enumerate(groups_order):
            gdf = cdf[cdf["group"] == group]
            vals = []
            for m in model_order:
                row = gdf[gdf["model_label"] == m]
                vals.append(row["ablated_f1"].values[0] if not row.empty else 0)
            ax.bar(
                x + i * width, vals, width,
                label=group,
                color=GROUP_COLORS[group],
                edgecolor="white", linewidth=0.5,
                alpha=0.85,
            )

        # Full baseline line
        base_vals = []
        for m in model_order:
            row = cdf[(cdf["model_label"] == m) & (cdf["group"] == groups_order[0])]
            full = row["full_f1"].values[0] if not row.empty else 0
            base_vals.append(full)
        ax.scatter(x + width, base_vals, marker="_", color="black",
                   s=80, linewidth=2, zorder=5, label="Full (all)")

        ax.set_xticks(x + width)
        ax.set_xticklabels(model_order, rotation=45, ha="right")
        ax.set_title(f"Remove one group — {cond}", fontweight="bold")

    axes[0, 0].set_ylabel("Macro F₁")

    # Row 0, col 4: mean summary
    ax = axes[0, n_conds]
    cond_x = np.arange(n_conds)
    width_summary = 0.25

    for i, group in enumerate(groups_order):
        means, sems = [], []
        for cond in conditions:
            subset = drop_df[
                (drop_df["condition"] == cond) & (drop_df["group"] == group)
            ]
            vals = subset["ablated_f1"].values
            means.append(np.mean(vals))
            sems.append(np.std(vals) / np.sqrt(len(vals)))
        ax.bar(
            cond_x + i * width_summary, means, width_summary,
            yerr=sems, capsize=3,
            label=group,
            color=GROUP_COLORS[group],
            edgecolor="white", linewidth=0.5,
            alpha=0.85,
        )

    ax.set_xticks(cond_x + width_summary)
    ax.set_xticklabels(conditions, rotation=35, ha="right")
    ax.set_title("Mean across models", fontweight="bold")

    # ── Row 1: single-group (F₁ when keeping only one group) ───────────
    for col, cond in enumerate(conditions):
        ax = axes[1, col]
        cdf = single_df[single_df["condition"] == cond]
        model_order = sorted(cdf["model_label"].unique())
        x = np.arange(len(model_order))
        width = 0.25

        for i, group in enumerate(groups_order):
            gdf = cdf[cdf["group"] == group]
            vals = []
            for m in model_order:
                row = gdf[gdf["model_label"] == m]
                vals.append(row["only_f1"].values[0] if not row.empty else 0)
            ax.bar(
                x + i * width, vals, width,
                label=group,
                color=GROUP_COLORS[group],
                edgecolor="white", linewidth=0.5,
                alpha=0.85,
            )

        # Full baseline line
        base_vals = []
        for m in model_order:
            row = cdf[(cdf["model_label"] == m) & (cdf["group"] == groups_order[0])]
            full = row["full_f1"].values[0] if not row.empty else 0
            base_vals.append(full)
        ax.scatter(x + width, base_vals, marker="_", color="black",
                   s=80, linewidth=2, zorder=5, label="Full (all)")

        ax.set_xticks(x + width)
        ax.set_xticklabels(model_order, rotation=45, ha="right")
        ax.set_title(f"Keep only one group — {cond}", fontweight="bold")

    axes[1, 0].set_ylabel("Macro F₁")

    # Row 1, col 4: mean summary
    ax = axes[1, n_conds]
    for i, group in enumerate(groups_order):
        means, sems = [], []
        for cond in conditions:
            subset = single_df[
                (single_df["condition"] == cond) & (single_df["group"] == group)
            ]
            vals = subset["only_f1"].values
            means.append(np.mean(vals))
            sems.append(np.std(vals) / np.sqrt(len(vals)))
        ax.bar(
            cond_x + i * width_summary, means, width_summary,
            yerr=sems, capsize=3,
            label=group,
            color=GROUP_COLORS[group],
            edgecolor="white", linewidth=0.5,
            alpha=0.85,
        )

    ax.set_xticks(cond_x + width_summary)
    ax.set_xticklabels(conditions, rotation=35, ha="right")
    ax.set_title("Mean across models", fontweight="bold")

    # Shared legend on the far right
    axes[0, -1].legend(fontsize=7, loc="upper left",
                       bbox_to_anchor=(1.02, 1), title="Feature group",
                       title_fontsize=8)

    # Global y-range
    all_f1 = []
    for c in conditions:
        all_f1.extend(drop_df[drop_df["condition"] == c]["ablated_f1"].dropna().tolist())
        all_f1.extend(single_df[single_df["condition"] == c]["only_f1"].dropna().tolist())
        all_f1.extend(drop_df[drop_df["condition"] == c]["full_f1"].dropna().tolist())
    ymax = max(all_f1) + 0.05 if all_f1 else 0.70
    for ax_row in axes:
        for ax in ax_row:
            ax.set_ylim(0, max(ymax, 0.70))
            ax.axhline(0.328, ls="--", lw=0.6, color="gray", alpha=0.6)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "ablation_combined.pdf")
    fig.savefig(FIG_DIR / "ablation_combined.png")
    plt.close(fig)
    print("  → ablation_combined.pdf (merged: drop + single-group)")


# ── LaTeX table ──────────────────────────────────────────────────────

def generate_ablation_table(
    df: pd.DataFrame,
    drop_df: pd.DataFrame,
) -> None:
    """Generate a LaTeX table* summarising ablation results for all 3 conditions.

    Layout: one block per training condition, each with per-model rows
    and a mean row.
    """
    groups = ["Physicochemical", "Structural", "Seq./Evol."]
    conditions = ["Human-only", "Mixed", "Mouse-only"]
    f1_col_map = {
        "Human-only": "human_only_f1",
        "Mixed": "mixed_f1",
        "Mouse-only": "mouse_only_f1",
    }

    lines = [
        r"\begin{table*}[htb]",
        r"  \centering",
        r"  \small",
        r"  \caption{Leave-one-group-out feature ablation for the features",
        r"    encoding. Values are macro \fone{}; $\Delta$\% is the relative",
        r"    change when a feature group is removed. The mean row summarises",
        r"    across all ten models.}",
        r"  \label{tab:ablation}",
        r"  \sisetup{round-mode=places, round-precision=3}",
        r"  \begin{tabular}{l"
        r" S[table-format=1.3]"
        r" S[table-format=1.3] S[table-format=+2.1]"
        r" S[table-format=1.3] S[table-format=+2.1]"
        r" S[table-format=1.3] S[table-format=+2.1]}",
        r"    \toprule",
        r"    & {Full}"
        r" & {$-$Physchem} & {$\Delta$\%}"
        r" & {$-$Struct} & {$\Delta$\%}"
        r" & {$-$Seq/Evol} & {$\Delta$\%} \\",
    ]

    for cond in conditions:
        f1_col = f1_col_map[cond]
        cdf = drop_df[drop_df["condition"] == cond]
        if cdf.empty:
            continue

        lines.append(r"    \midrule")
        lines.append(
            r"    \multicolumn{7}{l}{\textbf{" + cond + r"}} \\"
        )
        lines.append(r"    \midrule")

        models = sorted(cdf["model"].unique())
        full_vals: list[float] = []
        group_ablated: dict[str, list[float]] = {g: [] for g in groups}
        group_delta: dict[str, list[float]] = {g: [] for g in groups}

        for model in models:
            label = MODEL_LABELS.get(model, model)
            mdf = cdf[cdf["model"] == model]

            # Get full baseline from raw df
            full_row = df[
                (df["model"] == model)
                & (df["ablation_condition"] == "full")
            ]
            full_f1 = full_row[f1_col].values[0] if not full_row.empty else np.nan
            full_vals.append(full_f1)

            cells = [f"    {label:<10} & {full_f1:.3f}"]
            for g in groups:
                grow = mdf[mdf["group"] == g]
                if not grow.empty:
                    abl = grow["ablated_f1"].values[0]
                    rel = grow["rel_drop_pct"].values[0]
                else:
                    abl, rel = float("nan"), float("nan")
                group_ablated[g].append(abl)
                group_delta[g].append(rel)
                cells.append(f" & {abl:.3f} & {rel:+.1f}")

            lines.append("".join(cells) + r" \\")

        # Mean row
        lines.append(r"    \addlinespace")
        mean_full = np.nanmean(full_vals)
        cells = [f"    {'Mean':<10} & {mean_full:.3f}"]
        for g in groups:
            ma = np.nanmean(group_ablated[g])
            md = np.nanmean(group_delta[g])
            cells.append(f" & {ma:.3f} & {md:+.1f}")
        lines.append("".join(cells) + r" \\")

    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table*}",
        "",
    ]

    tex_path = TABLE_DIR / "ablation.tex"
    tex_path.write_text("\n".join(lines))
    print(f"  → {tex_path.relative_to(PROJECT_ROOT)}")


def append_ablation_macros(df: pd.DataFrame, drop_df: pd.DataFrame) -> None:
    """Append ablation summary macros to paper/tables/stats.tex."""
    import re

    stats_path = TABLE_DIR / "stats.tex"
    existing = stats_path.read_text(encoding="utf-8")

    # Strip any previous ablation block
    cleaned = re.sub(
        r"\n% Ablation: mean relative Delta.*",
        "",
        existing,
        flags=re.DOTALL,
    )

    # Compute mean relative Δ% per group per condition
    conditions = ["human_only", "mixed", "mouse_only"]
    cond_to_label = CONDITION_LABELS  # e.g. "human_only" -> "Human-only"
    cond_to_short = {"human_only": "Human", "mixed": "Mixed",
                     "mouse_only": "Mouse"}
    groups = {"structural": "Struct", "physicochemical": "Physchem",
              "sequential_evolutionary": "Seq"}

    macro_lines = ["\n% Ablation: mean relative Delta pct by group and condition"]
    macro_lines.append("% (auto-generated by generate_ablation_figures.py)")
    for group_key, group_short in groups.items():
        for cond in conditions:
            cond_short = cond_to_short[cond]
            subset = drop_df[
                (drop_df["group"] == GROUP_LABELS.get(group_key, group_key))
                & (drop_df["condition"] == cond_to_label[cond])
            ]
            mean_pct = subset["rel_drop_pct"].mean() if not subset.empty else 0.0
            sign = "+" if mean_pct >= 0 else ""
            macro_lines.append(
                f"\\newcommand{{\\abl{group_short}{cond_short}}}"
                f"{{${sign}{mean_pct:.1f}$}}"
            )

    # Best absolute F1 after physicochemical removal
    physchem_rows = df[df["ablation_condition"] == "drop_physicochemical"]
    best_abs = None
    best_abs_f1 = 0.0
    best_abs_cond = ""
    for _, row in physchem_rows.iterrows():
        for cond in conditions:
            f1_col = f"{cond}_f1"
            if row[f1_col] > best_abs_f1:
                best_abs_f1 = row[f1_col]
                best_abs = row
                best_abs_cond = cond

    if best_abs is not None:
        model_label = MODEL_LABELS.get(best_abs["model"], best_abs["model"])
        cond_label = {"human_only": "human-only", "mixed": "mixed",
                      "mouse_only": "mouse-only"}[best_abs_cond]
        # Compute relative change from full
        full_row = df[
            (df["model"] == best_abs["model"])
            & (df["ablation_condition"] == "full")
        ]
        if not full_row.empty:
            full_f1 = full_row[f"{best_abs_cond}_f1"].values[0]
            rel_pct = 100.0 * (best_abs_f1 - full_f1) / full_f1 if full_f1 else 0
        else:
            rel_pct = 0.0

        macro_lines.append("")
        macro_lines.append("% Ablation: notable absolute F1 scores "
                           "(features minus physicochemical)")
        macro_lines.append(
            f"\\newcommand{{\\ablBestAbsModel}}{{{model_label}}}"
        )
        macro_lines.append(
            f"\\newcommand{{\\ablBestAbsCond}}{{{cond_label}}}"
        )
        macro_lines.append(
            f"\\newcommand{{\\ablBestAbsF}}{{${best_abs_f1:.3f}$}}"
        )
        macro_lines.append(
            f"\\newcommand{{\\ablBestAbsDeltaPct}}"
            f"{{${rel_pct:+.1f}$}}"
        )

    # Per-model exemplar macros cited in the paper prose
    exemplars = [
        ("physicochemical", "knn", "human_only", "PhyschemKNNHuman"),
        ("physicochemical", "catboost", "human_only", "PhyschemCatBoostHuman"),
        ("structural", "catboost", "mouse_only", "StructCatBoostMouse"),
        ("structural", "random_forest", "mouse_only", "StructRFMouse"),
        ("sequential_evolutionary", "svm_linear", "mixed", "SeqSVMLinMixed"),
        ("sequential_evolutionary", "gaussian_nb", "mixed", "SeqGNBMixed"),
    ]
    macro_lines.append("")
    macro_lines.append("% Ablation: per-model exemplar macros for paper prose")
    for group_key, model_key, cond, macro_name in exemplars:
        row = drop_df[
            (drop_df["group"] == GROUP_LABELS.get(group_key, group_key))
            & (drop_df["model"] == model_key)
            & (drop_df["condition"] == cond_to_label[cond])
        ]
        pct = row["rel_drop_pct"].values[0] if not row.empty else 0.0
        sign = "+" if pct >= 0 else ""
        macro_lines.append(
            f"\\newcommand{{\\abl{macro_name}}}"
            f"{{${sign}{pct:.1f}$}}"
        )

    stats_path.write_text(
        cleaned + "\n".join(macro_lines) + "\n",
        encoding="utf-8",
    )
    print(f"  → ablation macros written to paper/tables/stats.tex")


def generate_reduced_features_table(
    df: pd.DataFrame,
    drop_df: pd.DataFrame,
) -> None:
    """Generate a LaTeX table* comparing full (50) vs reduced (17) feature sets.

    'Reduced' = drop_physicochemical (structural + sequential/evolutionary).
    """
    conditions = ["Human-only", "Mixed", "Mouse-only"]
    f1_col_map = {
        "Human-only": "human_only_f1",
        "Mixed": "mixed_f1",
        "Mouse-only": "mouse_only_f1",
    }

    lines = [
        r"\begin{table}[H]",
        r"  \centering",
        r"  \small",
        r"  \caption{Full (50~features) vs.\ reduced (17~features: structural",
        r"    $+$ sequential/evolutionary) macro \fone{} for all ten models.",
        r"    The reduced set is obtained by removing the 33~physicochemical",
        r"    features. $\Delta$\% is the relative change.}",
        r"  \label{tab:reduced_features}",
        r"  \begin{tabular}{l"
        r" S[table-format=1.3,round-mode=places,round-precision=3]"
        r" S[table-format=1.3,round-mode=places,round-precision=3]"
        r" S[table-format=+2.1,round-mode=places,round-precision=1]"
        r" S[table-format=1.3,round-mode=places,round-precision=3]"
        r" S[table-format=1.3,round-mode=places,round-precision=3]"
        r" S[table-format=+2.1,round-mode=places,round-precision=1]"
        r" S[table-format=1.3,round-mode=places,round-precision=3]"
        r" S[table-format=1.3,round-mode=places,round-precision=3]"
        r" S[table-format=+2.1,round-mode=places,round-precision=1]}",
        r"    \toprule",
        r"    & \multicolumn{3}{c}{Human-only}"
        r" & \multicolumn{3}{c}{Mixed}"
        r" & \multicolumn{3}{c}{Mouse-only} \\",
        r"    \cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}",
        r"    & {Full} & {Red.} & {$\Delta$\%}"
        r" & {Full} & {Red.} & {$\Delta$\%}"
        r" & {Full} & {Red.} & {$\Delta$\%} \\",
        r"    \midrule",
    ]

    models = sorted(df[df["ablation_condition"] == "full"]["model"].unique())
    # Accumulators for mean row
    full_acc: dict[str, list[float]] = {c: [] for c in conditions}
    red_acc: dict[str, list[float]] = {c: [] for c in conditions}
    delta_acc: dict[str, list[float]] = {c: [] for c in conditions}

    # First pass: collect all values to find best Δ% per condition
    row_data: list[tuple[str, dict[str, tuple[float, float, float]]]] = []
    for model in models:
        label = MODEL_LABELS.get(model, model)
        full_row = df[
            (df["model"] == model) & (df["ablation_condition"] == "full")
        ]
        red_row = df[
            (df["model"] == model)
            & (df["ablation_condition"] == "drop_physicochemical")
        ]
        if full_row.empty or red_row.empty:
            continue

        vals: dict[str, tuple[float, float, float]] = {}
        for cond in conditions:
            f1_col = f1_col_map[cond]
            f_full = full_row[f1_col].values[0]
            f_red = red_row[f1_col].values[0]
            rel = 100.0 * (f_red - f_full) / f_full if f_full else 0.0
            vals[cond] = (f_full, f_red, rel)
            full_acc[cond].append(f_full)
            red_acc[cond].append(f_red)
            delta_acc[cond].append(rel)
        row_data.append((label, vals))

    # Find highest improvement (max Δ%) per condition
    best_delta = {
        cond: max(delta_acc[cond]) for cond in conditions
    }

    # Second pass: emit rows, bolding Δ% > 10% and corresponding Red. F1
    for label, vals in row_data:
        cells = [f"    {label:<10}"]
        for cond in conditions:
            f_full, f_red, rel = vals[cond]
            bold = rel > 10.0
            red_str = f"{f_red:.3f}"
            delta_str = f"{rel:+.1f}"
            if bold:
                red_str = r"\bfseries " + red_str
                delta_str = r"\bfseries " + delta_str
            cells.append(f" & {f_full:.3f} & {{{red_str}}} & {{{delta_str}}}")
        lines.append("".join(cells) + r" \\")

    # Mean row
    lines.append(r"    \addlinespace")
    cells = [f"    {'Mean':<10}"]
    for cond in conditions:
        mf = np.nanmean(full_acc[cond])
        mr = np.nanmean(red_acc[cond])
        md = np.nanmean(delta_acc[cond])
        cells.append(f" & {mf:.3f} & {mr:.3f} & {md:+.1f}")
    lines.append("".join(cells) + r" \\")

    lines += [
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
        "",
    ]

    tex_path = TABLE_DIR / "reduced_features.tex"
    tex_path.write_text("\n".join(lines))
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

    single_df = compute_single_group_performance(df)

    print(f"  Computed {len(drop_df)} drop-group + {len(single_df)} single-group comparisons")

    print("\nGenerating merged ablation figure …")
    plot_ablation_merged(drop_df, single_df)

    print("\nGenerating ablation LaTeX table …")
    generate_ablation_table(df, drop_df)

    print("\nGenerating reduced-features LaTeX table …")
    generate_reduced_features_table(df, drop_df)

    print("\nUpdating ablation macros in stats.tex …")
    append_ablation_macros(df, drop_df)

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate ablation figures/tables")
    parser.add_argument("--data-source", default="cleaned_nodup")
    parser.add_argument("--encoding", default="combined")
    parser.add_argument(
        "--results-dir", default=None,
        help="Path to ablation results directory (default: results/ablation)",
    )
    args = parser.parse_args()
    if args.results_dir is not None:
        import sys as _sys
        _sys.modules[__name__].RESULTS_DIR = Path(args.results_dir)
    main(args.data_source, args.encoding)
