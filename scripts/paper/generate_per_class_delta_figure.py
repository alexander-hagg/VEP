#!/usr/bin/env python3
"""
Generate a per-class ΔF1 bar chart for KNN, SVM-RBF, and XGBoost
under the combined (Features) encoding.

This is a central figure showing Δ per class (LoF, NnE, GoF) for the
three models, with significance markers from paired Wilcoxon tests.

Usage
-----
    python scripts/paper/generate_per_class_delta_figure.py
    python scripts/paper/generate_per_class_delta_figure.py --pdb 6BQN
    python scripts/paper/generate_per_class_delta_figure.py --pdb 6WTH_6BQN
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

# ── Paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "paper" / "figures" / "v3"

# ── PDB selection (set via --pdb or default) ──────────────────────────
PDB_ID = "6BQN"  # default, overridden by argparse

# ── Style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
})

CLASS_LABELS = ["LoF", "NnE", "GoF"]

# Full model label map (used for display after dynamic selection).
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

# Colours for each class — color-blind friendly (blue, orange, purple)
CLASS_COLORS = {"LoF": "#0072B2", "NnE": "#D55E00", "GoF": "#CC79A7"}

# Annotation:  ΔF1 colormap for bar edges
BAR_EDGE_COLOR = "#333333"


def wilcoxon_stars(p: float) -> str:
    """Return significance stars for a p-value."""
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return "ns"


def load_per_class_summary(path: Path) -> dict:
    """Load the per-class summary JSON."""
    with open(path) as f:
        return json.load(f)


def build_data(summary: dict) -> tuple:
    """Dynamically select top-3 models by average ΔF1 across all 3 classes.

    Reads all models from the summary, preferring ``combined_no_physchem``
    (no-physicochemical features) over the standard ``combined`` encoding
    when both are available for the same model.  Ranks by mean ΔF1 across
    LoF, NnE, and GoF, and returns:
        ``(data_dict, model_order_list)``
    """
    # Collect all models — prefer combined_no_physchem over combined when available
    model_entries = {}  # model -> (encoding, entry)
    for key, entry in summary.items():
        if not (key.endswith("/combined") or key.endswith("/combined_no_physchem")):
            continue
        model = key.split("/")[0]
        enc = key.split("/")[1]
        deltas = np.array(entry["delta_per_class_f1_mean"])
        if len(deltas) < 3 or np.all(np.isnan(deltas)):
            continue
        # Prefer combined_no_physchem over combined
        if model not in model_entries or enc == "combined_no_physchem":
            model_entries[model] = (enc, entry)

    candidates = []
    for model, (enc, entry) in model_entries.items():
        deltas = np.array(entry["delta_per_class_f1_mean"])
        avg_delta = float(np.nanmean(deltas))
        candidates.append((avg_delta, model, entry, enc))
        print(f"  Candidate: {model}/{enc}  (avg ΔF1={avg_delta:+.4f})")

    if len(candidates) < 3:
        print(f"  WARNING: Only {len(candidates)} models with combined encoding data "
              f"(need 3), using all available")
        top_n = candidates
    else:
        # Sort descending by avg ΔF1, take top 3
        candidates.sort(key=lambda x: x[0], reverse=True)
        top_n = candidates[:3]

    data = {}
    model_order = []
    for avg_delta, model, entry, enc in top_n:
        model_order.append(model)
        data[model] = {
            "deltas": np.array(entry["delta_per_class_f1_mean"]),
            "stds": np.array(entry["delta_per_class_f1_std"]),
            "p_values": np.array(entry["wilcoxon_per_class_p"]),
            "n_pairs": entry.get("n_pairs", 50),
            "encoding": enc,
        }
        print(f"  Selected: {model}/{enc}  (avg ΔF1={avg_delta:+.4f})")

    return data, model_order


def _draw_significance_bracket(ax, x1, x2, y_top, stars, bracket_height=0.008, fontsize=8, color="black"):
    """Draw a significance bracket with stars between two bar positions."""
    ax.plot([x1, x1, x2, x2],
            [y_top, y_top + bracket_height, y_top + bracket_height, y_top],
            lw=0.8, color=color)
    ax.text((x1 + x2) / 2, y_top + bracket_height + 0.005, stars,
            ha="center", va="bottom", fontsize=fontsize, color=color)


def generate_figure(data: dict, model_order: list, output_dir: Path):
    """Generate the per-class ΔF1 grouped bar chart."""
    n_models = len(model_order)
    n_classes = len(CLASS_LABELS)

    fig, ax = plt.subplots(figsize=(8, 5))

    # Bar positions
    x = np.arange(n_models)  # [0, 1, 2]
    width = 0.25             # bar width within each group
    spacing = 0.05           # small gap between bars within a group

    # Group offsets: centre the 3 bars around each x position
    offsets = np.linspace(-width, width, n_classes)  # [-0.25, 0, 0.25]

    # Track max y for significance bracket placement
    max_y = 0.0

    # Draw bars for each class
    for ci, cls in enumerate(CLASS_LABELS):
        means = []
        errors = []
        for mi, model in enumerate(model_order):
            if model not in data:
                means.append(0)
                errors.append(0)
            else:
                means.append(data[model]["deltas"][ci])
                errors.append(data[model]["stds"][ci] / np.sqrt(50))  # SEM

        bar_positions = x + offsets[ci]
        bars = ax.bar(
            bar_positions, means, width,
            yerr=errors,
            label=cls,
            color=CLASS_COLORS[cls],
            edgecolor=BAR_EDGE_COLOR,
            linewidth=0.8,
            capsize=3,
            error_kw={"linewidth": 1, "capthick": 1},
        )

        # Track max_y (bar top + error)
        for val, err in zip(means, errors):
            top = val + err
            if top > max_y:
                max_y = top

        # Annotate Δ values on bars
        for bi, (val, bar) in enumerate(zip(means, bars)):
            if val != 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (errors[bi] if errors[bi] else 0) + 0.005,
                    f"{val:+.3f}",
                    ha="center", va="bottom", fontsize=7, color="gray", style="italic",
                )

    # ── Significance markers ──
    bracket_pad = 0.02
    for mi, model in enumerate(model_order):
        if model not in data:
            continue
        p_vals = data[model]["p_values"]
        # Draw a significance bracket from the zero line to the bar top for each class
        for ci in range(n_classes):
            pv = p_vals[ci]
            stars = wilcoxon_stars(pv)
            if stars == "ns":
                continue
            x_pos = x[mi] + offsets[ci]
            bar_top = data[model]["deltas"][ci] + data[model]["stds"][ci] / np.sqrt(50)
            bracket_y = max(bar_top, 0) + bracket_pad + 0.015 * ci
            _draw_significance_bracket(
                ax,
                x_pos - width / 2 + 0.02,
                x_pos + width / 2 - 0.02,
                bracket_y,
                stars,
                bracket_height=0.008,
                fontsize=8,
                color="#333333",
            )

    # ── Axes ──
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS.get(m, m) for m in model_order], fontsize=12)
    ax.set_ylabel("Δ Macro F1 (Mixed − Human-only)", fontsize=12)
    pdb_display = PDB_ID.replace("_", "+")
    # Check if any selected model uses the no-physicochem encoding
    has_no_physchem = any(d.get("encoding") == "combined_no_physchem" for d in data.values())
    enc_label = "Features (no physchem)" if has_no_physchem else "Features"
    ax.set_title(
        f"Per-Class ΔF1 — {enc_label} Encoding ({pdb_display})",
        fontsize=13, fontweight="bold",
    )
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, zorder=0)

    # Legend
    ax.legend(
        title="Functional Class",
        fontsize=10, title_fontsize=11,
        loc="upper left",
    )

    # Y-axis limits — fixed range to match the all-features figure
    ax.set_ylim(-0.15, 0.3)

    # Grid
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.tight_layout()

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    fname = f"per_class_delta_bar_{PDB_ID}"
    fig.savefig(output_dir / f"{fname}.pdf")
    fig.savefig(output_dir / f"{fname}.png", dpi=300)
    print(f"  → Saved {output_dir / fname}.{{pdf,png}}")
    plt.close(fig)


def _load_model_summaries(pdb_dir, tag, encodings=None):
    """Load cell_summaries from per-(model, encoding, seed-group) summary.json files.

    Scans ``{pdb_dir}/{tag}_{encoding}_{model}_seeds*/summary.json`` for each
    encoding and model, and merges ``cell_summaries`` entries across seed groups.

    For the no-physicochem encoding (``combined_no_physchem``), the experiment
    saves ALL models in a single directory per seed group:
    ``{pdb_dir}/v3_hpc_no_physchem_seeds*/summary.json`` (the CSV has a ``model``
    column to distinguish them).

    For each (model, encoding) pair, statistics from all seed groups are merged:
    - ``delta_per_class_f1_mean``: weighted average across seed groups (by n_pairs)
    - ``delta_per_class_f1_std``: pooled std across seed groups
    - ``wilcoxon_per_class_p``: combined via Fisher's method

    Returns a dict keyed by ``"{model}/{encoding}"`` with the same structure
    as the old ``per_class_summary.json``.
    """
    import re
    from scipy import stats as scipy_stats

    if encodings is None:
        encodings = ["ordinal", "onehot", "fullseq", "combined", "combined_no_physchem"]

    seeds_pattern = re.compile(r"^(.*?)_seeds\d+_\d+$")

    # Group summary entries by (model, encoding) across seed-group dirs.
    # Key: (model_name, enc) -> list of cell_summary dicts
    grouped = {}

    for enc in encodings:
        if enc == "combined_no_physchem":
            # The no-physicochem experiment uses a different tag and saves ALL
            # models in a single directory per seed group.
            search_tag = "v3_hpc_no_physchem"
            seed_dirs = sorted(pdb_dir.glob(f"{search_tag}_seeds*"))
            for sd in seed_dirs:
                summary_path = sd / "summary.json"
                if not summary_path.exists():
                    continue
                try:
                    with open(summary_path) as f:
                        data = json.load(f)
                    for cs in data.get("cell_summaries", []):
                        model_name = cs.get("model", "unknown")
                        key = (model_name, "combined_no_physchem")
                        if key not in grouped:
                            grouped[key] = []
                        grouped[key].append(cs)
                except (json.JSONDecodeError, OSError, KeyError) as e:
                    print(f"  WARNING: Could not load {summary_path}: {e}")
                    continue
        else:
            model_dirs = sorted(pdb_dir.glob(f"{tag}_{enc}_*"))
            for md in model_dirs:
                # Infer model name: strip "{tag}_{enc}_" prefix, then strip _seeds* suffix
                dir_suffix = md.name[len(tag) + len(enc) + 2:]
                m = seeds_pattern.match(dir_suffix)
                model_name = m.group(1) if m else dir_suffix

                summary_path = md / "summary.json"
                if not summary_path.exists():
                    continue
                try:
                    with open(summary_path) as f:
                        data = json.load(f)
                    for cs in data.get("cell_summaries", []):
                        if cs.get("encoding") == enc:
                            key = (model_name, enc)
                            if key not in grouped:
                                grouped[key] = []
                            grouped[key].append(cs)
                except (json.JSONDecodeError, OSError, KeyError) as e:
                    print(f"  WARNING: Could not load {summary_path}: {e}")
                    continue

    # Merge statistics across seed groups for each (model, encoding).
    summary = {}
    for (model_name, enc), cs_list in grouped.items():
        key = f"{model_name}/{enc}"
        if len(cs_list) == 1:
            summary[key] = cs_list[0]
        else:
            # Weighted average of delta_per_class_f1_mean by n_pairs
            total_pairs = sum(cs.get("n_pairs", 0) for cs in cs_list)
            if total_pairs == 0:
                summary[key] = cs_list[0]
                continue

            n_classes = 3
            merged_delta_mean = []
            merged_delta_std = []
            merged_p = []

            for ci in range(n_classes):
                # Weighted mean
                weighted_sum = sum(
                    cs["delta_per_class_f1_mean"][ci] * cs.get("n_pairs", 0)
                    for cs in cs_list
                )
                merged_mean = weighted_sum / total_pairs
                merged_delta_mean.append(merged_mean)

                # Pooled std (assumes independent groups)
                var_sum = sum(
                    (cs["delta_per_class_f1_std"][ci] ** 2) * (cs.get("n_pairs", 0) - 1)
                    for cs in cs_list if cs.get("n_pairs", 0) > 1
                )
                n_total = sum(
                    cs.get("n_pairs", 0) for cs in cs_list if cs.get("n_pairs", 0) > 1
                )
                pooled_std = (var_sum / (n_total - len(cs_list))) ** 0.5 if n_total > len(cs_list) else 0.0
                merged_delta_std.append(pooled_std)

                # Combine p-values via Fisher's method
                valid_p = [
                    cs["wilcoxon_per_class_p"][ci]
                    for cs in cs_list
                    if not np.isnan(cs["wilcoxon_per_class_p"][ci])
                ]
                if len(valid_p) >= 2:
                    fisher_stat = -2.0 * np.sum(np.log(valid_p))
                    combined_p = 1.0 - scipy_stats.chi2.cdf(fisher_stat, 2 * len(valid_p))
                    merged_p.append(float(combined_p))
                elif len(valid_p) == 1:
                    merged_p.append(valid_p[0])
                else:
                    merged_p.append(float("nan"))

            summary[key] = {
                "model": model_name,
                "encoding": enc,
                "n_pairs": total_pairs,
                "delta_per_class_f1_mean": merged_delta_mean,
                "delta_per_class_f1_std": merged_delta_std,
                "wilcoxon_per_class_p": merged_p,
            }

    return summary


def main():
    global PDB_ID
    parser = argparse.ArgumentParser(
        description="Generate per-class ΔF1 bar chart for a given PDB structure."
    )
    parser.add_argument(
        "--pdb", type=str, default="6BQN",
        choices=["6BQN", "6WTH", "6WTH_6BQN"],
        help="PDB structure to use (default: 6BQN)",
    )
    args = parser.parse_args()
    PDB_ID = args.pdb

    species_base = (
        PROJECT_ROOT
        / "results"
        / "zooimprovement_hpc_v3"
        / "species_transfer"
        / PDB_ID
    )

    print(f"PDB: {PDB_ID}")
    print(f"Results dir: {species_base}")

    # ---- Try per-encoding layout first (old layout) ----
    results_dir = species_base / "v3_hpc_species_ssp_combined"
    summary_path = results_dir / "per_class_summary.json"
    if summary_path.exists():
        print("Loading per-class summary (per-encoding layout)...")
        summary = load_per_class_summary(summary_path)
        data, model_order = build_data(summary)
    else:
        # ---- Fall back to per-model layout (new layout) ----
        print("Loading per-class summary from per-model directories...")
        summary = _load_model_summaries(species_base, "v3_hpc_species_ssp")
        data, model_order = build_data(summary)

    if not data:
        print(f"ERROR: No model data found for combined encoding")
        print(f"  (looked in {species_base} for v3_hpc_species_ssp_combined*")
        sys.exit(1)

    print(f"\nTop-3 models by avg ΔF1 across all classes:")
    for model, d in data.items():
        print(f"  {model}:")
        for ci, cls in enumerate(CLASS_LABELS):
            print(f"    {cls}: Δ={d['deltas'][ci]:+.3f}, p={d['p_values'][ci]:.4f} {wilcoxon_stars(d['p_values'][ci])}")

    print("\nGenerating figure...")
    generate_figure(data, model_order, OUTPUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()