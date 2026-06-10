#!/usr/bin/env python3
"""
Evaluation & Visualisation for Improvement Experiments
======================================================

Collects results from all four improvement experiments and the baseline,
generates a comparison table and paper-ready figures.

Usage:
    conda activate vep
    python scripts/experiments/improvement/evaluate_improvements.py

Output: results/improvement/summary/
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]

BASELINE_PATH = (
    PROJECT_ROOT
    / "results"
    / "improvement"
    / "exp00_baseline"
    / "exp00_combined_lightgbm_curated.json"
)

EXPERIMENT_DIR = PROJECT_ROOT / "results" / "improvement"

OUTPUT_DIR = EXPERIMENT_DIR / "summary"

EXPERIMENT_LABELS = {
    "exp00_baseline": "Baseline (Standard CV)",
    "exp01": "StratifiedGroupKFold",
    "exp02": "Cost-Sensitive HP (LoF=4.7)",
    "exp03": "Threshold Tuning",
    "exp04": "SMOTENC Augmentation",
}


# ============================================================================
# HELPERS
# ============================================================================

def load_baseline() -> dict | None:
    """Load the matched baseline from exp00."""
    if not BASELINE_PATH.exists():
        print(f"  WARNING: baseline not found at {BASELINE_PATH}")
        return None
    with open(BASELINE_PATH) as f:
        data = json.load(f)
    return {
        "label": "Baseline (Standard CV)",
        "mean_f1": data["overall_mean_f1"],
        "std_f1": data["overall_std_f1"],
        "per_seed_f1": data["per_seed_f1"],
        "n_seeds": len(data["per_seed_f1"]),
        "key_metric": "Standard nested CV",
    }


def discover_experiments() -> list[dict]:
    """Scan results/improvement/exp*/ for JSON files matching
    exp*_combined_lightgbm_curated.json, excluding exp00_baseline
    (loaded separately as the reference baseline)."""
    results = []
    pattern = "exp*_combined_lightgbm_curated.json"
    for fpath in EXPERIMENT_DIR.rglob(pattern):
        # Skip baseline — it's loaded separately
        if "exp00_baseline" in str(fpath):
            continue
        with open(fpath) as f:
            data = json.load(f)

        # Determine human-readable label
        exp_id = data.get("experiment", fpath.parent.name)
        label = EXPERIMENT_LABELS.get(exp_id, exp_id)

        # Extract common fields
        entry = {
            "file": fpath,
            "label": label,
            "experiment": exp_id,
            "model": data.get("model", "?"),
            "encoding": data.get("encoding", "?"),
            "mean_f1": data.get("overall_mean_f1", None),
            "std_f1": data.get("overall_std_f1", None),
            "per_seed_f1": data.get("per_seed_f1", []),
            "fold_f1s": None,
            "n_seeds": len(data.get("per_seed_f1", [])),
            "n_folds": data.get("n_outer_folds", None),
            "n_trials": data.get("n_trials", None),
            "n_samples": data.get("n_samples", None),
            "n_features": data.get("n_features", None),
        }

        # Collect all fold-level F1s from seed_results if available
        all_folds = []
        for sr in data.get("seed_results", []):
            all_folds.extend(sr.get("fold_f1s", []))
        if all_folds:
            entry["fold_f1s"] = all_folds

        # Experiment-specific metrics
        if exp_id == "exp02_cost_sensitive_hp":
            entry["key_metric"] = (
                f"LoF weight={data.get('mean_best_lof_weight', '?'):.2f}"
            )
        elif exp_id == "exp03_threshold_tuning":
            w = data.get("mean_learned_weights", None)
            if w:
                entry["key_metric"] = (
                    f"weights=[{w[0]:.2f}, {w[1]:.2f}, {w[2]:.2f}]"
                )
            else:
                entry["key_metric"] = "—"
        elif exp_id == "exp04_smotenc_augmentation":
            entry["key_metric"] = (
                f"k={data.get('smote_k_neighbors', '?')}"
            )
        else:
            entry["key_metric"] = "—"

        results.append(entry)

    return results


def build_summary_dataframe(baseline: dict | None,
                            experiments: list[dict]) -> pd.DataFrame:
    """Build a clean comparison DataFrame."""
    rows = []

    if baseline is not None:
        rows.append({
            "Experiment": baseline["label"],
            "Mean F1": baseline["mean_f1"],
            "Std F1": baseline["std_f1"],
            "Δ vs Baseline": "—",
            "Seeds": baseline["n_seeds"],
            "Key Metric": baseline["key_metric"],
        })

    for exp in sorted(experiments, key=lambda x: x.get("mean_f1", 0) or 0,
                      reverse=True):
        delta = (exp["mean_f1"] - baseline["mean_f1"]) if (
            baseline and exp["mean_f1"] is not None
        ) else None
        delta_str = f"{delta:+.4f}" if delta is not None else "—"

        rows.append({
            "Experiment": exp["label"],
            "Mean F1": exp["mean_f1"],
            "Std F1": exp["std_f1"],
            "Δ vs Baseline": delta_str,
            "Seeds": exp["n_seeds"],
            "Key Metric": exp["key_metric"],
        })

    df = pd.DataFrame(rows)
    return df


# ============================================================================
# VISUALISATIONS
# ============================================================================

def plot_comparison_bar(baseline: dict | None,
                         experiments: list[dict],
                         output_dir: Path):
    """Paper-ready bar chart: mean F1 ± std per experiment, baseline horizontal line."""
    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=150)

    labels = []
    means = []
    stds = []

    # Baseline first
    if baseline is not None:
        labels.append(baseline["label"])
        means.append(baseline["mean_f1"])
        stds.append(baseline["std_f1"])

    # Experiments sorted by mean F1 descending
    sorted_exps = sorted(experiments, key=lambda x: x.get("mean_f1", 0) or 0,
                         reverse=True)
    for exp in sorted_exps:
        short = exp["label"].replace(" (LoF=4.7)", "")
        labels.append(short)
        means.append(exp["mean_f1"] if exp["mean_f1"] is not None else 0)
        stds.append(exp["std_f1"] if exp["std_f1"] is not None else 0)

    # Use muted, publication-friendly colours
    n = len(labels)
    colours = ["#4C72B0"] + ["#DD8452"] * (n - 1)  # baseline = blue, rest = orange

    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=3, color=colours, width=0.55,
                  edgecolor="white", linewidth=0.5, error_kw={"linewidth": 1.0})

    # Baseline reference line at 0.5 (round number near 0.47)
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

    ax.set_ylabel("Macro F1", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, rotation=20, ha="right")
    ax.set_ylim(0.3, 0.6)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.tick_params(axis="both", labelsize=8)

    # Annotate bars with value
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + std + 0.008,
                f"{mean:.3f}", ha="center", va="bottom", fontsize=7,
                color="black")

    ax.set_title("Improvement Experiments — LightGBM, Combined Encoding",
                 fontsize=9, fontweight="bold")

    fig.tight_layout()
    path = output_dir / "improvement_comparison_bar.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")

    return fig


def plot_f1_boxplot(baseline: dict | None,
                    experiments: list[dict],
                    output_dir: Path):
    """Box plot of per-seed F1 distributions per experiment."""
    fig, ax = plt.subplots(figsize=(5, 3.2), dpi=150)

    all_data = []
    all_labels = []

    if baseline is not None and baseline.get("per_seed_f1"):
        all_data.append(baseline["per_seed_f1"])
        all_labels.append("Baseline")

    for exp in sorted(experiments, key=lambda x: x.get("mean_f1", 0) or 0,
                      reverse=True):
        if exp.get("per_seed_f1"):
            all_data.append(exp["per_seed_f1"])
            short = exp["label"].replace(" (LoF=4.7)", "")
            all_labels.append(short)

    if not all_data:
        print("  No per-seed F1 data for box plot — skipping")
        plt.close(fig)
        return

    bp = ax.boxplot(all_data, patch_artist=True, widths=0.45,
                    medianprops={"color": "black", "linewidth": 1.2})

    # Colour baseline differently
    colours = ["#4C72B0"] + ["#DD8452"] * (len(all_data) - 1)
    for patch, colour in zip(bp["boxes"], colours):
        patch.set_facecolor(colour)
        patch.set_alpha(0.7)

    ax.set_xticklabels(all_labels, fontsize=7, rotation=20, ha="right")
    ax.set_ylabel("Macro F1", fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    ax.set_title("Per-Seed F1 Distribution", fontsize=9, fontweight="bold")

    fig.tight_layout()
    path = output_dir / "improvement_f1_boxplot.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def add_note_about_missing_seeds(experiments: list[dict], output_dir: Path):
    """Write a short note if some experiments used fewer seeds."""
    low_seed_exps = [e for e in experiments if e["n_seeds"] is not None and e["n_seeds"] < 5]
    if low_seed_exps:
        note_path = output_dir / "note_on_seeds.txt"
        with open(note_path, "w") as f:
            f.write("Results marked with fewer than 5 seeds should be interpreted\n")
            f.write("cautiously — variance estimates are less reliable.\n\n")
            for e in low_seed_exps:
                f.write(f"  {e['label']}: {e['n_seeds']} seed(s)\n")
        print(f"  Saved note: {note_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("Improvement Experiments — Evaluation")
    print("=" * 60)

    # Load baseline
    print("\n[1/4] Loading baseline...")
    baseline = load_baseline()
    if baseline:
        print(f"  Baseline: {baseline['mean_f1']:.4f} ± {baseline['std_f1']:.4f} "
              f"({baseline['n_seeds']} seeds)")
    else:
        print("  No baseline found — comparison limited.")

    # Discover experiments
    print("\n[2/4] Discovering experiment results...")
    experiments = discover_experiments()
    if not experiments:
        print("  No experiment results found.")
        print(f"  Searched: {EXPERIMENT_DIR / 'exp*/*.json'}")
        sys.exit(0)

    experiments.sort(key=lambda x: x.get("mean_f1", 0) or 0, reverse=True)
    for exp in experiments:
        n_seeds = exp["n_seeds"]
        n_folds = exp["n_folds"]
        total_fits = n_seeds * n_folds if n_seeds and n_folds else "?"
        print(f"  {exp['label']:30s}  F1={exp['mean_f1']:.4f} ± {exp['std_f1']:.4f}  "
              f"({n_seeds} seeds, {total_fits} fits)")

    # Build summary table
    print("\n[3/4] Building summary table...")
    df = build_summary_dataframe(baseline, experiments)
    print()
    print(df.to_string(index=False))
    print()

    # Save table
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "improvement_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Saved table: {csv_path}")

    # LaTeX table
    tex_path = OUTPUT_DIR / "improvement_comparison.tex"
    with open(tex_path, "w") as f:
        f.write(df.to_string(index=False))
    print(f"  Saved LaTeX: {tex_path}")

    # Visualisations
    print("\n[4/4] Generating figures...")
    plot_comparison_bar(baseline, experiments, OUTPUT_DIR)
    plot_f1_boxplot(baseline, experiments, OUTPUT_DIR)
    add_note_about_missing_seeds(experiments, OUTPUT_DIR)

    print(f"\n{'='*60}")
    print(f"All outputs saved to: {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()