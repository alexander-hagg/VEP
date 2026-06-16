#!/usr/bin/env python3
"""
compute_feature_importance_perfold_v3.py — v3 post-hoc per-class summary.

This is the v3 counterpart to
[scripts/experiments/compute_feature_importance_perfold.py](../../../scripts/experiments/compute_feature_importance_perfold.py:1).
The v2 driver reads the saved per-fold models and computes
``permutation_importance`` on each.  The v3 driver in v3.0.0 is a
**summary** script: it reads the v3 species-transfer ``results.csv``
and reports the per-class 3-tuple (ΔF_LoF, ΔF_NnE, ΔF_GoF) and the
per-class paired Wilcoxon p-value, with no model re-fitting required.

The v3.0.0 species-transfer run does NOT save per-fold models by
default (the v3 driver passes ``--save-models false``).  This is a
deliberate trade-off: saving models for 10 models × 4 encodings × 5
folds × 10 seeds = 2000 model files would consume significant disk
space, and the v3 priority is the per-class readout (the v2 primary
readout per the AI's report §3.5 and the v2 E4 per-class Wilcoxon
test).  Future v3 releases can extend this driver to true permutation
importance once model persistence is enabled.

Usage:
    python scripts/experiments/compute_feature_importance_perfold_v3.py --help
    python scripts/experiments/compute_feature_importance_perfold_v3.py \\
        --output-dir results/zooimprovement_hpc_v3/species_transfer/6WTH_6BQN/v3_default

Version: v3.0.0  (created 2026-06-16).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure project root is importable.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    """Parse the v3 CLI arguments."""
    p = argparse.ArgumentParser(
        description="v3 post-hoc per-class summary (no model re-fitting in v3.0.0)"
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="v3 species-transfer output dir (e.g. results/zooimprovement_hpc_v3/species_transfer/6WTH_6BQN/v3_default/)",
    )
    return p.parse_args()


def _load_v3_results(output_dir: Path):
    """Load the v3 species-transfer results.csv and summary.json.

    Returns ``(results_df, summary)`` or ``(None, None)`` if the
    results.csv is missing.
    """
    results_path = output_dir / "results.csv"
    summary_path = output_dir / "summary.json"
    if not results_path.exists():
        print(f"ERROR: {results_path} does not exist; run run_comparison_v3.py first.", file=sys.stderr)
        return None, None
    import pandas as pd
    results_df = pd.read_csv(results_path)
    summary = {}
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
    return results_df, summary


def _summarise_per_class(results_df) -> dict:
    """Compute the per-class 3-tuple (ΔF_LoF, ΔF_NnE, ΔF_GoF) per (model, encoding)."""
    import numpy as np
    from scipy.stats import wilcoxon

    out: dict = {}
    for (model, encoding), group in results_df.groupby(["model", "encoding"]):
        v4 = group[group["condition"] == "human_only"].sort_values(["seed", "fold"])
        v5 = group[group["condition"] == "mixed"].sort_values(["seed", "fold"])
        if len(v4) != len(v5) or len(v4) == 0:
            continue
        # Parse the per_class_f1 JSON column.
        v4_pc = np.array([json.loads(v) for v in v4["per_class_f1"]])
        v5_pc = np.array([json.loads(v) for v in v5["per_class_f1"]])
        delta_pc = v5_pc - v4_pc
        delta_pc_mean = delta_pc.mean(axis=0).tolist()
        delta_pc_std = delta_pc.std(axis=0, ddof=1).tolist() if len(delta_pc) > 1 else [0, 0, 0]
        try:
            wilcoxon_ps = []
            for k in range(3):
                if np.allclose(delta_pc[:, k], 0):
                    wilcoxon_ps.append(float("nan"))
                else:
                    _, p = wilcoxon(delta_pc[:, k], zero_method="wilcox", alternative="two-sided")
                    wilcoxon_ps.append(float(p))
        except ImportError:
            wilcoxon_ps = [float("nan")] * 3

        out[f"{model}/{encoding}"] = {
            "n_pairs": int(len(delta_pc)),
            "delta_per_class_f1_mean": delta_pc_mean,
            "delta_per_class_f1_std": delta_pc_std,
            "wilcoxon_per_class_p": wilcoxon_ps,
        }
    return out


def main() -> int:
    """Run the v3 post-hoc per-class summary."""
    args = parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.exists():
        print(f"ERROR: output dir {output_dir} does not exist.", file=sys.stderr)
        return 1

    results_df, summary = _load_v3_results(output_dir)
    if results_df is None:
        return 1

    print(f"v3 per-class summary for {output_dir}")
    print(f"  n_rows: {len(results_df)}")
    if "model" in results_df.columns and "encoding" in results_df.columns:
        print(f"  models: {sorted(results_df['model'].unique())}")
        print(f"  encodings: {sorted(results_df['encoding'].unique())}")
    if "imbalance" in results_df.columns:
        print(f"  imbalance: {sorted(results_df['imbalance'].unique())}")
    print()

    per_class = _summarise_per_class(results_df)
    if not per_class:
        print("  (no paired V4/V5 cells found — make sure --per-class-report was on)")
        return 0

    # Pretty-print the per-class 3-tuple.
    print("Per-class 3-tuple (ΔF_LoF, ΔF_NnE, ΔF_GoF) and paired Wilcoxon p-value:")
    print("-" * 100)
    for cell, stats in per_class.items():
        delta_str = ", ".join(f"{x:+.3f}" for x in stats["delta_per_class_f1_mean"])
        std_str = ", ".join(f"{x:.3f}" for x in stats["delta_per_class_f1_std"])
        p_str = ", ".join(
            f"{p:.3f}" if not (p != p) else "NA"  # NaN check
            for p in stats["wilcoxon_per_class_p"]
        )
        print(f"  {cell:40s} | n={stats['n_pairs']:2d} | ΔF=[{delta_str}] | std=[{std_str}] | p=[{p_str}]")
    print("-" * 100)

    # Persist the per-class summary to a JSON file in the output dir.
    summary_path = output_dir / "per_class_summary.json"
    with open(summary_path, "w") as f:
        json.dump(per_class, f, indent=2, default=str)
    print(f"\nSaved per-class summary to {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
