#!/usr/bin/env python
"""
Helper: resolve output directory as ``results/<PDB_ID>/run_<N>/``.

Reads ``vep/config.py`` for the active PDB_ID and auto-increments N
so each submission lands in a fresh directory.

Usage
-----
    # From bash – capture the path into a variable:
    OUTDIR=$(python scripts/hpc/resolve_outdir.py --experiment species_transfer)
    echo "$OUTDIR"   # e.g. results/6BQN/run_3/species_transfer
"""
import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from vep.config import PDB_ID, RESULTS_DIR


def resolve_outdir(experiment: str) -> Path:
    """Return the next available ``results/<PDB_ID>/run_<N>/<experiment>/`` path."""
    base = RESULTS_DIR / PDB_ID
    base.mkdir(parents=True, exist_ok=True)

    # Find existing run directories
    existing = [d for d in base.iterdir() if d.is_dir() and d.name.startswith("run_")]
    run_nums = []
    for d in existing:
        try:
            run_nums.append(int(d.name.split("_")[1]))
        except (IndexError, ValueError):
            pass

    next_run = max(run_nums) + 1 if run_nums else 1
    outdir = base / f"run_{next_run}" / experiment
    return outdir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True,
                        choices=["species_transfer", "ablation", "feature_importance"])
    args = parser.parse_args()

    outdir = resolve_outdir(args.experiment)
    # Print so the calling bash script can capture it
    print(outdir)
