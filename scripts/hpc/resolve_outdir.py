#!/usr/bin/env python
"""
Helper: resolve output directory for HPC jobs.

v1 behaviour (no ``--output-subdir``): the path is auto-incremented
under ``results/<PDB_ID>/run_<N>/`` so each submission lands in a
fresh directory.

v2 behaviour (``--output-subdir STR`` or ``OUTPUT_SUBDIR=STR`` env):
the path is ``results/<output_subdir>/<experiment>/``.  The bash
scripts pass ``--output-subdir zooimprovement_hpc_v2`` so the v2
artefacts land in a separate subfolder and the v1 results stay
untouched.

Reads ``vep/config.py`` for the active PDB_ID and RESULTS_DIR.

Usage
-----
    # From bash – capture the path into a variable:
    OUTDIR=$(python scripts/hpc/resolve_outdir.py --experiment species_transfer)
    echo "$OUTDIR"   # e.g. results/6BQN/run_3/species_transfer

    # v2 (HPC weekend run):
    OUTDIR=$(python scripts/hpc/resolve_outdir.py --experiment species_transfer --output-subdir zooimprovement_hpc_v2)
    echo "$OUTDIR"   # results/zooimprovement_hpc_v2/species_transfer
"""
import argparse
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from vep.config import PDB_ID, RESULTS_DIR


def resolve_outdir(experiment: str, output_subdir: str | None = None) -> Path:
    """Return the resolved output directory for ``experiment``.

    If ``output_subdir`` is set (either via the arg or the
    ``OUTPUT_SUBDIR`` env var), the path is
    ``results/<output_subdir>/<experiment>/``; otherwise the v1
    ``results/<PDB_ID>/run_<N>/<experiment>/`` is returned.

    Parameters
    ----------
    experiment : str
        One of ``"species_transfer"``, ``"ablation"``, ``"feature_importance"``.
    output_subdir : str | None
        The subfolder name.  If ``None``, read from
        ``os.environ["OUTPUT_SUBDIR"]``; if neither is set, fall back
        to the v1 behaviour.
    """
    if output_subdir is None:
        output_subdir = os.environ.get("OUTPUT_SUBDIR")

    if output_subdir:
        # v2 (weekend HPC run) layout:
        #   results/<output_subdir>/<PDB_ID>/<experiment>/
        # The PDB_ID subfolder keeps the three structures (6BQN,
        # 6WTH, 6WTH_6BQN) isolated so a single output_subdir can
        # hold all three runs side-by-side without collisions.
        outdir = RESULTS_DIR / output_subdir / PDB_ID / experiment
        outdir.mkdir(parents=True, exist_ok=True)
        return outdir

    # v1 behaviour: auto-incrementing run_<N> under results/<PDB_ID>/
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
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True,
                        choices=["species_transfer", "ablation", "feature_importance"])
    parser.add_argument(
        "--output-subdir", default=None,
        help=("Subfolder under results/ to write into "
              "(default: read env OUTPUT_SUBDIR, fall back to "
              "results/<PDB_ID>/run_<N>/<experiment>/)."),
    )
    args = parser.parse_args()

    outdir = resolve_outdir(args.experiment, output_subdir=args.output_subdir)
    # Print so the calling bash script can capture it
    print(outdir)
