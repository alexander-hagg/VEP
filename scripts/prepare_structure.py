#!/usr/bin/env python
"""
Prepare a PDB structure file for use in the VEP pipeline.

Converts a .pdb file to:
  - <name>.cif   (mmCIF format, read by MMCIFParser)
  - <name>.dssp  (DSSP secondary-structure, read by make_dssp_dict)

Usage:
    python scripts/prepare_structure.py data/raw/structure_files/6WTH_6BQN_fixed.pdb
    python scripts/prepare_structure.py data/raw/structure_files/6WTH_6BQN_fixed.pdb --outdir /custom/dir
"""

import argparse
import subprocess
import sys
from pathlib import Path

from Bio.PDB import MMCIFIO, PDBParser


def pdb_to_cif(pdb_path: Path, cif_path: Path) -> None:
    """Parse a PDB file and write it as mmCIF."""
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure(pdb_path.stem, str(pdb_path))
    io = MMCIFIO()
    io.set_structure(structure)
    io.save(str(cif_path))
    print(f"  Written CIF: {cif_path}")


def cif_to_dssp(cif_path: Path, dssp_path: Path) -> None:
    """Run mkdssp on a CIF file and write the DSSP output."""
    result = subprocess.run(
        ["mkdssp", str(cif_path), str(dssp_path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        print(f"  mkdssp stderr:\n{result.stderr}", file=sys.stderr)
        raise RuntimeError(f"mkdssp failed with exit code {result.returncode}")
    print(f"  Written DSSP: {dssp_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert PDB → CIF + DSSP")
    parser.add_argument(
        "pdb_file",
        type=Path,
        help="Input .pdb file (e.g. data/raw/structure_files/6WTH_6BQN_fixed.pdb)",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="Output directory (default: same directory as the input file)",
    )
    args = parser.parse_args()

    pdb_path: Path = args.pdb_file.resolve()
    if not pdb_path.exists():
        sys.exit(f"ERROR: PDB file not found: {pdb_path}")
    if pdb_path.suffix.lower() != ".pdb":
        sys.exit(f"ERROR: Expected a .pdb file, got: {pdb_path}")

    outdir: Path = args.outdir.resolve() if args.outdir else pdb_path.parent
    outdir.mkdir(parents=True, exist_ok=True)

    stem = pdb_path.stem
    cif_path = outdir / f"{stem}.cif"
    dssp_path = outdir / f"{stem}.dssp"

    print(f"Input PDB : {pdb_path}")
    print(f"Output dir: {outdir}")

    print("\n[1/2] Converting PDB → CIF ...")
    pdb_to_cif(pdb_path, cif_path)

    print("\n[2/2] Running mkdssp CIF → DSSP ...")
    cif_to_dssp(cif_path, dssp_path)

    print(f"\nDone. Files ready for VEP pipeline:")
    print(f"  CIF  : {cif_path}")
    print(f"  DSSP : {dssp_path}")
    print(f"\nTo use in experiments, pass PDB_ID={stem}")


if __name__ == "__main__":
    main()
