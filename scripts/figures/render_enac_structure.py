#!/usr/bin/env python3
"""
Render the ENaC trimer (PDB 6BQN) with PyMOL for use in the pipeline
overview figure.  Chains A/B/C (alpha/beta/gamma) are shown as cartoons
in distinct colours on a transparent background.

Usage
-----
    python scripts/figures/render_enac_structure.py
    python scripts/figures/render_enac_structure.py --output scripts/figures/enac_structure.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pymol import cmd

# ── Colours (match the figure palette) ────────────────────────────────
CHAIN_COLORS = {
    "A": "skyblue",   # alpha
    "B": "salmon",    # beta
    "C": "palegreen", # gamma
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdb",
        type=Path,
        default=Path("data/raw/structure_files/6BQN.pdb"),
        help="Path to the PDB file (default: 6BQN).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("scripts/figures/enac_structure.png"),
        help="Output PNG path.",
    )
    args = parser.parse_args()

    cmd.reinitialize()
    cmd.load(str(args.pdb), "enac")
    cmd.hide("everything")
    cmd.show("cartoon")
    cmd.set("cartoon_transparency", 0.15)

    for chain, color in CHAIN_COLORS.items():
        cmd.color(color, f"enac and chain {chain}")

    # Orient the trimer for a pleasing view
    cmd.orient("enac")
    cmd.turn("y", 20)
    cmd.turn("x", -10)

    cmd.set("ray_opaque_background", 0)
    cmd.set("ray_shadows", 0)
    cmd.bg_color("white")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cmd.set("ray_trace_frames", 1)
    cmd.png(str(args.output), width=1200, height=1200, dpi=300, ray=1)
    print(f"Rendered ENaC structure to: {args.output}")


if __name__ == "__main__":
    main()