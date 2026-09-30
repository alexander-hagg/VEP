#!/usr/bin/env python3
"""
Generate a presentation figure showing the high-level analysis pipeline.

The figure is a balanced four-panel schematic (left → right), where each
step gets equal visual weight and contains a small data visualization:

    1. Human ENaC data   — rendered ENaC trimer (PDB 6BQN) + labelled
                           human variant table (position / WT / variant / label)
    2. Add mouse data    — human reference sequence with mouse variants
                           mapped onto human coordinates (alignment view)
    3. Encode data       — example mutation (N510C) transformed into a
                           feature vector (one-hot strip + descriptor chips)
    4. Train ML model    — train/validate/test split + per-class prediction
                           bars (LoF / NnE / GoF)

Usage
-----
    python scripts/figures/generate_pipeline_overview_figure.py
    python scripts/figures/generate_pipeline_overview_figure.py --output output.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ── Style ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# Colour palette (colour-blind friendly, matches project style)
PANEL_COLORS = {
    "human": "#4C72B0",   # blue
    "mouse": "#DD8452",   # orange
    "encode": "#55A868",  # green
    "ml": "#C44E52",      # red
}

LABEL_COLORS = {
    "LoF": "#C44E52",   # red
    "NnE": "#55A868",   # green
    "GoF": "#4C72B0",   # blue
}

# Real data summary (from data/processed/cleaned_mutations.csv)
N_HUMAN = 85
N_MOUSE = 277
N_TOTAL = N_HUMAN + N_MOUSE

# Example mutation used in the encoding panel
EXAMPLE = {
    "species": "mouse",
    "subunit": "α",
    "position": 510,
    "wt": "N",
    "variant": "C",
}

# Human reference sequence snippet (alpha subunit, positions ~505-515)
HUMAN_SEQ = "G N V T A N N N F K R"
MOUSE_SEQ = "G N V T A N N N F K R"
# Mouse variant at position 510: N -> C
MOUSE_VAR = "G N V T A N C N F K R"


def draw_panel(
    ax,
    x,
    y,
    w,
    h,
    title,
    subtitle,
    color,
    title_fs=17,
    sub_fs=11,
):
    """Draw a rounded panel with a coloured header band."""
    # Panel background
    panel = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        linewidth=1.5,
        edgecolor=color,
        facecolor="white",
    )
    ax.add_patch(panel)

    # Header band
    header_h = h * 0.16
    header = FancyBboxPatch(
        (x, y + h - header_h),
        w,
        header_h,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        linewidth=0,
        edgecolor="none",
        facecolor=color,
    )
    ax.add_patch(header)
    ax.text(
        x + w / 2,
        y + h - header_h / 2,
        title,
        ha="center",
        va="center",
        fontsize=title_fs,
        fontweight="bold",
        color="white",
    )
    ax.text(
        x + w / 2,
        y + h - header_h - 0.35,
        subtitle,
        ha="center",
        va="center",
        fontsize=sub_fs,
        color=color,
        style="italic",
    )


def draw_arrow(ax, x1, x2, y):
    """Draw a horizontal arrow between two points at height y."""
    arrow = FancyArrowPatch(
        (x1, y),
        (x2, y),
        arrowstyle="-|>",
        mutation_scale=40,
        linewidth=3.0,
        color="black",
    )
    ax.add_patch(arrow)


def draw_variant_table(ax, x, y, w, h, rows):
    """Draw a small table of variants (position / WT / variant / label)."""
    n_rows = len(rows)
    row_h = h / n_rows
    col_ws = [w * 0.30, w * 0.15, w * 0.20, w * 0.35]

    # Header
    headers = ["Pos", "WT", "Var", "Label"]
    cx = x
    for cw, hdr in zip(col_ws, headers):
        ax.add_patch(plt.Rectangle(
            (cx, y + h - row_h), cw, row_h,
            facecolor="#f0f0f0", edgecolor="#cccccc", linewidth=0.6,
        ))
        ax.text(cx + cw / 2, y + h - row_h / 2, hdr,
                ha="center", va="center", fontsize=7.5, fontweight="bold",
                color="#333333")
        cx += cw

    # Rows
    for i, (pos, wt, var, label) in enumerate(rows):
        ry = y + h - (i + 2) * row_h
        cx = x
        for cw, val in zip(col_ws, [pos, wt, var, label]):
            ax.add_patch(plt.Rectangle(
                (cx, ry), cw, row_h,
                facecolor="white", edgecolor="#cccccc", linewidth=0.6,
            ))
            if val == label:  # label column
                ax.text(cx + cw / 2, ry + row_h / 2, val,
                        ha="center", va="center", fontsize=7.5,
                        fontweight="bold", color=LABEL_COLORS.get(val, "#333"))
            else:
                ax.text(cx + cw / 2, ry + row_h / 2, val,
                        ha="center", va="center", fontsize=7.5, color="#333")
            cx += cw


def draw_sequence_alignment(ax, x, y, w, h, ref_seq, var_seq, var_pos):
    """Draw a mini sequence alignment with a highlighted variant position."""
    residues = ref_seq.split()
    n = len(residues)
    cell_w = w / n
    cell_h = h / 2

    # Reference row (human)
    for i, aa in enumerate(residues):
        cx = x + i * cell_w
        ax.add_patch(plt.Rectangle(
            (cx, y + cell_h), cell_w, cell_h,
            facecolor="#e8f0fa", edgecolor="#cccccc", linewidth=0.5,
        ))
        ax.text(cx + cell_w / 2, y + cell_h + cell_h / 2, aa,
                ha="center", va="center", fontsize=8, color="#1a3a5c")

    # Variant row (mouse) with highlighted mutation
    var_residues = var_seq.split()
    for i, aa in enumerate(var_residues):
        cx = x + i * cell_w
        is_var = (i == var_pos)
        face = "#fde8d7" if is_var else "#fdf3ea"
        ax.add_patch(plt.Rectangle(
            (cx, y), cell_w, cell_h,
            facecolor=face, edgecolor="#cccccc", linewidth=0.5,
        ))
        ax.text(cx + cell_w / 2, y + cell_h / 2, aa,
                ha="center", va="center", fontsize=8,
                fontweight="bold" if is_var else "normal",
                color="#8a4a12" if is_var else "#5a3a1a")

    # Labels
    ax.text(x - 0.4, y + cell_h + cell_h / 2, "H",
            ha="right", va="center", fontsize=8, fontweight="bold", color="#4C72B0")
    ax.text(x - 0.4, y + cell_h / 2, "M",
            ha="right", va="center", fontsize=8, fontweight="bold", color="#DD8452")

    # Mapping arrow annotation
    ax.annotate(
        "mapped to human coords",
        xy=(x + (var_pos + 0.5) * cell_w, y + cell_h),
        xytext=(x + w / 2, y + h + 0.6),
        ha="center", va="bottom",
        fontsize=7.5, color="#8a4a12", style="italic",
        arrowprops=dict(arrowstyle="->", color="#8a4a12", lw=1.0,
                        connectionstyle="arc3,rad=0.2"),
    )


def draw_encoding(ax, x, y, w, h):
    """Draw the encoding panel: example mutation -> feature vector."""
    # Example mutation label
    ax.text(x + w / 2, y + h - 0.4,
            f"{EXAMPLE['subunit']} {EXAMPLE['wt']}{EXAMPLE['position']}{EXAMPLE['variant']}",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#2d5a2d")

    # One-hot style feature strip (sparse bars)
    strip_y = y + h * 0.42
    strip_h = h * 0.30
    n_feats = 20
    feat_w = w / n_feats
    rng = np.random.default_rng(42)
    active = rng.choice(n_feats, size=5, replace=False)
    for i in range(n_feats):
        cx = x + i * feat_w
        is_active = i in active
        ax.add_patch(plt.Rectangle(
            (cx, strip_y), feat_w * 0.8, strip_h,
            facecolor="#55A868" if is_active else "#e8e8e8",
            edgecolor="none",
        ))
    ax.text(x + w / 2, strip_y - 0.35, "one-hot feature vector",
            ha="center", va="center", fontsize=7.5, color="#555")

    # Descriptor chips
    chips = ["ordinal", "one-hot", "full-seq", "descriptors"]
    chip_w = w / len(chips) - 0.3
    chip_h = h * 0.13
    chip_y = y + 0.3
    for i, c in enumerate(chips):
        cx = x + i * (chip_w + 0.3)
        ax.add_patch(FancyBboxPatch(
            (cx, chip_y), chip_w, chip_h,
            boxstyle="round,pad=0.01,rounding_size=0.01",
            linewidth=0.8, edgecolor="#55A868", facecolor="#eaf5ec",
        ))
        ax.text(cx + chip_w / 2, chip_y + chip_h / 2, c,
                ha="center", va="center", fontsize=7, color="#2d5a2d")


def draw_ml_panel(ax, x, y, w, h):
    """Draw the ML panel: split bar + per-class prediction bars."""
    # Train/validate/test split bar
    split_y = y + h * 0.55
    split_h = h * 0.18
    splits = [("train", 0.70, "#4C72B0"), ("val", 0.15, "#DD8452"),
              ("test", 0.15, "#55A868")]
    cx = x
    for name, frac, color in splits:
        sw = w * frac
        ax.add_patch(plt.Rectangle(
            (cx, split_y), sw, split_h,
            facecolor=color, edgecolor="white", linewidth=0.8,
        ))
        ax.text(cx + sw / 2, split_y + split_h / 2, name,
                ha="center", va="center", fontsize=7.5, fontweight="bold",
                color="white")
        cx += sw
    ax.text(x + w / 2, split_y - 0.35, "train / validate / test split",
            ha="center", va="center", fontsize=7.5, color="#555")

    # Per-class prediction bars (LoF / NnE / GoF)
    bar_y = y + 0.3
    bar_h = h * 0.16
    labels = ["LoF", "NnE", "GoF"]
    values = [0.55, 0.85, 0.70]  # illustrative F1-style values
    n = len(labels)
    group_w = w / n
    for i, (lab, val) in enumerate(zip(labels, values)):
        cx = x + i * group_w
        # Background track
        ax.add_patch(plt.Rectangle(
            (cx + group_w * 0.15, bar_y), group_w * 0.7, bar_h,
            facecolor="#f0f0f0", edgecolor="none",
        ))
        # Value bar
        ax.add_patch(plt.Rectangle(
            (cx + group_w * 0.15, bar_y), group_w * 0.7 * val, bar_h,
            facecolor=LABEL_COLORS[lab], edgecolor="none",
        ))
        ax.text(cx + group_w / 2, bar_y + bar_h + 0.25, lab,
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
                color=LABEL_COLORS[lab])
        ax.text(cx + group_w / 2, bar_y + bar_h / 2, f"{val:.2f}",
                ha="center", va="center", fontsize=7, color="white",
                fontweight="bold")
    ax.text(x + w / 2, bar_y - 0.35, "per-class prediction (F1)",
            ha="center", va="center", fontsize=7.5, color="#555")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("scripts/figures/pipeline_overview.png"),
        help="Output image path (png/pdf/svg).",
    )
    parser.add_argument(
        "--structure",
        type=Path,
        default=Path("scripts/figures/enac_structure.png"),
        help="Rendered ENaC structure image (PNG).",
    )
    args = parser.parse_args()

    # ── Layout ────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(20, 7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    ax.axis("off")

    panel_w = 21.0
    panel_h = 22.0
    y = 4.0
    x_positions = [1.5, 26.5, 51.5, 76.5]
    arrow_gap = 1.0

    # ── Panel 1: Human ENaC data ─────────────────────────────────────
    x1 = x_positions[0]
    draw_panel(
        ax, x1, y, panel_w, panel_h,
        "Human ENaC data",
        f"{N_HUMAN} labelled variants",
        PANEL_COLORS["human"],
    )

    # Structure image (left side of panel)
    img = plt.imread(args.structure)
    img_w = panel_w * 0.42
    img_h = img_w  # square
    img_x = x1 + 0.8
    img_y = y + panel_h * 0.30
    ax.imshow(img, extent=(img_x, img_x + img_w, img_y, img_y + img_h),
              aspect="equal", zorder=3)
    ax.text(img_x + img_w / 2, img_y - 0.5, "ENaC trimer (PDB 6BQN)",
            ha="center", va="center", fontsize=7.5, color="#555", style="italic")

    # Variant table (right side of panel)
    table_x = x1 + img_w + 1.2
    table_w = panel_w - img_w - 2.0
    table_h = panel_h * 0.55
    table_y = y + panel_h * 0.30
    rows = [
        ("334", "A", "T", "NnE"),
        ("441", "Q", "C", "LoF"),
        ("510", "N", "C", "GoF"),
        ("557", "E", "C", "NnE"),
    ]
    draw_variant_table(ax, table_x, table_y, table_w, table_h, rows)

    # ── Panel 2: Add mouse data ──────────────────────────────────────
    x2 = x_positions[1]
    draw_panel(
        ax, x2, y, panel_w, panel_h,
        "Add mouse data",
        f"{N_MOUSE} variants mapped to human",
        PANEL_COLORS["mouse"],
    )

    # Sequence alignment (human ref vs mouse variant)
    align_w = panel_w * 0.85
    align_h = panel_h * 0.42
    align_x = x2 + (panel_w - align_w) / 2
    align_y = y + panel_h * 0.30
    draw_sequence_alignment(
        ax, align_x, align_y, align_w, align_h,
        HUMAN_SEQ, MOUSE_VAR, var_pos=5,
    )

    # Species counter
    ax.text(x2 + panel_w / 2, y + panel_h * 0.16,
            f"human {N_HUMAN}  +  mouse {N_MOUSE}  =  {N_TOTAL} variants",
            ha="center", va="center", fontsize=10, fontweight="bold",
            color="#8a4a12")

    # ── Panel 3: Encode data ─────────────────────────────────────────
    x3 = x_positions[2]
    draw_panel(
        ax, x3, y, panel_w, panel_h,
        "Encode data",
        "mutations → features",
        PANEL_COLORS["encode"],
    )
    enc_x = x3 + panel_w * 0.08
    enc_w = panel_w * 0.84
    enc_h = panel_h * 0.80
    enc_y = y + panel_h * 0.10
    draw_encoding(ax, enc_x, enc_y, enc_w, enc_h)

    # ── Panel 4: Train ML model ──────────────────────────────────────
    x4 = x_positions[3]
    draw_panel(
        ax, x4, y, panel_w, panel_h,
        "Train ML model",
        "predict variant effect",
        PANEL_COLORS["ml"],
    )
    ml_x = x4 + panel_w * 0.08
    ml_w = panel_w * 0.84
    ml_h = panel_h * 0.80
    ml_y = y + panel_h * 0.10
    draw_ml_panel(ax, ml_x, ml_y, ml_w, ml_h)

    # ── Arrows between panels ────────────────────────────────────────
    y_arrow = y + panel_h / 2
    for i in range(3):
        x1a = x_positions[i] + panel_w + arrow_gap
        x2a = x_positions[i + 1] - arrow_gap
        draw_arrow(ax, x1a, x2a, y_arrow)

    # ── Save ─────────────────────────────────────────────────────────
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    plt.close(fig)
    print(f"Saved pipeline overview figure to: {args.output}")


if __name__ == "__main__":
    main()