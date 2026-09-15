#!/usr/bin/env python3
"""
Generate a presentation figure showing examples of the four VEP encodings.

For a single example mutation (mouse alpha N510C), the figure visualises how
each encoding strategy represents the data.  The four panels are stacked
vertically so each encoding gets the full figure width:

  1. Ordinal       —  4 scalar values (position, WT AA, variant AA, species)
  2. One-hot       —  45 features with a clear sparse / block structure
  3. Full sequence  —  the entire mutant sequence as integer-coded AAs
  4. Descriptor     —  50 curated descriptors, with one *visually explained*
                       example from each group (physicochemical, structural,
                       seq/evo)

Usage
-----
    python scripts/paper/generate_encoding_demo_figure.py
    python scripts/paper/generate_encoding_demo_figure.py --output-dir paper/figures/v3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap

# ── Paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_FIG_DIR = PROJECT_ROOT / "paper" / "figures" / "v3"

sys.path.insert(0, str(PROJECT_ROOT))

from vep.config import AA_TO_INT, INT_TO_AA, AMINO_ACIDS
from vep.data.encoders import OrdinalEncoder, OneHotEncoder, FullSequenceEncoder
from vep.features.noah_original import CombinedFeatureEncoder
from vep.features.engineered import BLOSUM62, _STANDARD_AAS

# ── Style ─────────────────────────────────────────────────────────────
sns.set_context("talk", font_scale=1.0)
sns.set_style("white")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.edgecolor": ".15",
    "axes.linewidth": 1.0,
    "xtick.major.size": 4.0,
    "ytick.major.size": 4.0,
    # Keep text as editable text with fully embedded TrueType fonts so the
    # output stays editable in Adobe Illustrator (no outlined/path text).
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

# Colour palette for encoding panels
ENCODING_COLORS = {
    "ordinal": "#4C72B0",
    "onehot": "#DD8452",
    "fullseq": "#55A868",
    "descriptor": "#C44E52",
}

# ── Example mutation ──────────────────────────────────────────────────
EXAMPLE = {
    "species": "mouse",
    "protein_subunit": "alpha",
    "mutation_position": 510,
    "wildtype_aa": "N",
    "variant_aa": "C",
    "modification_type": "substitution",
}

# Load wildtype sequences
WILDTYPE_SEQUENCES_PATH = PROJECT_ROOT / "data" / "wildtype_sequences.json"
with open(WILDTYPE_SEQUENCES_PATH) as f:
    WILDTYPE_SEQUENCES = json.load(f)

# Build a single-row DataFrame for the example
EXAMPLE_DF = pd.DataFrame([{
    "species": EXAMPLE["species"],
    "protein_subunit": EXAMPLE["protein_subunit"],
    "mutation_position": EXAMPLE["mutation_position"],
    "wildtype_aa": EXAMPLE["wildtype_aa"],
    "variant_aa": EXAMPLE["variant_aa"],
    "modification_type": EXAMPLE["modification_type"],
}])


# =========================================================================
# HELPER — encode with each strategy
# =========================================================================

def encode_ordinal(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Ordinal encoding → 4 features."""
    enc = OrdinalEncoder(scale=False)
    enc.fit(df)
    X = enc.transform(df)
    return X, enc.feature_names


def encode_onehot(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """One-hot encoding → 45 features."""
    enc = OneHotEncoder(scale=False, include_unknown_aa=True)
    enc.fit(df)
    X = enc.transform(df)
    # Build feature names
    aa_cats = list(AMINO_ACIDS) + ["-"]
    names = (
        ["mutation_position"]
        + [f"wt_{aa}" for aa in aa_cats]
        + [f"mt_{aa}" for aa in aa_cats]
        + ["species_human", "species_mouse"]
    )
    return X, names


def encode_fullseq(df: pd.DataFrame) -> tuple[np.ndarray, list[str], str, str]:
    """Full-sequence encoding → ~640-700 features."""
    enc = FullSequenceEncoder(scale=False)
    enc.fit(df, WILDTYPE_SEQUENCES)
    X = enc.transform(df, WILDTYPE_SEQUENCES)
    n = X.shape[1]
    names = [f"pos_{i+1}" for i in range(n)]

    # Also get the actual mutant sequence for display
    wt_seq = WILDTYPE_SEQUENCES[EXAMPLE["species"]][EXAMPLE["protein_subunit"]]
    pos = EXAMPLE["mutation_position"]
    mutant_seq = (
        wt_seq[: pos - 1] + EXAMPLE["variant_aa"] + wt_seq[pos:]
    )
    return X, names, wt_seq, mutant_seq


def encode_descriptor(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Descriptor (combined) encoding → 50 features."""
    enc = CombinedFeatureEncoder()
    enc.fit(df)
    X = enc.transform(df)
    return X, enc.feature_names_


# =========================================================================
# VERIFICATION — assert the encodings are correct for the example
# =========================================================================

def verify_encodings(
    X_ord: np.ndarray,
    X_ohe: np.ndarray,
    X_seq: np.ndarray,
    X_desc: np.ndarray,
    desc_names: list[str],
) -> None:
    """Sanity-check every encoding against the known example mutation."""
    pos = EXAMPLE["mutation_position"]
    wt = EXAMPLE["wildtype_aa"]
    mt = EXAMPLE["variant_aa"]

    # ── Ordinal: [position, WT int, MT int, species] ─────────────────
    assert X_ord.shape[1] == 4, f"Ordinal should have 4 features, got {X_ord.shape[1]}"
    assert X_ord[0, 0] == pos, f"Ordinal position {X_ord[0, 0]} != {pos}"
    assert X_ord[0, 1] == AA_TO_INT[wt], f"Ordinal WT {X_ord[0, 1]} != {AA_TO_INT[wt]}"
    assert X_ord[0, 2] == AA_TO_INT[mt], f"Ordinal MT {X_ord[0, 2]} != {AA_TO_INT[mt]}"
    assert X_ord[0, 3] == 1, f"Ordinal species {X_ord[0, 3]} != 1 (mouse)"

    # ── One-hot: 1 pos + 21 WT + 21 MT + 2 species = 45 ──────────────
    assert X_ohe.shape[1] == 45, f"One-hot should have 45 features, got {X_ohe.shape[1]}"
    wt_idx = 1 + list(AMINO_ACIDS).index(wt)          # WT block starts at 1
    mt_idx = 1 + 21 + list(AMINO_ACIDS).index(mt)     # MT block starts at 22
    sp_idx = 1 + 21 + 21 + 1                          # species block: mouse=1
    assert X_ohe[0, wt_idx] == 1, f"One-hot WT {wt} not set at {wt_idx}"
    assert X_ohe[0, mt_idx] == 1, f"One-hot MT {mt} not set at {mt_idx}"
    assert X_ohe[0, sp_idx] == 1, f"One-hot mouse not set at {sp_idx}"
    assert np.count_nonzero(X_ohe[0]) == 4, (
        f"One-hot should have 4 nonzeros (pos + 3 one-hots), "
        f"got {np.count_nonzero(X_ohe[0])}"
    )

    # ── Full sequence: mutation applied at `pos` (0-based pos-1) ─────
    assert X_seq[0, pos - 1] == AA_TO_INT[mt], (
        f"Full-seq at position {pos} should be {mt} ({AA_TO_INT[mt]}), "
        f"got {X_seq[0, pos - 1]}"
    )

    # ── Descriptor: 50 deduplicated features ─────────────────────────
    assert X_desc.shape[1] == 50, f"Descriptor should have 50 features, got {X_desc.shape[1]}"
    assert len(desc_names) == 50, f"Descriptor names should be 50, got {len(desc_names)}"

    print("✓ All encoding sanity checks passed.")


# =========================================================================
# PANEL 1 — Ordinal (simple bar chart)
# =========================================================================

def _panel_ordinal(ax: plt.Axes, X: np.ndarray, names: list[str]) -> None:
    ax.set_title("A · Ordinal Encoding — 4 features", fontweight="bold", pad=12)

    vals = X[0]
    colors = [ENCODING_COLORS["ordinal"]] * len(vals)

    bars = ax.barh(names, vals, color=colors, edgecolor="white", height=0.6)
    ax.axvline(0, color=".3", linewidth=0.5)

    # Annotate each bar with the value
    xmax = max(abs(v) for v in vals)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_width() + 0.03 * xmax,
            bar.get_y() + bar.get_height() / 2,
            f"{float(v):g}",
            va="center", fontsize=11, color=".2",
        )

    ax.set_xlabel("Encoded value")
    ax.margins(x=0.35)
    sns.despine(ax=ax, left=False, bottom=True)


# =========================================================================
# PANEL 2 — One-hot (sparsity heatmap)
# =========================================================================

def _panel_onehot(ax: plt.Axes, X: np.ndarray, names: list[str]) -> None:
    ax.set_title(f"B · One-hot Encoding — {X.shape[1]} features", fontweight="bold", pad=12)

    vals = X[0]

    # Create a 2D "image" of the feature vector (row vector)
    img = vals.reshape(1, -1)

    # Colour map: 0 → light grey, 1 → colour
    cmap = ListedColormap(["#f0f0f0", ENCODING_COLORS["onehot"]])
    ax.imshow(img, aspect="auto", cmap=cmap, vmin=0, vmax=1)

    # Mark feature group boundaries
    # Position (1), WT AA (21), MT AA (21), Species (2)
    boundaries = [0, 1, 22, 43, 45]
    labels = ["Position", "WT AA (one-hot)", "MT AA (one-hot)", "Species"]
    for b in boundaries:
        ax.axvline(b - 0.5, color="white", linewidth=1.5)

    ax.set_xticks(
        [(boundaries[i] + boundaries[i + 1]) / 2 - 0.5 for i in range(len(boundaries) - 1)]
    )
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticks([])
    ax.tick_params(length=0)


# =========================================================================
# PANEL 3 — Full sequence (sequence map with mutation highlight)
# =========================================================================

def _panel_fullseq(
    ax: plt.Axes,
    X: np.ndarray,
    names: list[str],
    wt_seq: str,
    mutant_seq: str,
) -> None:
    ax.set_title(f"C · Full-sequence Encoding — {X.shape[1]} features", fontweight="bold", pad=12)

    vals = X[0]
    pos = EXAMPLE["mutation_position"]

    # Show a window around the mutation (±10 residues)
    window = 10
    start = max(0, pos - 1 - window)
    end = min(len(vals), pos - 1 + window + 1)
    idx = np.arange(start, end)

    segment = vals[start:end]
    wt_segment = wt_seq[start:end]
    mt_segment = mutant_seq[start:end]

    # Colour the mutation position differently
    colors = np.full(len(segment), ENCODING_COLORS["fullseq"], dtype=object)
    mut_idx = pos - 1 - start
    colors[mut_idx] = "#E24A33"  # highlight colour

    ax.bar(idx + 1, segment, color=colors, edgecolor="white", width=0.8, linewidth=0.3)

    # Label every 5th residue with WT → MT
    for i, (x, wt_aa, mt_aa, v) in enumerate(zip(idx + 1, wt_segment, mt_segment, segment)):
        if i == mut_idx:
            label = f"{wt_aa}{int(x)}→{mt_aa}"
            ax.text(x, v + 0.4, label, ha="center", fontsize=9, color="#E24A33",
                    fontweight="bold", rotation=45)
        elif i % 5 == 0:
            ax.text(x, v + 0.4, f"{wt_aa}{int(x)}", ha="center",
                    fontsize=7, color=".3", rotation=45)

    ax.set_xlabel("Sequence position")
    ax.set_ylabel("AA integer code")
    ax.set_xlim(start + 0.5, end + 0.5)
    ax.set_ylim(0, 22)
    sns.despine(ax=ax)


# =========================================================================
# PANEL 4 — Descriptor (three visually-explained example features)
# =========================================================================

def _panel_descriptor_physchem(ax: plt.Axes, wt_val: float, mt_val: float, delta: float) -> None:
    """Physicochemical example: hydrophobicity (N→C), explained with a water/lipid metaphor.

    The panel draws a solvent interface: water on the left, lipid (membrane) on
    the right.  The WT residue N (hydrophilic, negative value) is drawn solvated
    in the water phase; the MT residue C (hydrophobic, positive value) is drawn
    repelled from water and pulled into the lipid phase.  A horizontal value
    axis underneath maps the Eisenberg hydrophobicity scale to the picture, and
    an arrow shows the direction of the change Δ.
    """
    ax.set_title("D1 · Physicochemical — Hydrophobicity", fontweight="bold", pad=10)

    wt = EXAMPLE["wildtype_aa"]
    mt = EXAMPLE["variant_aa"]

    # ── Layout: data coords span the hydrophobicity range, x = value ──
    xmin, xmax = -1.2, 1.2
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0, 10)

    # ── Solvent interface at x = 0: water (left) vs lipid (right) ─────
    ax.axvline(0, color=".25", linewidth=2.0, zorder=3)
    ax.text(-0.02, 9.6, "interface", transform=ax.transData, ha="right",
            va="top", fontsize=7, color=".35", rotation=90)

    # Water region (left): light blue wash + wave glyphs
    ax.axvspan(xmin, 0, color="#cfe8f7", alpha=0.55, zorder=0)
    for wx in np.linspace(xmin + 0.08, -0.08, 6):
        ax.plot([wx, wx + 0.06], [0.35, 0.35], color="#4a90c2", lw=1.2, zorder=1)
        ax.plot([wx, wx + 0.06], [0.15, 0.15], color="#4a90c2", lw=1.2, zorder=1)
    ax.text(-0.6, 9.2, "WATER", ha="center", fontsize=11, fontweight="bold",
            color="#2b6fa8", zorder=4)
    ax.text(-0.6, 8.6, "hydrophilic\n(loves water)", ha="center", fontsize=8,
            color="#2b6fa8", zorder=4)

    # Lipid region (right): pale yellow wash + zig-zag tail glyphs
    ax.axvspan(0, xmax, color="#fdf3d0", alpha=0.6, zorder=0)
    for lx in np.linspace(0.08, xmax - 0.08, 6):
        ax.plot([lx, lx + 0.05, lx + 0.1], [0.35, 0.55, 0.35], color="#c9a227",
                lw=1.2, zorder=1)
        ax.plot([lx, lx + 0.05, lx + 0.1], [0.15, 0.35, 0.15], color="#c9a227",
                lw=1.2, zorder=1)
    ax.text(0.6, 9.2, "LIPID / MEMBRANE", ha="center", fontsize=11,
            fontweight="bold", color="#a67c00", zorder=4)
    ax.text(0.6, 8.6, "hydrophobic\n(fears water)", ha="center", fontsize=8,
            color="#a67c00", zorder=4)

    # ── WT residue N: hydrophilic → solvated in water (left of interface) ──
    ax.scatter([wt_val], [5.6], s=900, color="#4C72B0", edgecolor="white",
               linewidth=2.0, zorder=5)
    ax.text(wt_val, 5.6, "N", ha="center", va="center", fontsize=15,
            fontweight="bold", color="white", zorder=6)
    # Solvation "water hands" reaching toward N
    for hx in (wt_val - 0.28, wt_val + 0.28):
        ax.annotate("", xy=(wt_val, 5.6), xytext=(hx, 5.6),
                    arrowprops=dict(arrowstyle="-", color="#4a90c2", lw=2.0,
                                    shrinkA=0, shrinkB=0), zorder=4)
    ax.text(wt_val, 4.35, f"WT {wt}\nhydrophilic\n{wt_val:+.2f}", ha="center",
            fontsize=8.5, fontweight="bold", color="#2b6fa8", zorder=4)

    # ── MT residue C: hydrophobic → repelled from water, into lipid ─────
    ax.scatter([mt_val], [5.6], s=900, color="#C44E52", edgecolor="white",
               linewidth=2.0, zorder=5)
    ax.text(mt_val, 5.6, "C", ha="center", va="center", fontsize=15,
            fontweight="bold", color="white", zorder=6)
    # Repulsion arrows pushing C away from the interface (toward lipid)
    ax.annotate("", xy=(mt_val, 5.6), xytext=(0.10, 5.6),
                arrowprops=dict(arrowstyle="->", color="#C44E52", lw=2.2,
                                shrinkA=0, shrinkB=0), zorder=4)
    ax.text(mt_val, 4.35, f"MT {mt}\nhydrophobic\n{mt_val:+.2f}", ha="center",
            fontsize=8.5, fontweight="bold", color="#a67c00", zorder=4)

    # ── Change arrow: N → C, direction of the mutation ─────────────────
    ax.annotate("", xy=(mt_val, 7.4), xytext=(wt_val, 7.4),
                arrowprops=dict(arrowstyle="->", color="#C44E52", lw=2.6,
                                connectionstyle="arc3,rad=0.0"), zorder=4)
    ax.text((wt_val + mt_val) / 2, 7.75, f"Δ = {delta:+.2f}", ha="center",
            fontsize=10, fontweight="bold", color="#C44E52", zorder=4)
    ax.text((wt_val + mt_val) / 2, 7.15, "mutation\nN → C", ha="center",
            fontsize=7.5, color=".3", zorder=4)

    # ── Value axis: hydrophobicity scale mapped onto the picture ───────
    ax.axhline(1.0, color=".3", linewidth=1.0, zorder=2)
    for tick in np.arange(-1.0, 1.01, 0.5):
        ax.plot([tick, tick], [0.9, 1.1], color=".3", linewidth=0.8, zorder=2)
        ax.text(tick, 0.55, f"{tick:+.1f}", ha="center", va="center",
                fontsize=7, color=".3", zorder=2)
    ax.text(0.0, 0.55, "0", ha="center", va="center", fontsize=7, color=".3",
            zorder=2)
    ax.text(0.0, 1.45, "Eisenberg hydrophobicity scale", ha="center",
            fontsize=8, color=".3", zorder=2)

    # ── Take-home message ──────────────────────────────────────────────
    ax.text(0.5, 0.02, f"{wt} is hydrophilic (solvated by water) → {mt} is "
            f"hydrophobic (repelled into lipid); Δ = {delta:+.2f}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5,
            fontweight="bold", color="#C44E52")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _panel_descriptor_structural(ax: plt.Axes, rsa: float) -> None:
    """Structural example: RSA (relative solvent accessibility), explained.

    A cartoon protein cross-section: a folded blob (protein core) surrounded by
    solvent.  The residue at position 510 is drawn as a small sphere sitting
    INSIDE the core (mostly buried).  A 0→1 scale underneath connects the
    schematic to the numeric RSA value (≈0.10 → ~10% of the maximum possible
    solvent-accessible surface area).
    """
    ax.set_title("D2 · Structural — RSA (solvent accessibility)", fontweight="bold", pad=10)

    # ── Cartoon protein cross-section ──────────────────────────────────
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    # Solvent background (light blue)
    ax.axvspan(0, 10, color="#eaf4fb", alpha=0.5, zorder=0)

    # Protein core: folded blob (irregular closed shape)
    theta = np.linspace(0, 2 * np.pi, 200)
    rx, ry, cx, cy = 3.4, 2.6, 5.0, 5.2
    r = 1.0 + 0.22 * np.sin(3 * theta) + 0.12 * np.cos(5 * theta)
    core_x = cx + rx * r * np.cos(theta)
    core_y = cy + ry * r * np.sin(theta)
    ax.fill(core_x, core_y, color="#f5c9a0", alpha=0.85, zorder=2,
            edgecolor="#b97a4a", linewidth=1.6)

    # Backbone squiggle through the core
    t = np.linspace(0, 1, 120)
    bx = cx + 2.6 * np.cos(2 * np.pi * t)
    by = cy + 1.9 * np.sin(4 * np.pi * t + 0.6)
    ax.plot(bx, by, color="#8a5a2b", lw=2.2, zorder=3)

    # Residue 510: small sphere INSIDE the core (buried)
    rx510, ry510 = cx + 0.4, cy + 0.5
    ax.scatter([rx510], [ry510], s=420, color="#8DB33B", edgecolor="white",
               linewidth=1.8, zorder=4)
    ax.text(rx510, ry510, "510", ha="center", va="center", fontsize=9,
            fontweight="bold", color="white", zorder=5)

    # Solvent molecules outside the core (small blue dots)
    rng = np.random.default_rng(7)
    for _ in range(26):
        sx, sy = rng.uniform(0.4, 9.6), rng.uniform(0.4, 9.6)
        if ((sx - cx) / rx) ** 2 + ((sy - cy) / ry) ** 2 > 1.6:
            ax.scatter([sx], [sy], s=26, color="#4a90c2", alpha=0.55, zorder=1)

    # Labels
    ax.text(5.0, 9.35, "protein cross-section", ha="center", fontsize=9,
            fontweight="bold", color=".25", zorder=6)
    ax.text(8.6, 1.2, "solvent\n(water)", ha="center", fontsize=7.5,
            color="#2b6fa8", zorder=6)
    ax.text(1.4, 1.2, "solvent\n(water)", ha="center", fontsize=7.5,
            color="#2b6fa8", zorder=6)
    ax.annotate("residue 510 sits INSIDE the core", xy=(rx510, ry510),
                xytext=(1.6, 7.6), fontsize=8, color=".25",
                arrowprops=dict(arrowstyle="->", color=".35", lw=1.4), zorder=6)
    ax.annotate("mostly buried →\nlow solvent exposure", xy=(rx510, ry510),
                xytext=(7.2, 7.6), fontsize=8, color="#8DB33B", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#8DB33B", lw=1.4), zorder=6)

    # ── 0 → 1 RSA scale underneath ─────────────────────────────────────
    ax.axhline(0.35, color=".3", linewidth=1.2, zorder=2)
    for tick in np.arange(0, 1.01, 0.25):
        ax.plot([tick * 10, tick * 10], [0.2, 0.5], color=".3", linewidth=0.9,
                zorder=2)
        ax.text(tick * 10, 0.08, f"{tick:.2f}", ha="center", va="center",
                fontsize=7, color=".3", zorder=2)
    ax.text(5.0, 0.62, "RSA = solvent-accessible surface area ÷ max possible",
            ha="center", fontsize=7.5, color=".3", zorder=2)

    # Marker for the actual value on the scale
    ax.scatter([rsa * 10], [0.35], s=160, color="#8DB33B", edgecolor="white",
               linewidth=1.4, zorder=5)
    ax.annotate(f"RSA ≈ {rsa:.2f}\n(~10% of max ASA)", xy=(rsa * 10, 0.35),
                xytext=(rsa * 10 + 1.6, 2.2), fontsize=8, fontweight="bold",
                color="#8DB33B",
                arrowprops=dict(arrowstyle="->", color="#8DB33B", lw=1.4),
                zorder=6)

    # ── Take-home message ──────────────────────────────────────────────
    ax.text(0.5, 0.02, f"RSA ≈ {rsa:.3f} → residue 510 is mostly buried "
            "(~10% of max solvent-accessible surface area)",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5,
            fontweight="bold", color="#8DB33B")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _panel_descriptor_seqevo(ax: plt.Axes, blosum: float) -> None:
    """Seq/Evo example: BLOSUM62 substitution score (N→C), explained.

    Draws a subset of the BLOSUM62 matrix as a heatmap (rows = WT amino acids,
    columns = substituted amino acids), highlights the N row and the C column,
    and marks the intersection N→C = −3 with a callout.  A short legend
    explains that negative scores mean the substitution is rare / unfavourable
    in evolutionarily conserved proteins.  All text is kept inside the axes so
    constrained_layout never has to shrink the panel.
    """
    ax.set_title("D3 · Seq/Evo — BLOSUM62 substitution score", fontweight="bold", pad=8)

    wt = EXAMPLE["wildtype_aa"]
    mt = EXAMPLE["variant_aa"]

    # ── Subset of the matrix around N and C (rows/cols C..N) ──────────
    order = _STANDARD_AAS
    i_c, i_n = order.index("C"), order.index("N")
    subset = order[i_c:i_n + 1]          # C D E F G H I K L M N
    n = len(subset)
    mat = np.array([[int(BLOSUM62[a, b]) for b in subset] for a in subset])

    # ── Heatmap ────────────────────────────────────────────────────────
    # pcolormesh (not imshow): imshow imposes an aspect-ratio constraint that
    # makes constrained_layout collapse this narrow grid cell to zero.
    from matplotlib.colors import Normalize
    cmap = plt.get_cmap("RdBu_r")
    norm = Normalize(vmin=-4, vmax=8)
    im = ax.pcolormesh(
        np.arange(n + 1) - 0.5, np.arange(n + 1) - 0.5, mat,
        cmap=cmap, norm=norm, zorder=1,
    )

    # Row / column labels (no xlabel/ylabel — tick labels + title carry the
    # meaning, and the extra label text would overflow this narrow grid cell)
    ax.set_xticks(range(n))
    ax.set_xticklabels(subset, fontsize=9)
    ax.set_yticks(range(n))
    ax.set_yticklabels(subset, fontsize=9)

    # Highlight the N row and the C column
    row_n = subset.index(wt)
    col_c = subset.index(mt)
    for j in range(n):
        ax.add_patch(mpatches.Rectangle((j - 0.5, row_n - 0.5), 1, 1,
                                        fill=False, edgecolor="#4C72B0",
                                        linewidth=2.4, zorder=3))
    for i in range(n):
        ax.add_patch(mpatches.Rectangle((col_c - 0.5, i - 0.5), 1, 1,
                                        fill=False, edgecolor="#C44E52",
                                        linewidth=2.4, zorder=3))

    # Cell text
    for i in range(n):
        for j in range(n):
            v = mat[i, j]
            if (i, j) == (row_n, col_c):
                ax.text(j, i, f"{v:+d}", ha="center", va="center", fontsize=11,
                        fontweight="bold", color="white", zorder=4)
            else:
                ax.text(j, i, f"{v:+d}", ha="center", va="center", fontsize=8,
                        color=".25", zorder=2)

    # ── Callout on the N→C intersection (kept INSIDE the axes) ─────────
    ax.annotate(f"{wt}→{mt} = {blosum:.0f}\nrare / unfavourable\nsubstitution",
                xy=(col_c, row_n), xytext=(n - 1.2, n + 1.1), fontsize=8.5,
                fontweight="bold", color="#C44E52", ha="center",
                arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.8),
                zorder=5)

    # ── Colour legend (compact, no colorbar → avoids layout conflicts) ─
    # Positive = common substitution (favourable), negative = rare.
    ax.text(0.5, 0.02,
            "colour:  blue = favourable (common)   ·   red = unfavourable (rare)",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5,
            color=".3")

    # ── Take-home message (kept INSIDE the axes) ───────────────────────
    ax.text(0.5, 0.10,
            f"BLOSUM62 is a substitution-matrix lookup: row {wt} × column {mt} "
            f"→ {blosum:.0f}.  Negative score ⇒ substitution is rare in "
            f"evolutionarily conserved proteins.",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5,
            fontweight="bold", color="#C44E52")


# =========================================================================
# MAIN
# =========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Generate encoding demo figure for presentations"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_FIG_DIR,
        help="Output directory for the figure",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Encode ────────────────────────────────────────────────────────
    X_ord, ord_names = encode_ordinal(EXAMPLE_DF)
    X_ohe, ohe_names = encode_onehot(EXAMPLE_DF)
    X_seq, seq_names, wt_seq, mutant_seq = encode_fullseq(EXAMPLE_DF)
    X_desc, desc_names = encode_descriptor(EXAMPLE_DF)

    # ── Verify correctness ────────────────────────────────────────────
    verify_encodings(X_ord, X_ohe, X_seq, X_desc, desc_names)

    # Look up the three example descriptors by name
    desc_map = dict(zip(desc_names, X_desc[0]))
    hydro_wt = desc_map["noah_wildtype_aa_hydrophobicity"]
    hydro_mt = desc_map["noah_variant_aa_hydrophobicity"]
    hydro_delta = desc_map["noah_aa_hydrophobicity_change"]
    rsa = desc_map["noah_rsa"]
    blosum = desc_map["noah_blosum62_score"]

    # ── Figure (vertical stack) ───────────────────────────────────────
    # NOTE: no constrained_layout — on matplotlib 3.8 it collapses the D3
    # imshow/pcolormesh axes to zero in this grid.  Manual spacing below.
    fig = plt.figure(figsize=(16, 24))
    gs = fig.add_gridspec(
        6, 3,
        height_ratios=[1.0, 0.7, 1.1, 0.25, 1.3, 0.55],
    )
    fig.subplots_adjust(
        left=0.06, right=0.98, top=0.94, bottom=0.03,
        wspace=0.35, hspace=0.55,
    )

    # ── Title / intro text ────────────────────────────────────────────
    mutation_label = (
        f"Example: {EXAMPLE['species']} {EXAMPLE['protein_subunit'].title()} "
        f"{EXAMPLE['wildtype_aa']}{EXAMPLE['mutation_position']}{EXAMPLE['variant_aa']} "
        f"(substitution)"
    )
    fig.suptitle(
        "How the same mutation is represented by each encoding strategy\n"
        f"{mutation_label}",
        fontsize=17, fontweight="bold",
    )

    # ── Panel A: Ordinal ──────────────────────────────────────────────
    ax_a = fig.add_subplot(gs[0, :])
    _panel_ordinal(ax_a, X_ord, ord_names)

    # ── Panel B: One-hot ──────────────────────────────────────────────
    ax_b = fig.add_subplot(gs[1, :])
    _panel_onehot(ax_b, X_ohe, ohe_names)

    # ── Panel C: Full sequence ────────────────────────────────────────
    ax_c = fig.add_subplot(gs[2, :])
    _panel_fullseq(ax_c, X_seq, seq_names, wt_seq, mutant_seq)

    # ── Panel D: Descriptor (3 visually-explained examples) ───────────
    ax_d_title = fig.add_subplot(gs[3, :])
    ax_d_title.axis("off")
    ax_d_title.text(
        0.5, 0.5,
        f"D · Descriptor Encoding — {X_desc.shape[1]} features",
        ha="center", va="center", fontweight="bold", fontsize=13,
        transform=ax_d_title.transAxes,
    )

    ax_d1 = fig.add_subplot(gs[4, 0])
    _panel_descriptor_physchem(ax_d1, hydro_wt, hydro_mt, hydro_delta)

    ax_d2 = fig.add_subplot(gs[4, 1])
    _panel_descriptor_structural(ax_d2, rsa)

    ax_d3 = fig.add_subplot(gs[4, 2])
    _panel_descriptor_seqevo(ax_d3, blosum)

    # ── Summary table (bottom) ────────────────────────────────────────
    ax_e = fig.add_subplot(gs[5, :])
    ax_e.axis("off")
    ax_e.set_title("Feature count comparison", fontweight="bold", fontsize=12, pad=8)

    summary_data = [
        ("Ordinal", 4, "4 scalar values"),
        ("One-hot", 45, "sparse binary vector"),
        ("Full-seq", X_seq.shape[1], "sequence-length vector"),
        ("Descriptor", 50, "curated descriptors"),
    ]

    col_labels = ["Encoding", "Dim.", "Description"]
    table_data = [
        [name, str(dim), desc]
        for name, dim, desc in summary_data
    ]

    table = ax_e.table(
        cellText=table_data,
        colLabels=col_labels,
        cellLoc="left",
        loc="upper left",
        colWidths=[0.20, 0.10, 0.30],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.8)

    # Style header
    for j in range(3):
        cell = table[0, j]
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")

    # Style rows
    for i in range(1, 5):
        color = list(ENCODING_COLORS.values())[i - 1]
        table[i, 0].set_facecolor(color)
        table[i, 0].set_text_props(color="white", fontweight="bold")
        table[i, 1].set_facecolor("#f7f7f7")
        table[i, 2].set_facecolor("#f7f7f7")

    # ── Save ──────────────────────────────────────────────────────────
    for ext in ("pdf", "png", "svg"):
        path = args.output_dir / f"encoding_demo.{ext}"
        fig.savefig(path)
        print(f"  → Saved {path}")

    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()