#!/usr/bin/env python3
"""
Generate publication-quality "Structural coverage with terminal pseudo-resolution
overlay" figure (v3) for the ENaC paper.

Reproduces the conclusion figure from
    scripts/structure_coverage_cleaned.ipynb
with publication-ready styling and PDF output.

Output: paper/figures/v3/structure_coverage.{pdf,png}

Variant source: curated revision data/2026-07-14_VEP_Revised_Data_KL.csv with
use_flag == 'Y' (n=296), i.e. the same set the final experiments and the paper
text use. Mouse positions are remapped to human with BLOSUM62 (in-figure).
"""

import sys, importlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, BoundaryNorm
from Bio.Align import PairwiseAligner, substitution_matrices as submat

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import vep.features.noah_features.config as _noah_cfg
import vep.features.noah_features.structural_features as sf_mod
from vep.features.noah_features.position_features import load_uniprot_sequences
from vep.data.loader import load_mutation_data

# ── Output directory ──────────────────────────────────────────────────────────
OUTPUT_DIR = PROJECT_ROOT / "paper" / "figures" / "v3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Publication-quality RC params ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,       # TrueType fonts → editable text in Illustrator
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
})

# ── Constants ─────────────────────────────────────────────────────────────────
PDB_IDS          = ["6BQN", "6WTH", "6WTH_6BQN"]
SUBUNITS         = ["alpha", "beta", "gamma"]
SPECIES          = ["human", "mouse"]
CHAIN_TO_SUBUNIT = {"A": "alpha", "B": "beta", "C": "gamma"}
RESOLUTION       = {"6BQN": 3.90, "6WTH": 3.06}
REF              = "6WTH_6BQN"

# Figure colours
PSEUDO_COLOR     = "#D45F00"   # burnt-orange edge / star colour
PSEUDO_FILL      = "#FF9A3C"   # lighter fill for shaded zones
PSEUDO_ALPHA     = 0.18
RUG_HUMAN_COLOR  = "#E9824A"
RUG_MOUSE_COLOR  = "#5E81AC"

# Discrete colormap: 0=absent (white), 1=3.06 Å (dark blue), 2=3.90 Å (lighter blue)
CMAP_RES = ListedColormap(["#f7f7f7", "#08519c", "#9ecae1"])
NORM_RES = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], CMAP_RES.N)
CLR_HIGH = "#08519c"   # 3.06 Å
CLR_LOW  = "#9ecae1"   # 3.90 Å


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Load data
# ═══════════════════════════════════════════════════════════════════════════════
print("Loading data...")
uniprot_seqs = load_uniprot_sequences()
print(f"  UniProt sequences loaded: {sorted(uniprot_seqs.keys())}")

df = load_mutation_data(source="curated", use_flag_filter=True)
df["mutation_position"] = pd.to_numeric(df["mutation_position"], errors="coerce")
df = df.dropna(subset=["mutation_position"]).copy()
df["mutation_position"] = df["mutation_position"].astype(int)
df = df.reset_index(drop=True)
print(f"  Dataset (curated, use_flag=Y): {len(df)} variants")
print(f"  Subunits: {df['protein_subunit'].value_counts().to_dict()}")
print(f"  Effects : {df['effect'].value_counts().to_dict()}")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Build alignment maps (mouse→human + PDB residue sets)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_mouse_to_human(human_seq: str, mouse_seq: str) -> dict[int, int]:
    """BLOSUM62 global alignment → map mouse positions to human coordinates."""
    aligner = PairwiseAligner()
    aligner.substitution_matrix = submat.load("BLOSUM62")
    aligner.mode = "global"
    aln = aligner.align(human_seq, mouse_seq)[0]
    pos_map: dict[int, int] = {}
    for h_block, m_block in zip(aln.aligned[0], aln.aligned[1]):
        h0, h1 = h_block
        m0, m1 = m_block
        for offset in range(h1 - h0):
            pos_map[m0 + offset + 1] = h0 + offset + 1   # both 1-based
    return pos_map


print("\nBuilding mouse→human position maps...")
mouse_to_human: dict[str, dict[int, int]] = {}
for subunit in SUBUNITS:
    h_seq = str(uniprot_seqs[f"human_{subunit}"].seq)
    m_seq = str(uniprot_seqs[f"mouse_{subunit}"].seq)
    mouse_to_human[subunit] = _build_mouse_to_human(h_seq, m_seq)
    n_mapped = len(mouse_to_human[subunit])
    print(f"  mouse→human {subunit}: {n_mapped}/{len(m_seq)} positions aligned")


print("\nCollecting ATOM residue numbers from PDB structures...")
pdb_res_sets: dict[str, dict[str, set[int]]] = {}
for pdb_id in PDB_IDS:
    _noah_cfg.PDB_ID = pdb_id
    importlib.reload(sf_mod)
    res = sf_mod.load_data_resources()
    structure = res["structure"]
    pdb_res_sets[pdb_id] = {}
    for chain_id, subunit in CHAIN_TO_SUBUNIT.items():
        try:
            chain = structure[0][chain_id]
            resnums = {
                r.id[1]
                for r in chain.get_residues()
                if r.id[0] == " "
            }
        except KeyError:
            resnums = set()
        pdb_res_sets[pdb_id][subunit] = resnums
        if resnums:
            print(f"  {pdb_id} chain {chain_id} ({subunit}): "
                  f"res {min(resnums)}–{max(resnums)}, n={len(resnums)}")

# ── Build alignment maps for variant unmappability ──────────────────────────
print("\nBuilding wildtype→structure alignment maps...")
all_maps: dict[str, dict] = {}
for pdb_id in PDB_IDS:
    _noah_cfg.PDB_ID = pdb_id
    importlib.reload(sf_mod)
    res = sf_mod.load_data_resources()
    all_maps[pdb_id] = sf_mod.build_wildtype_to_structure_maps(
        uniprot_seqs, res["structure"]
    )
    print(f"  {pdb_id}: maps built")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Determine 6WTH_6BQN residue origin
# ═══════════════════════════════════════════════════════════════════════════════
print("\n6WTH_6BQN residue origin breakdown:")
combo_origin: dict[str, dict[int, int]] = {}
for subunit in SUBUNITS:
    wth   = pdb_res_sets["6WTH"][subunit]
    bqn   = pdb_res_sets["6BQN"][subunit]
    combo = pdb_res_sets["6WTH_6BQN"][subunit]
    origin: dict[int, int] = {}
    n_wth, n_bqn, n_novel = 0, 0, 0
    for rn in combo:
        if rn in wth:
            origin[rn] = 1; n_wth += 1
        elif rn in bqn:
            origin[rn] = 2; n_bqn += 1
        else:
            origin[rn] = 1; n_novel += 1
    combo_origin[subunit] = origin
    print(f"  {subunit}: {n_wth} from 6WTH (3.06 Å), "
          f"{n_bqn} from 6BQN only (3.90 Å), {n_novel} novel")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Define helper data structures
# ═══════════════════════════════════════════════════════════════════════════════

# x-axis: full human UniProt sequence (1 → len)
x_range: dict[str, tuple[int, int]] = {
    subunit: (1, len(str(uniprot_seqs[f"human_{subunit}"].seq)))
    for subunit in SUBUNITS
}

# ATOM range per subunit (6WTH_6BQN reference)
ATOM_min: dict[str, int] = {sub: min(pdb_res_sets[REF][sub]) for sub in SUBUNITS}
ATOM_max: dict[str, int] = {sub: max(pdb_res_sets[REF][sub]) for sub in SUBUNITS}

print("\nTerminal boundaries per subunit (6WTH_6BQN):")
for sub in SUBUNITS:
    uni_len = x_range[sub][1]
    n_gap   = ATOM_min[sub] - 1
    c_gap   = uni_len - ATOM_max[sub]
    print(f"  {sub}: ATOM range {ATOM_min[sub]}–{ATOM_max[sub]}  "
          f"N-term gap={n_gap} res (1–{ATOM_min[sub]-1})  "
          f"C-term gap={c_gap} res ({ATOM_max[sub]+1}–{uni_len})")


def _mat_value(pdb_id: str, subunit: str, rn: int) -> int:
    """Return 0/1/2 for absent/high-res(3.06Å)/low-res(3.90Å)."""
    if pdb_id == "6WTH":
        return 1
    if pdb_id == "6BQN":
        return 2
    return combo_origin[subunit].get(rn, 1)


# ── Unmappability flag per structure ──────────────────────────────────────────
def _is_unmappable(row: pd.Series, pdb_id: str) -> bool:
    subunit = row["protein_subunit"]
    pos     = int(row["mutation_position"])
    if row["species"] == "human":
        lookup = pos
    else:
        lookup = mouse_to_human.get(subunit, {}).get(pos)
        if lookup is None:
            return True
    return lookup not in pdb_res_sets[pdb_id].get(subunit, set())


unmap: dict[str, pd.Series] = {
    pdb_id: df.apply(_is_unmappable, axis=1, pdb_id=pdb_id).astype(bool)
    for pdb_id in PDB_IDS
}

# ── Variant classification function ──────────────────────────────────────────
def _classify_variant(row: pd.Series) -> str:
    """Return 'mapped', 'C-term gap', 'N-term gap', or 'internal gap'."""
    if not unmap[REF].loc[row.name]:
        return "mapped"
    sub = row["protein_subunit"]
    pos = int(row["mutation_position"])
    if row["species"] == "mouse":
        pos = mouse_to_human.get(sub, {}).get(pos, pos)
    if pos > ATOM_max[sub]:
        return "C-term gap"
    if pos < ATOM_min[sub]:
        return "N-term gap"
    return "internal gap"


adf = df.copy()
adf["var_group"] = adf.apply(_classify_variant, axis=1)
gc = adf["var_group"].value_counts()

print("\nVariant classification (6WTH_6BQN reference):")
for grp in ["mapped", "C-term gap", "N-term gap", "internal gap"]:
    n = int(gc.get(grp, 0))
    print(f"  {grp:20s}: {n:3d} / {len(adf)}  ({100*n/len(adf):.0f}%)")

n_terminal = int(gc.get("C-term gap", 0)) + int(gc.get("N-term gap", 0))
print(f"\n  Terminal total (N+C): {n_terminal}  |  "
      f"Internal gap: {int(gc.get('internal gap', 0))}")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Generate figure — Structural coverage with terminal pseudo-resolution overlay
# ═══════════════════════════════════════════════════════════════════════════════
print("\nGenerating figure...")

fig, axes = plt.subplots(1, len(SUBUNITS), figsize=(18, 6),
                         constrained_layout=True)

for c, subunit in enumerate(SUBUNITS):
    ax    = axes[c]
    lo, hi = x_range[subunit]
    width  = hi - lo + 1

    # ── Heatmap (structure coverage) ─────────────────────────────────────────
    mat = np.zeros((len(PDB_IDS), width), dtype=np.int8)
    for i, pdb_id in enumerate(PDB_IDS):
        for rn in pdb_res_sets[pdb_id][subunit]:
            col = rn - lo
            if 0 <= col < width:
                mat[i, col] = _mat_value(pdb_id, subunit, rn)
    ax.imshow(mat, aspect="auto", cmap=CMAP_RES, norm=NORM_RES,
              interpolation="none",
              extent=[lo - 0.5, hi + 0.5, len(PDB_IDS) - 0.5, -0.5])

    # ── N-terminal IDR zone overlay ─────────────────────────────────────────
    nterm_end   = ATOM_min[subunit] - 1
    nterm_width = nterm_end
    ax.axvspan(lo - 0.5, nterm_end + 0.5, ymin=0, ymax=1,
               facecolor=PSEUDO_FILL, alpha=PSEUDO_ALPHA, zorder=2)
    ax.axvline(nterm_end + 0.5, color=PSEUDO_COLOR, linewidth=1.4,
               linestyle="--", zorder=3)
    ax.text(
        lo + (nterm_end - lo) * 0.5, -0.45,
        f"N-term IDR\n({nterm_width} aa)",
        ha="center", va="top", fontsize=6.5,
        color=PSEUDO_COLOR, fontweight="bold", clip_on=False,
    )

    # ── C-terminal IDR zone overlay ─────────────────────────────────────────
    cterm_start = ATOM_max[subunit] + 1
    cterm_width = hi - cterm_start + 1
    ax.axvspan(cterm_start - 0.5, hi + 0.5, ymin=0, ymax=1,
               facecolor=PSEUDO_FILL, alpha=PSEUDO_ALPHA, zorder=2)
    ax.axvline(cterm_start - 0.5, color=PSEUDO_COLOR, linewidth=1.4,
               linestyle="--", zorder=3)
    ax.text(
        cterm_start + (hi - cterm_start) * 0.5, -0.45,
        f"C-term IDR\n({cterm_width} aa)",
        ha="center", va="top", fontsize=6.5,
        color=PSEUDO_COLOR, fontweight="bold", clip_on=False,
    )

    # ── Human rug — tick for within-ATOM range, star for terminal zones ────
    h_sub    = df[(df["species"] == "human") & (df["protein_subunit"] == subunit)]
    h_all    = h_sub["mutation_position"].dropna().unique().astype(int)
    h_mapped = h_all[(h_all >= ATOM_min[subunit]) & (h_all <= ATOM_max[subunit])]
    h_term   = h_all[(h_all <  ATOM_min[subunit]) | (h_all >  ATOM_max[subunit])]
    rug_y_h  = len(PDB_IDS) - 0.5 + 0.30

    if len(h_mapped):
        ax.plot(h_mapped, [rug_y_h] * len(h_mapped),
                "|", color=RUG_HUMAN_COLOR, markersize=7,
                markeredgewidth=1.0, alpha=0.85, clip_on=False, zorder=4)
    if len(h_term):
        ax.plot(h_term, [rug_y_h] * len(h_term),
                "*", color=PSEUDO_COLOR, markersize=8,
                markeredgewidth=0.6, alpha=0.95, clip_on=False, zorder=5)

    # ── Mouse rug ──────────────────────────────────────────────────────────
    m_sub    = df[(df["species"] == "mouse") & (df["protein_subunit"] == subunit)]
    m_all    = m_sub["mutation_position"].dropna().unique().astype(int)
    m2h_sub  = mouse_to_human[subunit]
    m_remap  = np.array([m2h_sub[mp] for mp in m_all if mp in m2h_sub], dtype=int)
    m_mapped = m_remap[(m_remap >= ATOM_min[subunit]) & (m_remap <= ATOM_max[subunit])]
    m_term   = m_remap[(m_remap <  ATOM_min[subunit]) | (m_remap >  ATOM_max[subunit])]
    rug_y_m  = len(PDB_IDS) - 0.5 + 0.62

    if len(m_mapped):
        ax.plot(m_mapped, [rug_y_m] * len(m_mapped),
                "|", color=RUG_MOUSE_COLOR, markersize=7,
                markeredgewidth=1.0, alpha=0.85, clip_on=False, zorder=4)
    if len(m_term):
        ax.plot(m_term, [rug_y_m] * len(m_term),
                "*", color=PSEUDO_COLOR, markersize=8,
                markeredgewidth=0.6, alpha=0.95, clip_on=False, zorder=5)

    # ── Axis styling ──────────────────────────────────────────────────────
    ax.set_yticks(range(len(PDB_IDS)))
    ax.set_yticklabels(PDB_IDS, fontsize=7)
    ax.set_xlabel("UniProt position", fontsize=8)
    ax.set_title(
        f"{subunit}  (human: {len(h_all)}, mouse: {len(m_all)} variant sites)\n"
        f"N-IDR: 1–{nterm_end} ({nterm_width} aa)  |  "
        f"C-IDR: {cterm_start}–{hi} ({cterm_width} aa)",
        fontsize=9, fontweight="bold",
    )
    ax.set_xlim(lo - 0.5, hi + 0.5)
    ax.set_ylim(-0.5, len(PDB_IDS) - 0.5 + 1.0)

    for i, pdb_id in enumerate(PDB_IDS):
        n_res = len(pdb_res_sets[pdb_id][subunit])
        ax.text(hi + width * 0.005, i, f" {n_res}",
                va="center", fontsize=6.5, color="#444")

# ── Legend ────────────────────────────────────────────────────────────────────
legend_handles = [
    mpatches.Patch(facecolor=CLR_HIGH,
                   label="Resolved — 3.06 Å (6WTH-origin)"),
    mpatches.Patch(facecolor=CLR_LOW,
                   label="Resolved — 3.90 Å (6BQN-origin)"),
    mpatches.Patch(facecolor="#f7f7f7", edgecolor="#ccc",
                   label="Not in structure (disordered)"),
    mpatches.Patch(facecolor=PSEUDO_FILL, alpha=0.6, edgecolor=PSEUDO_COLOR,
                   linestyle="--",
                   label="N- or C-terminal IDR gap — pseudo-resolution zone"),
    Line2D([0], [0], color=RUG_HUMAN_COLOR, marker="|", markersize=9,
           markeredgewidth=1, linestyle="none",
           label="Human variant (in structure)"),
    Line2D([0], [0], color=RUG_MOUSE_COLOR, marker="|", markersize=9,
           markeredgewidth=1, linestyle="none",
           label="Mouse variant (remapped via BLOSUM62)"),
    Line2D([0], [0], color=PSEUDO_COLOR, marker="*", markersize=9,
           markeredgewidth=0.8, linestyle="none",
           label=f"Terminal variant — pseudo-resolved "
                 f"(N- or C-term IDR, {n_terminal} variants, "
                 f"{100*n_terminal//len(df)} %)"),
]
fig.legend(handles=legend_handles, loc="upper center", ncol=4,
           fontsize=8.5, bbox_to_anchor=(0.5, 1.11), frameon=True)

fig.suptitle(
    "Structural coverage with terminal pseudo-resolution overlay\n"
    "Orange zones = N- and C-terminal IDR tails outside the ATOM record range.\n"
    f"Stars mark all {n_terminal} variants ({100*n_terminal//len(df)} %) "
    r"receiving pseudo-resolved features "
    r"(ss_dssp=7, b_factor=chain_max, is_unmappable=0).",
    fontsize=10, y=1.24,
)

# ── Save ──────────────────────────────────────────────────────────────────────
pdf_path = OUTPUT_DIR / "structure_coverage.pdf"
png_path = OUTPUT_DIR / "structure_coverage.png"
fig.savefig(pdf_path)
fig.savefig(png_path, dpi=300)
print(f"\n  → Saved {pdf_path}")
print(f"  → Saved {png_path}")

plt.close(fig)
print("Done.")
