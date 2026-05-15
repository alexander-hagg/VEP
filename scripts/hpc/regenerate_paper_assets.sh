#!/usr/bin/env bash
# regenerate_paper_assets.sh
# Re-generates all paper figures, tables, and LaTeX macros (stats.tex).
#
# Order matters:
#   1. generate_paper_figures.py  → overwrites stats.tex with base macros
#   2. generate_stats_tables.py   → appends Wilcoxon + transfer macros
#   3. generate_ablation_figures.py → appends ablation macros
#
# Usage:  bash scripts/regenerate_paper_assets.sh
#         (run from the repository root)



# =============================================================================
# CONFIGURATION — edit these to match the result directories of your run
# =============================================================================

# Species-transfer results directory (contains species_transfer_*.json files)
SPECIES_TRANSFER_DIR="results/species_transfer_noconflict"

# Ablation results directory (contains ablation_*.json files)
ABLATION_DIR="results/ablation"

# Dataset suffix used in JSON filenames (the data_source value from training)
DATASET="cleaned_noconflict"

# Encoding used for the ablation study
ABLATION_ENCODING="combined"

# =============================================================================

# ── Activate conda environment ──────────────────────────────────────────
mamba activate vep

# ── Resolve repo root (one level up from this script) ───────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

echo "=== Regenerating paper assets ==="
echo "  Repo root            : $REPO_ROOT"
echo "  Conda env            : $CONDA_DEFAULT_ENV"
echo "  Species-transfer dir : $SPECIES_TRANSFER_DIR"
echo "  Ablation dir         : $ABLATION_DIR"
echo "  Dataset              : $DATASET"
echo ""

# ── Step 1: Figures + base stats.tex macros ─────────────────────────────
echo "── [1/3] generate_paper_figures.py ──"
python scripts/paper/generate_paper_figures.py \
    --dataset "$DATASET" \
    --results-dir "$SPECIES_TRANSFER_DIR"
echo ""

# ── Step 2: Wilcoxon table + transfer macros (appends to stats.tex) ─────
echo "── [2/3] generate_stats_tables.py ──"
python scripts/paper/generate_stats_tables.py \
    --dataset "$DATASET" \
    --results-dir "$SPECIES_TRANSFER_DIR"
echo ""

# ── Step 3: Ablation figures/table + ablation macros (appends to stats.tex) ──
echo "── [3/3] generate_ablation_figures.py ──"
python scripts/paper/generate_ablation_figures.py \
    --data-source "$DATASET" \
    --encoding "$ABLATION_ENCODING" \
    --results-dir "$ABLATION_DIR"
echo ""

echo "=== Done. All paper assets regenerated. ==="
echo "  stats.tex macros: $(wc -l < paper/tables/stats.tex) lines"
