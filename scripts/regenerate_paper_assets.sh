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

set -euo pipefail

# ── Activate conda environment ──────────────────────────────────────────
eval "$(conda shell.bash hook)"
conda activate vep

# ── Resolve repo root (one level up from this script) ───────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Regenerating paper assets ==="
echo "  Repo root : $REPO_ROOT"
echo "  Conda env : $CONDA_DEFAULT_ENV"
echo ""

# ── Step 1: Figures + base stats.tex macros ─────────────────────────────
echo "── [1/3] generate_paper_figures.py ──"
python scripts/generate_paper_figures.py
echo ""

# ── Step 2: Wilcoxon table + transfer macros (appends to stats.tex) ─────
echo "── [2/3] generate_stats_tables.py ──"
python scripts/generate_stats_tables.py
echo ""

# ── Step 3: Ablation figures/table + ablation macros (appends to stats.tex) ──
echo "── [3/3] generate_ablation_figures.py ──"
python scripts/generate_ablation_figures.py
echo ""

echo "=== Done. All paper assets regenerated. ==="
echo "  stats.tex macros: $(wc -l < paper/tables/stats.tex) lines"
