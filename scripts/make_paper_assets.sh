#!/usr/bin/env bash
# Regenerate every figure and LaTeX table/macro used by the paper.
#
#   bash scripts/make_paper_assets.sh              # all three structure templates
#   bash scripts/make_paper_assets.sh 6BQN         # single template
#
# Requires the `vep` conda environment (see README) and the v3 results in
# results/zooimprovement_hpc_v3/. Inkscape is needed for the PDF backend of the
# precision/recall figure.
#
# Writes to paper/figures/, paper/figures/v3/ and paper/tables/. Every output is
# derived — never edit those files by hand.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY="${PYTHON:-python}"
if [ $# -gt 0 ]; then
    PDBS=("$@")
else
    PDBS=(6BQN 6WTH 6WTH_6BQN)
fi

step() { printf '\n=== %s ===\n' "$*"; }

# paper/ holds generated output only; it is not tracked (see .gitignore).
mkdir -p paper/figures/v3 paper/tables

step "Species-transfer figures (heatmaps, deltas, encoding comparison)"
for pdb in "${PDBS[@]}"; do
    "$PY" scripts/paper/generate_v3_paper_figures.py --pdb "$pdb"
done

step "Feature-group ablation figures"
for pdb in "${PDBS[@]}"; do
    "$PY" scripts/paper/generate_v3_ablation_figures.py --pdb "$pdb"
done

step "LaTeX tables and stats.tex macros (6BQN — the paper's primary template)"
# The manuscript contains one version of each table, generated from the 6BQN
# template; per-template numbers appear in the figures and in the text.
"$PY" scripts/paper/generate_v3_stats_tables.py --pdb 6BQN

step "Per-class delta bars (NoPhysChem and full feature set)"
for pdb in "${PDBS[@]}"; do
    "$PY" scripts/paper/generate_per_class_delta_figure.py --pdb "$pdb"
    "$PY" scripts/paper/generate_per_class_delta_figure_all_features.py --pdb "$pdb"
done

step "Structural coverage figures (always all templates)"
"$PY" scripts/paper/generate_structure_coverage_v3.py
"$PY" scripts/paper/generate_structure_variant_coverage.py

step "Encoding demonstration figure"
"$PY" scripts/paper/generate_encoding_demo_figure.py

step "Per-class precision/recall figure"
"$PY" scripts/analysis/generate_class_precision_recall.py

printf '\nDone. Assets written to paper/figures/ and paper/tables/.\n'
printf 'Copy paper/figures/ and paper/tables/ next to the manuscript and compile it there.\n'
