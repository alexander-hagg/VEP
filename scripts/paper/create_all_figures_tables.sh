#!/bin/bash

python scripts/paper/generate_v3_paper_figures.py

# Feature-group ablation figures — default PDB 6BQN
python scripts/paper/generate_v3_ablation_figures.py

# All LaTeX tables (full_results, top_results, perclass_f1, hp_table,
# ablation, stats, wilcoxon, reduced_features) — default PDB 6BQN
python scripts/paper/generate_v3_stats_tables.py

# Per-class ΔF1 bar chart (top-3 models, no-physicochem/combined encoding) — default PDB 6BQN
python scripts/paper/generate_per_class_delta_figure.py

# Per-class ΔF1 bar chart (top-3 models, full Features encoding) — default PDB 6BQN
python scripts/paper/generate_per_class_delta_figure_all_features.py

# Structural coverage figure — SI section, always uses all PDBs
python scripts/paper/generate_structure_coverage_v3.py