#!/bin/bash
# =============================================================================
# submit_no_physchem_all.sh
#
# Re-runs the v3 no-physicochem species-transfer experiment for ALL 10 models
# per PDB x seed-group, writing into the EXISTING seed-group tags so that each
# results.csv ends up complete (all 10 models).
#
# Background: the original no-physchem run only produced knn + random_forest
# results.  This script re-runs every model (including knn/rf) into the same
# seed-group directories, overwriting results.csv with the full 10-model set.
# Because _save_run_v3() overwrites results.csv, no merge step is needed.
#
# Usage (run on the HPC login node):
#     bash scripts/hpc/submit_no_physchem_all.sh
#
# This submits 15 SLURM jobs (3 PDBs x 5 seed-groups).
# =============================================================================
set -euo pipefail

HPC_SCRIPT="scripts/hpc/hpc_species_transfer_no_physchem.sh"

# Seeds per seed-group, per PDB.  6WTH_6BQN uses the same seeds as 6WTH.
declare -A SEEDS_6BQN=(
    ["seeds1_10"]="12572 14629 15540 16024 17079 18319 22480 30086 32129 7537"
    ["seeds11_20"]="11709 1762 17646 21587 22145 22788 24413 27991 5040 9953"
    ["seeds21_30"]="1006 10551 11982 13832 23539 26426 30629 5648 7279 8166"
    ["seeds31_40"]="11635 12855 13137 19274 1994 22426 29398 30101 30131 8858"
    ["seeds41_50"]="10167 16216 18295 20271 25393 4827 553 5827 6524 7293"
)
declare -A SEEDS_6WTH=(
    ["seeds1_10"]="12159 14555 15063 15831 17142 21018 2133 21671 2424 31007"
    ["seeds11_20"]="1036 19081 20568 2197 27421 28088 29516 30449 4626 917"
    ["seeds21_30"]="1243 14371 18400 25281 28150 635 6505 8064 8532 8565"
    ["seeds31_40"]="15317 15603 18785 24258 24340 26193 26700 27730 6281 982"
    ["seeds41_50"]="10828 11573 1169 12883 16732 17538 23637 23950 255 5236"
)

# 6WTH_6BQN shares the 6WTH seed set.
declare -A SEEDS_6WTH_6BQN=(
    ["seeds1_10"]="12159 14555 15063 15831 17142 21018 2133 21671 2424 31007"
    ["seeds11_20"]="1036 19081 20568 2197 27421 28088 29516 30449 4626 917"
    ["seeds21_30"]="1243 14371 18400 25281 28150 635 6505 8064 8532 8565"
    ["seeds31_40"]="15317 15603 18785 24258 24340 26193 26700 27730 6281 982"
    ["seeds41_50"]="10828 11573 1169 12883 16732 17538 23637 23950 255 5236"
)

# Optional: override the tag prefix (default matches existing dirs).
TAG_PREFIX="${V3_TAG_PREFIX:-v3_hpc_no_physchem}"

submit_pdb() {
    local pdb="$1"
    local -n seeds_map="$2"
    for group in seeds1_10 seeds11_20 seeds21_30 seeds31_40 seeds41_50; do
        local tag="${TAG_PREFIX}_${group}"
        local seeds="${seeds_map[$group]}"
        echo "Submitting: PDB=${pdb} TAG=${tag}"
        echo "  seeds: ${seeds}"
        sbatch --export=PDB_ID="${pdb}",V3_TAG="${tag}",V3_SEEDS="${seeds}" \
            "${HPC_SCRIPT}"
    done
}

submit_pdb "6BQN" SEEDS_6BQN
submit_pdb "6WTH" SEEDS_6WTH
submit_pdb "6WTH_6BQN" SEEDS_6WTH_6BQN

echo "All 15 no-physchem jobs submitted."