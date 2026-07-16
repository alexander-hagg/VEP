#!/bin/bash
# =============================================================================
# submit_all_v3_jobs_with_models.sh — submit all 6 v3 HPC jobs with model saving
# =============================================================================
#
# This script submits the full v3 HPC campaign (3 PDBs × 2 scripts = 6 jobs)
# with V3_SAVE_MODELS=true so the fitted per-fold models are saved to
# output_dir/models/ via joblib.dump (v3.1.2 fix).
#
# Usage:
#   bash scripts/hpc/submit_all_v3_jobs_with_models.sh
#
# Optional env vars (with defaults shown):
#   V3_SEEDS       = "42 43 44 45 46 47 48 49 50 51"  # outer-CV seeds (10 for full)
#   V3_IMBALANCE   = cost_sensitive  # v3 imbalance strategy
#   V3_TAG_PREFIX  = v3_hpc          # output subfolder tag prefix
#
# The 6 jobs:
#   Group 1: ablation (3 jobs, one per PDB; combined encoding, 7 conditions)
#   Group 2: species-transfer ssp (3 jobs, one per PDB; 4 encodings, ssp splitter)
#
# Notes:
#   - The 'plain' splitter (Group 2 in v3.0.0) has been removed.
#     All species-transfer runs now use ssp (StratifiedGroupKFold).
#   - The ablation now runs 7 conditions (full + 3 drop_* + 3 only_*)
#     for the combined encoding only (feature-group ablation).
#   - The species-transfer runs all 4 encodings (ordinal, onehot, fullseq, combined)
#     in a single job per PDB.
#
# Wall-clock estimate: ~6-8 h per job on 64 cores; SLURM can run them in parallel.
# Total wall-clock: ~6-8 h per batch if run in parallel within a batch.
# Disk usage: ~5-20 GB per (PDB, tag) for the saved models.
# =============================================================================

set -euo pipefail

# Defaults (override via env vars).
V3_SEEDS=${V3_SEEDS:-"42 43 44 45 46 47 48 49 50 51 101 102 103 104 105 106 107 108 109 110 1001 1002 1003 1004 1005 1006 1007 1008 1009 1010"}
V3_IMBALANCE=${V3_IMBALANCE:-cost_sensitive}
V3_TAG_PREFIX=${V3_TAG_PREFIX:-v3_hpc}
V3_SAVE_MODELS=${V3_SAVE_MODELS:-true}

# PDB IDs to run (the v3 bash scripts accept: 6BQN, 6WTH, 6WTH_6BQN, 6WTH_6BQN_fixed).
PDBS=("6BQN") #  "6WTH" "6WTH_6BQN")

# Validate V3_SAVE_MODELS.
if [[ "${V3_SAVE_MODELS}" != "true" && "${V3_SAVE_MODELS}" != "false" ]]; then
    echo "ERROR: V3_SAVE_MODELS must be 'true' or 'false'; got '${V3_SAVE_MODELS}'" >&2
    exit 1
fi

echo "=========================================="
echo "v3 HPC campaign — 6 jobs (ablation + species-transfer ssp)"
echo "=========================================="
echo "PDBs:           ${PDBS[@]}"
echo "Seeds:          ${V3_SEEDS}"
echo "Imbalance:      ${V3_IMBALANCE}"
echo "Tag prefix:     ${V3_TAG_PREFIX}"
echo "Save models:    ${V3_SAVE_MODELS}"
echo "Start:          $(date)"
echo "=========================================="
echo ""

# Track submitted job IDs for monitoring.
JOB_IDS=()

# ----------------------------------------------------------------------------
# Group 1: ablation (3 jobs, one per PDB; combined encoding, 7 conditions)
# ----------------------------------------------------------------------------
echo "=== Group 1: ablation — feature-group (3 jobs) ==="
for pdb in "${PDBS[@]}"; do
    tag="${V3_TAG_PREFIX}_ablation_featuregroup"
    echo "  Submitting ablation for PDB=${pdb}, tag=${tag}"
    job_id=$(sbatch \
        --export=PDB_ID="${pdb}",PSEUDO_RESOLUTION=1,V3_TAG="${tag}",V3_SEEDS="${V3_SEEDS}",V3_IMBALANCE="${V3_IMBALANCE}",V3_SAVE_MODELS="${V3_SAVE_MODELS}" \
        scripts/hpc/hpc_ablation_v3.sh | awk '{print $NF}')
    echo "    -> Job ID: ${job_id}"
    JOB_IDS+=("${job_id}")
done
echo ""

# ----------------------------------------------------------------------------
# Group 2: species-transfer ssp (3 jobs, one per PDB; 4 encodings, ssp splitter)
# ----------------------------------------------------------------------------
echo "=== Group 2: species-transfer ssp — multi-encoding (3 jobs) ==="
for pdb in "${PDBS[@]}"; do
    tag="${V3_TAG_PREFIX}_species_ssp"
    echo "  Submitting species-transfer (4 encodings) for PDB=${pdb}, tag=${tag}"
    job_id=$(sbatch \
        --export=PDB_ID="${pdb}",PSEUDO_RESOLUTION=1,V3_TAG="${tag}",V3_SEEDS="${V3_SEEDS}",V3_IMBALANCE="${V3_IMBALANCE}",V3_SAVE_MODELS="${V3_SAVE_MODELS}" \
        scripts/hpc/hpc_species_transfer_v3.sh | awk '{print $NF}')
    echo "    -> Job ID: ${job_id}"
    JOB_IDS+=("${job_id}")
done
echo ""

# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
echo "=========================================="
echo "All 6 jobs submitted successfully."
echo "=========================================="
echo "Job IDs:"
for i in "${!JOB_IDS[@]}"; do
    echo "  [$((i+1))/6] ${JOB_IDS[$i]}"
done
echo ""
echo "Monitor with: squeue -u \$USER"
echo "Cancel all with: scancel ${JOB_IDS[@]}"
echo ""
echo "Outputs will land in:"
echo "  results/zooimprovement_hpc_v3/ablation/{PDB_ID}/${V3_TAG_PREFIX}_ablation_featuregroup/"
echo "  results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/${V3_TAG_PREFIX}_species_ssp/"
echo ""
echo "Saved models will be in:"
echo "  results/zooimprovement_hpc_v3/{ablation,species_transfer}/{PDB_ID}/{tag}/models/"
echo ""
echo "End: $(date)"
