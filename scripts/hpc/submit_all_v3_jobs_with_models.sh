#!/bin/bash
# =============================================================================
# submit_all_v3_jobs_with_models.sh — submit all 9 v3 HPC jobs with model saving
# =============================================================================
#
# This script submits the full v3 HPC campaign (3 PDBs × 3 scripts = 9 jobs)
# with V3_SAVE_MODELS=true so the fitted per-fold models are saved to
# output_dir/models/ via joblib.dump (v3.1.2 fix).
#
# Usage:
#   bash scripts/hpc/submit_all_v3_jobs_with_models.sh
#
# Optional env vars (with defaults shown):
#   V3_SEEDS       = "42 43 44"      # outer-CV seeds (3 for pilot, 10 for full)
#   V3_IMBALANCE   = cost_sensitive  # v3 imbalance strategy
#   V3_TAG_PREFIX  = v3_hpc          # output subfolder tag prefix
#
# The 9 jobs:
#   Group 1: ablation (3 jobs, one per PDB)
#   Group 2: species-transfer plain (3 jobs, one per PDB; V3_CV_SPLITTER=plain)
#   Group 3: species-transfer position_ssp (3 jobs, one per PDB; V3_CV_SPLITTER=position_ssp)
#
# Wall-clock estimate: ~6-8 h per job on 64 cores; SLURM can run them in parallel.
# Total wall-clock: ~6-8 h per batch if run in parallel within a batch.
#
# Disk usage: ~5-20 GB per (PDB, tag) for the saved models.
# =============================================================================

set -euo pipefail

# Defaults (override via env vars).
V3_SEEDS=${V3_SEEDS:-"42 43 44"}
V3_IMBALANCE=${V3_IMBALANCE:-cost_sensitive}
V3_TAG_PREFIX=${V3_TAG_PREFIX:-v3_hpc}
V3_SAVE_MODELS=${V3_SAVE_MODELS:-true}

# PDB IDs to run (the v3 bash scripts accept: 6BQN, 6WTH, 6WTH_6BQN, 6WTH_6BQN_fixed).
PDBS=("6BQN" "6WTH" "6WTH_6BQN")

# Validate V3_SAVE_MODELS.
if [[ "${V3_SAVE_MODELS}" != "true" && "${V3_SAVE_MODELS}" != "false" ]]; then
    echo "ERROR: V3_SAVE_MODELS must be 'true' or 'false'; got '${V3_SAVE_MODELS}'" >&2
    exit 1
fi

echo "=========================================="
echo "v3 HPC campaign — all 9 jobs with model saving"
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
# Group 1: ablation (3 jobs, one per PDB)
# ----------------------------------------------------------------------------
echo "=== Group 1: ablation (3 jobs) ==="
for pdb in "${PDBS[@]}"; do
    tag="${V3_TAG_PREFIX}_ablation"
    echo "  Submitting ablation for PDB=${pdb}, tag=${tag}"
    job_id=$(sbatch \
        --export=PDB_ID="${pdb}",PSEUDO_RESOLUTION=1,V3_TAG="${tag}",V3_SEEDS="${V3_SEEDS}",V3_IMBALANCE="${V3_IMBALANCE}",V3_SAVE_MODELS="${V3_SAVE_MODELS}" \
        scripts/hpc/hpc_ablation_v3.sh | awk '{print $NF}')
    echo "    -> Job ID: ${job_id}"
    JOB_IDS+=("${job_id}")
done
echo ""

# ----------------------------------------------------------------------------
# Group 2: species-transfer plain (3 jobs, one per PDB; V3_CV_SPLITTER=plain)
# ----------------------------------------------------------------------------
echo "=== Group 2: species-transfer plain (3 jobs) ==="
for pdb in "${PDBS[@]}"; do
    tag="${V3_TAG_PREFIX}_species_plain"
    echo "  Submitting species-transfer plain for PDB=${pdb}, tag=${tag}"
    job_id=$(sbatch \
        --export=PDB_ID="${pdb}",PSEUDO_RESOLUTION=1,V3_TAG="${tag}",V3_SEEDS="${V3_SEEDS}",V3_IMBALANCE="${V3_IMBALANCE}",V3_CV_SPLITTER=plain,V3_SAVE_MODELS="${V3_SAVE_MODELS}" \
        scripts/hpc/hpc_species_transfer_v3.sh | awk '{print $NF}')
    echo "    -> Job ID: ${job_id}"
    JOB_IDS+=("${job_id}")
done
echo ""

# ----------------------------------------------------------------------------
# Group 3: species-transfer position_ssp (3 jobs, one per PDB; V3_CV_SPLITTER=position_ssp)
# ----------------------------------------------------------------------------
echo "=== Group 3: species-transfer position_ssp (3 jobs) ==="
for pdb in "${PDBS[@]}"; do
    tag="${V3_TAG_PREFIX}_species_ssp"
    echo "  Submitting species-transfer position_ssp for PDB=${pdb}, tag=${tag}"
    job_id=$(sbatch \
        --export=PDB_ID="${pdb}",PSEUDO_RESOLUTION=1,V3_TAG="${tag}",V3_SEEDS="${V3_SEEDS}",V3_IMBALANCE="${V3_IMBALANCE}",V3_CV_SPLITTER=position_ssp,V3_SAVE_MODELS="${V3_SAVE_MODELS}" \
        scripts/hpc/hpc_species_transfer_v3.sh | awk '{print $NF}')
    echo "    -> Job ID: ${job_id}"
    JOB_IDS+=("${job_id}")
done
echo ""

# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
echo "=========================================="
echo "All 9 jobs submitted successfully."
echo "=========================================="
echo "Job IDs:"
for i in "${!JOB_IDS[@]}"; do
    echo "  [$((i+1))/9] ${JOB_IDS[$i]}"
done
echo ""
echo "Monitor with: squeue -u \$USER"
echo "Cancel all with: scancel ${JOB_IDS[@]}"
echo ""
echo "Outputs will land in:"
echo "  results/zooimprovement_hpc_v3/ablation/{PDB_ID}/${V3_TAG_PREFIX}_ablation/"
echo "  results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/${V3_TAG_PREFIX}_species_plain/"
echo "  results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/${V3_TAG_PREFIX}_species_ssp/"
echo ""
echo "Saved models will be in:"
echo "  results/zooimprovement_hpc_v3/{ablation,species_transfer}/{PDB_ID}/{tag}/models/"
echo ""
echo "End: $(date)"
