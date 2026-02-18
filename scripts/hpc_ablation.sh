#!/usr/bin/env bash
#SBATCH --job-name=VEP-ablation
#SBATCH --output=logs/vep_ablation_%A_%a.out
#SBATCH --error=logs/vep_ablation_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=72:00:00
#SBATCH --mem=128G
#SBATCH --partition=hpc
# ===========================================================================
#  Feature-group ablation for ENaC VEP species-transfer experiments
#  Submit:  sbatch scripts/hpc_ablation.sh
# ===========================================================================

# ── Environment ──────────────────────────────────────────────────────
source /home/ahagg2s/miniforge3/bin/activate vep

mkdir -p logs
cd "${SLURM_SUBMIT_DIR}" || exit 1

echo "============================================================"
echo "VEP FEATURE-GROUP ABLATION"
echo "Date:       $(date)"
echo "Host:       $(hostname)"
echo "Job ID:     ${SLURM_JOB_ID}"
echo "CPUs:       ${SLURM_NTASKS_PER_NODE}"
echo "Memory:     128 GB"
echo "============================================================"

# ── Run ablation ─────────────────────────────────────────────────────
#     --models catboost xgboost lightgbm random_forest svm_rbf logistic_regression \
 
python scripts/run_ablation.py \
    --models svm_linear knn mlp gaussian_nb xgboost \
    --encodings combined \
    --data-source cleaned_nodup \
    --outer-folds 5 --inner-folds 5 \
    --n-trials 50 --n-jobs 64 \
    --verbose 1

echo "============================================================"
echo "Ablation finished at $(date)"
echo "============================================================"
