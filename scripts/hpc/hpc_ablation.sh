#!/bin/bash
#SBATCH --job-name=VEP-ablation-curated-v3
#SBATCH --output=logs/vep_ablation_curated_%j.out
#SBATCH --error=logs/vep_ablation_curated_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=72:00:00
#SBATCH --mem=128G
#SBATCH --partition=hpc

# HPC ablation driver — feature-group ablation for the combined encoding.
# See scripts/hpc/CHANGES.md
#
# Usage:
#   sbatch --export=PDB_ID=6BQN,PSEUDO_RESOLUTION=1  scripts/hpc/hpc_ablation.sh
#   sbatch --export=PDB_ID=6WTH,PSEUDO_RESOLUTION=1 scripts/hpc/hpc_ablation.sh
#   sbatch --export=PDB_ID=6WTH_6BQN,PSEUDO_RESOLUTION=1   scripts/hpc/hpc_ablation.sh
#
# Optional env vars (with defaults):
#   IMBALANCE   = cost_sensitive  # imbalance strategy (none|cost_sensitive|ros|brfc|xgb_inverse)
#   RUN_TAG         = v3_hpc_ablation_featuregroup  # output subfolder tag
#   SEEDS       = "42 43 44 45 46 47 48 49 50 51"  # outer-CV seeds (10 for full)

if [ -z "$PDB_ID" ]; then
    echo "ERROR: PDB_ID not set. Submit with --export=PDB_ID=..."
    exit 1
fi
case "$PDB_ID" in
    6BQN|6WTH|6WTH_6BQN|6WTH_6BQN_fixed) ;;
    *) echo "ERROR: PDB_ID must be 6BQN, 6WTH, 6WTH_6BQN, or 6WTH_6BQN_fixed"; exit 1 ;;
esac

IMBALANCE=${IMBALANCE:-cost_sensitive}
RUN_TAG=${RUN_TAG:-v3_hpc_ablation_featuregroup}
SEEDS=${SEEDS:-""}

# If no seeds provided, generate random seeds.
if [[ -z "${SEEDS}" ]]; then
    RANDOM_SEEDS=""
    for i in $(seq 1 50); do
        RANDOM_SEED=$(( RANDOM % 100000 + 1 ))
        if [[ -z "${RANDOM_SEEDS}" ]]; then
            RANDOM_SEEDS="${RANDOM_SEED}"
        else
            RANDOM_SEEDS="${RANDOM_SEEDS} ${RANDOM_SEED}"
        fi
    done
    SEEDS="${RANDOM_SEEDS}"
fi

source /home/ahagg2s/miniforge3/bin/activate vep
mkdir -p logs
cd "${SLURM_SUBMIT_DIR}" || exit 1

[ -f "data/2026-07-14_VEP_Revised_Data_KL.csv" ] || {
    echo "ERROR: 2026-07-14_VEP_Revised_Data_KL.csv not found"; exit 1; }

echo "=========================================="
echo "Ablation (curated data) — $PDB_ID"
echo "Output: results/zooimprovement_hpc_v3/ablation/$PDB_ID/$RUN_TAG/"
echo "Imbalance: $IMBALANCE  Seeds: $SEEDS  Tag: $RUN_TAG"
echo "Start:  $(date)"
echo "=========================================="

# defaults: StratifiedGroupKFold + macro-F1 inner objective
# + the per-model class-imbalance strategy (default: cost_sensitive).
# Ablation is combined-only since only combined has named feature groups.
# See scripts/hpc/CHANGES.md for the full rationale.
python scripts/experiments/run_ablation.py \
    --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
    --encodings combined \
    --data-source curated \
    --outer-folds 5 --inner-folds 3 \
    --n-trials 250 --n-jobs 64 \
    --verbose 1 \
    --cv-splitter position_ssp \
    --imbalance "$IMBALANCE" \
    --optuna-objective macro_f1 \
    --seeds $SEEDS \
    --save-models \
    --tag "$RUN_TAG"

EXIT_CODE=$?
echo "End: $(date) — exit=$EXIT_CODE"
exit $EXIT_CODE
