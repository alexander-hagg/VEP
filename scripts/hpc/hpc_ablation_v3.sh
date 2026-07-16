#!/bin/bash
#SBATCH --job-name=VEP-ablation-curated-v3
#SBATCH --output=logs/vep_ablation_curated_v3_%j.out
#SBATCH --error=logs/vep_ablation_curated_v3_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=72:00:00
#SBATCH --mem=128G
#SBATCH --partition=hpc

# v3 HPC ablation driver — feature-group ablation for the combined encoding.
# See scripts/hpc/V3_CHANGES.md
#
# Usage:
#   sbatch --export=PDB_ID=6BQN,PSEUDO_RESOLUTION=1  scripts/hpc/hpc_ablation_v3.sh
#   sbatch --export=PDB_ID=6WTH,PSEUDO_RESOLUTION=1 scripts/hpc/hpc_ablation_v3.sh
#   sbatch --export=PDB_ID=6WTH_6BQN,PSEUDO_RESOLUTION=1   scripts/hpc/hpc_ablation_v3.sh
#
# Optional env vars (with defaults):
#   V3_IMBALANCE   = cost_sensitive  # v3 imbalance strategy (none|cost_sensitive|ros|brfc|xgb_inverse)
#   V3_TAG         = v3_hpc_ablation_featuregroup  # output subfolder tag
#   V3_SEEDS       = "42 43 44 45 46 47 48 49 50 51"  # outer-CV seeds (10 for full)

if [ -z "$PDB_ID" ]; then
    echo "ERROR: PDB_ID not set. Submit with --export=PDB_ID=..."
    exit 1
fi
case "$PDB_ID" in
    6BQN|6WTH|6WTH_6BQN|6WTH_6BQN_fixed) ;;
    *) echo "ERROR: PDB_ID must be 6BQN, 6WTH, 6WTH_6BQN, or 6WTH_6BQN_fixed"; exit 1 ;;
esac

V3_IMBALANCE=${V3_IMBALANCE:-cost_sensitive}
V3_TAG=${V3_TAG:-v3_hpc_ablation_featuregroup}
V3_SEEDS=${V3_SEEDS:-""}

# If no seeds provided, generate random seeds.
if [[ -z "${V3_SEEDS}" ]]; then
    RANDOM_SEEDS=""
    for i in $(seq 1 10); do
        RANDOM_SEED=$(( RANDOM % 100000 + 1 ))
        if [[ -z "${RANDOM_SEEDS}" ]]; then
            RANDOM_SEEDS="${RANDOM_SEED}"
        else
            RANDOM_SEEDS="${RANDOM_SEEDS} ${RANDOM_SEED}"
        fi
    done
    V3_SEEDS="${RANDOM_SEEDS}"
fi

source /home/ahagg2s/miniforge3/bin/activate vep
mkdir -p logs
cd "${SLURM_SUBMIT_DIR}" || exit 1

[ -f "data/2026-07-14_VEP_Revised_Data_KL.csv" ] || {
    echo "ERROR: 2026-07-14_VEP_Revised_Data_KL.csv not found"; exit 1; }

echo "=========================================="
echo "v3 Ablation (curated data) — $PDB_ID"
echo "Output: results/zooimprovement_hpc_v3/ablation/$PDB_ID/$V3_TAG/"
echo "Imbalance: $V3_IMBALANCE  Seeds: $V3_SEEDS  Tag: $V3_TAG"
echo "Start:  $(date)"
echo "=========================================="

# v3 defaults: StratifiedGroupKFold + macro-F1 inner objective
# + the v3 per-model class-imbalance strategy (default: cost_sensitive).
# Ablation is combined-only since only combined has named feature groups.
# See scripts/hpc/V3_CHANGES.md for the full rationale.
python scripts/experiments/run_ablation_v3.py \
    --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
    --encodings combined \
    --data-source curated \
    --outer-folds 5 --inner-folds 5 \
    --n-trials 1000 --n-jobs 64 \
    --verbose 1 \
    --cv-splitter position_ssp \
    --imbalance "$V3_IMBALANCE" \
    --optuna-objective macro_f1 \
    --seeds $V3_SEEDS \
    --save-models \
    --tag "$V3_TAG"

EXIT_CODE=$?
echo "End: $(date) — exit=$EXIT_CODE"
exit $EXIT_CODE
