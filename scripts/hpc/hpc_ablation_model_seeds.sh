#!/bin/bash
#SBATCH --job-name=VEP-ablation-model-seeds-v3
#SBATCH --output=logs/vep_ablation_model_seeds_%j.out
#SBATCH --error=logs/vep_ablation_model_seeds_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --time=72:00:00
#SBATCH --mem=16G
#SBATCH --partition=hpc

# HPC ablation per-(model, seed-group) wrapper.
# Runs 1 model for a given PDB with a subset of seeds (e.g., 1-25 or 26-50)
# — enables splitting the 50-seed ablation into 2 seed-groups per model
# for finer parallelism.
#
# Usage:
#   sbatch --export=PDB_ID=6BQN,MODEL=xgboost,SEED_START=1,SEED_END=25 \
#       scripts/hpc/hpc_ablation_model_seeds.sh
#   sbatch --export=PDB_ID=6WTH,MODEL=random_forest,SEED_START=26,SEED_END=50 \
#       scripts/hpc/hpc_ablation_model_seeds.sh
#
# Required env vars:
#   PDB_ID        — PDB identifier (6BQN, 6WTH, or 6WTH_6BQN)
#   MODEL         — single model name
#   SEED_START — first seed index (1-based, e.g., 1 or 26)
#   SEED_END   — last seed index (e.g., 25 or 50)
#
# Optional env vars (with defaults):
#   IMBALANCE   = cost_sensitive
#   RUN_TAG         = v3_hpc_ablation_featuregroup_${MODEL}
#   SEEDS       = (25 random seeds generated if empty)
#   SAVE_MODELS = false
#   N_TRIALS    = 250

set -euo pipefail

# ---- Required: PDB_ID -------------------------------------------------------
if [ -z "${PDB_ID:-}" ]; then
    echo "ERROR: PDB_ID not set. Submit with --export=PDB_ID=..."
    exit 1
fi
case "$PDB_ID" in
    6BQN|6WTH|6WTH_6BQN|6WTH_6BQN_fixed) ;;
    *) echo "ERROR: PDB_ID must be 6BQN, 6WTH, 6WTH_6BQN, or 6WTH_6BQN_fixed"; exit 1 ;;
esac

# ---- Required: MODEL --------------------------------------------------------
if [ -z "${MODEL:-}" ]; then
    echo "ERROR: MODEL not set. Submit with --export=MODEL=..."
    exit 1
fi
case "$MODEL" in
    logistic_regression|svm_rbf|svm_linear|random_forest|lightgbm|knn|mlp|gaussian_nb|xgboost|catboost) ;;
    *) echo "ERROR: MODEL must be one of: logistic_regression, svm_rbf, svm_linear, random_forest, lightgbm, knn, mlp, gaussian_nb, xgboost, catboost (got: $MODEL)"; exit 1 ;;
esac

# ---- Required: SEED_START / SEED_END ----------------------------------
if [ -z "${SEED_START:-}" ]; then
    echo "ERROR: SEED_START not set. Submit with --export=SEED_START=..."
    exit 1
fi
if [ -z "${SEED_END:-}" ]; then
    echo "ERROR: SEED_END not set. Submit with --export=SEED_END=..."
    exit 1
fi

# ---- Optional env vars with defaults ----------------------------------------
IMBALANCE=${IMBALANCE:-cost_sensitive}
RUN_TAG=${RUN_TAG:-v3_hpc_ablation_featuregroup}
SEEDS=${SEEDS:-""}
SAVE_MODELS=${SAVE_MODELS:-false}
N_TRIALS=${N_TRIALS:-250}

# Compute number of seeds for this group.
NUM_SEEDS=$(( SEED_END - SEED_START + 1 ))

# If no seeds provided, generate NUM_SEEDS random seeds.
if [[ -z "${SEEDS}" ]]; then
    RANDOM_SEEDS=""
    for i in $(seq 1 "${NUM_SEEDS}"); do
        RANDOM_SEED=$(( RANDOM % 100000 + 1 ))
        if [[ -z "${RANDOM_SEEDS}" ]]; then
            RANDOM_SEEDS="${RANDOM_SEED}"
        else
            RANDOM_SEEDS="${RANDOM_SEEDS} ${RANDOM_SEED}"
        fi
    done
    SEEDS="${RANDOM_SEEDS}"
fi

# Build tag with seed range.
RUN_TAG="${RUN_TAG}_${MODEL}_seeds${SEED_START}_${SEED_END}"

# ---- Setup ------------------------------------------------------------------
source /home/ahagg2s/miniforge3/bin/activate vep
mkdir -p logs
cd "${SLURM_SUBMIT_DIR}" || exit 1

[ -f "data/2026-07-14_VEP_Revised_Data_KL.csv" ] || {
    echo "ERROR: data/2026-07-14_VEP_Revised_Data_KL.csv not found"; exit 1; }

echo "=========================================="
echo "Ablation per-(model, seed-group) — $PDB_ID / $MODEL"
echo "Seed range: ${SEED_START}–${SEED_END}  (${NUM_SEEDS} seeds)"
echo "Output: results/zooimprovement_hpc_v3/ablation/$PDB_ID/$RUN_TAG/"
echo "Imbalance: $IMBALANCE  Seeds: $SEEDS  Tag: $RUN_TAG"
echo "Model: $MODEL  n_trials: $N_TRIALS"
echo "Start:  $(date)"
echo "=========================================="

# ---- Run --------------------------------------------------------------------
python scripts/experiments/run_ablation.py \
    --models "$MODEL" \
    --encodings combined \
    --data-source curated \
    --outer-folds 5 --inner-folds 3 \
    --n-trials "${N_TRIALS}" --n-jobs 7 \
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