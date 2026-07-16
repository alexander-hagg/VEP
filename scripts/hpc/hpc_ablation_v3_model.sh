#!/bin/bash
#SBATCH --job-name=VEP-ablation-model-v3
#SBATCH --output=logs/vep_ablation_model_v3_%j.out
#SBATCH --error=logs/vep_ablation_model_v3_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --time=72:00:00
#SBATCH --mem=16G
#SBATCH --partition=hpc

# v3 HPC ablation per-model wrapper.
# Runs 1 model for a given PDB — enables fine-grained parallelism
# across the 10 models instead of running them all in one job.
#
# Usage:
#   sbatch --export=PDB_ID=6BQN,MODEL=xgboost        scripts/hpc/hpc_ablation_v3_model.sh
#   sbatch --export=PDB_ID=6WTH,MODEL=random_forest   scripts/hpc/hpc_ablation_v3_model.sh
#   sbatch --export=PDB_ID=6WTH_6BQN,MODEL=svm_rbf    scripts/hpc/hpc_ablation_v3_model.sh
#
# Required env vars:
#   PDB_ID     — PDB identifier (6BQN, 6WTH, or 6WTH_6BQN)
#   MODEL      — single model name
#
# Optional env vars (with defaults):
#   V3_IMBALANCE   = cost_sensitive
#   V3_TAG         = v3_hpc_ablation_featuregroup_${MODEL}
#   V3_SEEDS       = "42 43 44 45 46 123 456 789 1011 2024"
#   V3_SAVE_MODELS = false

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

# ---- Optional env vars with defaults ----------------------------------------
V3_IMBALANCE=${V3_IMBALANCE:-cost_sensitive}
V3_TAG=${V3_TAG:-v3_hpc_ablation_featuregroup_${MODEL}}
V3_SEEDS=${V3_SEEDS:-""}
V3_SAVE_MODELS=${V3_SAVE_MODELS:-false}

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

# ---- Setup ------------------------------------------------------------------
source /home/ahagg2s/miniforge3/bin/activate vep
mkdir -p logs
cd "${SLURM_SUBMIT_DIR}" || exit 1

[ -f "data/2026-07-14_VEP_Revised_Data_KL.csv" ] || {
    echo "ERROR: data/2026-07-14_VEP_Revised_Data_KL.csv not found"; exit 1; }

echo "=========================================="
echo "v3 Ablation per-model — $PDB_ID / $MODEL"
echo "Output: results/zooimprovement_hpc_v3/ablation/$PDB_ID/$V3_TAG/"
echo "Imbalance: $V3_IMBALANCE  Seeds: $V3_SEEDS  Tag: $V3_TAG"
echo "Model: $MODEL"
echo "Start:  $(date)"
echo "=========================================="

# ---- Run --------------------------------------------------------------------
python scripts/experiments/run_ablation_v3.py \
    --models "$MODEL" \
    --encodings combined \
    --data-source curated \
    --outer-folds 5 --inner-folds 5 \
    --n-trials 1000 --n-jobs 7 \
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
