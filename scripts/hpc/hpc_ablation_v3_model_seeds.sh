#!/bin/bash
#SBATCH --job-name=VEP-ablation-model-seeds-v3
#SBATCH --output=logs/vep_ablation_model_seeds_v3_%j.out
#SBATCH --error=logs/vep_ablation_model_seeds_v3_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --time=72:00:00
#SBATCH --mem=16G
#SBATCH --partition=hpc

# v3 HPC ablation per-(model, seed-group) wrapper.
# Runs 1 model for a given PDB with a subset of seeds (e.g., 1-25 or 26-50)
# — enables splitting the 50-seed ablation into 2 seed-groups per model
# for finer parallelism.
#
# Usage:
#   sbatch --export=PDB_ID=6BQN,MODEL=xgboost,V3_SEED_START=1,V3_SEED_END=25 \
#       scripts/hpc/hpc_ablation_v3_model_seeds.sh
#   sbatch --export=PDB_ID=6WTH,MODEL=random_forest,V3_SEED_START=26,V3_SEED_END=50 \
#       scripts/hpc/hpc_ablation_v3_model_seeds.sh
#
# Required env vars:
#   PDB_ID        — PDB identifier (6BQN, 6WTH, or 6WTH_6BQN)
#   MODEL         — single model name
#   V3_SEED_START — first seed index (1-based, e.g., 1 or 26)
#   V3_SEED_END   — last seed index (e.g., 25 or 50)
#
# Optional env vars (with defaults):
#   V3_IMBALANCE   = cost_sensitive
#   V3_TAG         = v3_hpc_ablation_featuregroup_${MODEL}
#   V3_SEEDS       = (25 random seeds generated if empty)
#   V3_SAVE_MODELS = false
#   V3_N_TRIALS    = 250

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

# ---- Required: V3_SEED_START / V3_SEED_END ----------------------------------
if [ -z "${V3_SEED_START:-}" ]; then
    echo "ERROR: V3_SEED_START not set. Submit with --export=V3_SEED_START=..."
    exit 1
fi
if [ -z "${V3_SEED_END:-}" ]; then
    echo "ERROR: V3_SEED_END not set. Submit with --export=V3_SEED_END=..."
    exit 1
fi

# ---- Optional env vars with defaults ----------------------------------------
V3_IMBALANCE=${V3_IMBALANCE:-cost_sensitive}
V3_TAG=${V3_TAG:-v3_hpc_ablation_featuregroup}
V3_SEEDS=${V3_SEEDS:-""}
V3_SAVE_MODELS=${V3_SAVE_MODELS:-false}
V3_N_TRIALS=${V3_N_TRIALS:-250}

# Compute number of seeds for this group.
NUM_SEEDS=$(( V3_SEED_END - V3_SEED_START + 1 ))

# If no seeds provided, generate NUM_SEEDS random seeds.
if [[ -z "${V3_SEEDS}" ]]; then
    RANDOM_SEEDS=""
    for i in $(seq 1 "${NUM_SEEDS}"); do
        RANDOM_SEED=$(( RANDOM % 100000 + 1 ))
        if [[ -z "${RANDOM_SEEDS}" ]]; then
            RANDOM_SEEDS="${RANDOM_SEED}"
        else
            RANDOM_SEEDS="${RANDOM_SEEDS} ${RANDOM_SEED}"
        fi
    done
    V3_SEEDS="${RANDOM_SEEDS}"
fi

# Build tag with seed range.
V3_TAG="${V3_TAG}_${MODEL}_seeds${V3_SEED_START}_${V3_SEED_END}"

# ---- Setup ------------------------------------------------------------------
source /home/ahagg2s/miniforge3/bin/activate vep
mkdir -p logs
cd "${SLURM_SUBMIT_DIR}" || exit 1

[ -f "data/2026-07-14_VEP_Revised_Data_KL.csv" ] || {
    echo "ERROR: data/2026-07-14_VEP_Revised_Data_KL.csv not found"; exit 1; }

echo "=========================================="
echo "v3 Ablation per-(model, seed-group) — $PDB_ID / $MODEL"
echo "Seed range: ${V3_SEED_START}–${V3_SEED_END}  (${NUM_SEEDS} seeds)"
echo "Output: results/zooimprovement_hpc_v3/ablation/$PDB_ID/$V3_TAG/"
echo "Imbalance: $V3_IMBALANCE  Seeds: $V3_SEEDS  Tag: $V3_TAG"
echo "Model: $MODEL  n_trials: $V3_N_TRIALS"
echo "Start:  $(date)"
echo "=========================================="

# ---- Run --------------------------------------------------------------------
python scripts/experiments/run_ablation_v3.py \
    --models "$MODEL" \
    --encodings combined \
    --data-source curated \
    --outer-folds 5 --inner-folds 3 \
    --n-trials "${V3_N_TRIALS}" --n-jobs 7 \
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