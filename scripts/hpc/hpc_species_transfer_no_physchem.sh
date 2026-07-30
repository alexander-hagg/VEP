#!/bin/bash
#SBATCH --job-name=VEP-no-physchem
#SBATCH --output=logs/vep_no_physchem_%j.out
#SBATCH --error=logs/vep_no_physchem_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --time=72:00:00
#SBATCH --mem=64G
#SBATCH --partition=hpc

# v3 HPC species-transfer without physicochemical features.
# Runs all 10 v3 models on the combined encoding with the
# physicochemical feature group dropped.
#
# Usage:
#   sbatch --export=PDB_ID=6BQN   scripts/hpc/hpc_species_transfer_no_physchem.sh
#   sbatch --export=PDB_ID=6WTH   scripts/hpc/hpc_species_transfer_no_physchem.sh
#   sbatch --export=PDB_ID=6WTH_6BQN scripts/hpc/hpc_species_transfer_no_physchem.sh
#
# Required env vars:
#   PDB_ID     — PDB identifier (6BQN, 6WTH, or 6WTH_6BQN)
#
# Optional env vars (with defaults):
#   V3_IMBALANCE   = cost_sensitive
#   V3_TAG         = v3_hpc_no_physchem
#   V3_SEEDS       = (50 random seeds generated if empty)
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

# ---- Optional env vars with defaults ----------------------------------------
V3_IMBALANCE=${V3_IMBALANCE:-cost_sensitive}
V3_TAG=${V3_TAG:-v3_hpc_no_physchem}
V3_SEEDS=${V3_SEEDS:-""}
V3_SAVE_MODELS=${V3_SAVE_MODELS:-false}

# If no seeds provided, generate random seeds.
if [[ -z "${V3_SEEDS}" ]]; then
    RANDOM_SEEDS=""
    for i in $(seq 1 50); do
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
echo "v3 Species Transfer — No Physicochemical Features"
echo "PDB:     $PDB_ID"
echo "Output:  results/zooimprovement_hpc_v3/species_transfer/$PDB_ID/$V3_TAG/"
echo "Models:  logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost"
echo "Imbalance: $V3_IMBALANCE  Seeds: $V3_SEEDS  Tag: $V3_TAG"
echo "Start:   $(date)"
echo "=========================================="

# ---- Run --------------------------------------------------------------------
#    --models knn random_forest \
python scripts/experiments/run_species_transfer_no_physchem.py \
    --models logistic_regression svm_rbf svm_linear lightgbm mlp gaussian_nb xgboost catboost \
    --seeds $V3_SEEDS \
    --outer-folds 5 --inner-folds 3 --n-trials 250 \
    --n-jobs 14 --verbose 1 \
    --cv-splitter position_ssp \
    --imbalance "$V3_IMBALANCE" \
    --optuna-objective macro_f1 \
    --per-class-report \
    --save-models \
    --tag "$V3_TAG" \
    --pdb-id "$PDB_ID"

EXIT_CODE=$?

echo "End: $(date) — exit=$EXIT_CODE"
exit $EXIT_CODE