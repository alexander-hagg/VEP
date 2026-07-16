#!/bin/bash
#SBATCH --job-name=VEP-species-encoding-v3
#SBATCH --output=logs/vep_species_encoding_v3_%j.out
#SBATCH --error=logs/vep_species_encoding_v3_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --time=72:00:00
#SBATCH --mem=64G
#SBATCH --partition=hpc

# v3 HPC species-transfer per-encoding wrapper.
# Runs 1 encoding for a given PDB — enables fine-grained parallelism
# across the 4 encodings instead of running them all in one job.
#
# Usage:
#   sbatch --export=PDB_ID=6BQN,ENCODING=ordinal   scripts/hpc/hpc_species_transfer_v3_encoding.sh
#   sbatch --export=PDB_ID=6WTH,ENCODING=onehot    scripts/hpc/hpc_species_transfer_v3_encoding.sh
#   sbatch --export=PDB_ID=6WTH_6BQN,ENCODING=fullseq scripts/hpc/hpc_species_transfer_v3_encoding.sh
#
# Required env vars:
#   PDB_ID     — PDB identifier (6BQN, 6WTH, or 6WTH_6BQN)
#   ENCODING   — single encoding (ordinal, onehot, fullseq, or combined)
#
# Optional env vars (with defaults):
#   V3_IMBALANCE   = cost_sensitive
#   V3_TAG         = v3_hpc_species_ssp_${ENCODING}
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

# ---- Required: ENCODING -----------------------------------------------------
if [ -z "${ENCODING:-}" ]; then
    echo "ERROR: ENCODING not set. Submit with --export=ENCODING=..."
    exit 1
fi
case "$ENCODING" in
    ordinal|onehot|fullseq|combined) ;;
    *) echo "ERROR: ENCODING must be one of: ordinal, onehot, fullseq, combined (got: $ENCODING)"; exit 1 ;;
esac

# ---- Optional env vars with defaults ----------------------------------------
V3_IMBALANCE=${V3_IMBALANCE:-cost_sensitive}
V3_TAG=${V3_TAG:-v3_hpc_species_ssp_${ENCODING}}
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
echo "v3 Species Transfer per-encoding — $PDB_ID / $ENCODING"
echo "Output: results/zooimprovement_hpc_v3/species_transfer/$PDB_ID/$V3_TAG/"
echo "Imbalance: $V3_IMBALANCE  Seeds: $V3_SEEDS  Tag: $V3_TAG"
echo "Encoding: $ENCODING"
echo "Start:  $(date)"
echo "=========================================="

# ---- Run --------------------------------------------------------------------
python scripts/experiments/run_comparison_v3.py \
    --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
    --encodings "$ENCODING" \
    --data-sources curated \
    --outer-folds 5 --inner-folds 5 --n-trials 1000 \
    --n-jobs 14 --verbose 1 \
    --cv-splitter position_ssp \
    --imbalance "$V3_IMBALANCE" \
    --optuna-objective macro_f1 \
    --per-class-report \
    --seeds $V3_SEEDS \
    --save-models \
    --tag "$V3_TAG"

EXIT_CODE=$?

# ---- Post-run: feature importance -------------------------------------------
if [ $EXIT_CODE -eq 0 ]; then
    python scripts/experiments/compute_feature_importance_perfold_v3.py \
        --output-dir "results/zooimprovement_hpc_v3/species_transfer/$PDB_ID/$V3_TAG"
fi

echo "End: $(date) — exit=$EXIT_CODE"
exit $EXIT_CODE