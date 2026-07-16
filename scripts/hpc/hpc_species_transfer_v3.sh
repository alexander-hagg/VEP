#!/bin/bash
#SBATCH --job-name=VEP-species-curated-v3
#SBATCH --output=logs/vep_species_curated_v3_%j.out
#SBATCH --error=logs/vep_species_curated_v3_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=72:00:00
#SBATCH --mem=128G
#SBATCH --partition=hpc

# v3 HPC species-transfer driver — multi-encoding + ssp-only.
# See scripts/hpc/V3_CHANGES.md
#
# Usage:
#   sbatch --export=PDB_ID=6BQN,PSEUDO_RESOLUTION=1              scripts/hpc/hpc_species_transfer_v3.sh
#   sbatch --export=PDB_ID=6WTH,PSEUDO_RESOLUTION=1              scripts/hpc/hpc_species_transfer_v3.sh
#   sbatch --export=PDB_ID=6WTH_6BQN,PSEUDO_RESOLUTION=1        scripts/hpc/hpc_species_transfer_v3.sh
#
# Optional env vars (with defaults):
#   V3_IMBALANCE   = cost_sensitive  # v3 imbalance strategy (none|cost_sensitive|ros|brfc|xgb_inverse)
#   V3_TAG         = v3_hpc_species_ssp  # output subfolder tag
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
V3_TAG=${V3_TAG:-v3_hpc_species_ssp}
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

# v3 now uses only ssp (StratifiedGroupKFold) for species-transfer.
# The 'plain' splitter was removed since the v3 pipeline now supports
# all 4 encodings and uses ssp exclusively.
V3_CV_SPLITTER=position_ssp
# v3.1.2: V3_SAVE_MODELS controls whether per-fold models are saved
# to output_dir/models/ via joblib.dump.  Default: false (saves disk).
V3_SAVE_MODELS=${V3_SAVE_MODELS:-false}

source /home/ahagg2s/miniforge3/bin/activate vep
mkdir -p logs
cd "${SLURM_SUBMIT_DIR}" || exit 1

[ -f "data/2026-07-14_VEP_Revised_Data_KL.csv" ] || {
    echo "ERROR: 2026-07-14_VEP_Revised_Data_KL.csv not found"; exit 1; }

echo "=========================================="
echo "v3 Species Transfer (curated data) — $PDB_ID"
echo "Output: results/zooimprovement_hpc_v3/species_transfer/$PDB_ID/$V3_TAG/"
echo "Imbalance: $V3_IMBALANCE  Seeds: $V3_SEEDS  Tag: $V3_TAG"
echo "Encodings: ordinal onehot fullseq combined"
echo "Start:  $(date)"
echo "=========================================="

# v3 defaults: StratifiedGroupKFold (ssp) + macro-F1 inner objective
# + the v3 per-model class-imbalance strategy (default: cost_sensitive)
# + per-class 3-tuple (ΔF_LoF, ΔF_NnE, ΔF_GoF) readout.
# All 4 encodings are run in a single job (results.csv has an 'encoding' column).
# See scripts/hpc/V3_CHANGES.md for the full rationale.
python scripts/experiments/run_comparison_v3.py \
    --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
    --encodings ordinal onehot fullseq combined \
    --data-sources curated \
    --outer-folds 5 --inner-folds 5 --n-trials 1000 \
    --n-jobs 60 --verbose 1 \
    --cv-splitter "$V3_CV_SPLITTER" \
    --imbalance "$V3_IMBALANCE" \
    --optuna-objective macro_f1 \
    --per-class-report \
    --seeds $V3_SEEDS \
    --save-models \
    --tag "$V3_TAG"

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    python scripts/experiments/compute_feature_importance_perfold_v3.py \
        --output-dir "results/zooimprovement_hpc_v3/species_transfer/$PDB_ID/$V3_TAG"
fi

echo "End: $(date) — exit=$EXIT_CODE"
exit $EXIT_CODE
