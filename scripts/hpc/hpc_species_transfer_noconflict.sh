#!/bin/bash
#SBATCH --job-name=VEP-species-curated
#SBATCH --output=logs/vep_species_curated_%j.out
#SBATCH --error=logs/vep_species_curated_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=72:00:00
#SBATCH --mem=128G
#SBATCH --partition=hpc

# Usage:
#   sbatch --export=PDB_ID=6BQN,PSEUDO_RESOLUTION=1              scripts/hpc/hpc_species_transfer_noconflict.sh
#   sbatch --export=PDB_ID=6WTH,PSEUDO_RESOLUTION=1              scripts/hpc/hpc_species_transfer_noconflict.sh
#   sbatch --export=PDB_ID=6WTH_6BQN,PSEUDO_RESOLUTION=1        scripts/hpc/hpc_species_transfer_noconflict.sh

if [ -z "$PDB_ID" ]; then
    echo "ERROR: PDB_ID not set. Submit with --export=PDB_ID=..."
    exit 1
fi
case "$PDB_ID" in
    6BQN|6WTH|6WTH_6BQN|6WTH_6BQN_fixed) ;;
    *) echo "ERROR: PDB_ID must be 6BQN, 6WTH, 6WTH_6BQN, or 6WTH_6BQN_fixed"; exit 1 ;;
esac

source /home/ahagg2s/miniforge3/bin/activate vep
mkdir -p logs
cd "${SLURM_SUBMIT_DIR}" || exit 1

[ -f "data/VEP Revised data 08062026 KL.csv" ] || {
    echo "ERROR: VEP Revised data 08062026 KL.csv not found"; exit 1; }

OUTPUT_DIR=$(python scripts/hpc/resolve_outdir.py --experiment species_transfer --output-subdir zooimprovement_hpc_v2)

echo "=========================================="
echo "Species Transfer (curated data) — $PDB_ID (v2)"
echo "Output: $OUTPUT_DIR"
echo "Start:  $(date)"
echo "=========================================="

(while true; do
    echo "--- $(date) ---" >> "logs/mem_species_${SLURM_JOB_ID}.log"
    free -h >> "logs/mem_species_${SLURM_JOB_ID}.log"
    sleep 60
done) &
MEM_PID=$!

# v2 defaults: 10 seeds, StratifiedGroupKFold, macro-F1 inner objective,
# per-class 3-tuple readout.  See scripts/hpc/HPC_CHANGES.md §2.1-2.5.
python scripts/experiments/run_comparison.py \
    --species-transfer \
    --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
    --encodings ordinal onehot fullseq combined \
    --data-sources curated \
    --outer-folds 5 --inner-folds 5 --n-trials 50 \
    --n-jobs 60 --verbose 1 --save-models \
    --cv-splitter stratified_group_position \
    --imbalance inverse \
    --optuna-objective macro_f1 \
    --per-class-report \
    --seeds 42 43 44 45 46 123 456 789 1011 2024 \
    --output-subdir zooimprovement_hpc_v2 \
    --output-dir "$OUTPUT_DIR"

EXIT_CODE=$?
kill $MEM_PID 2>/dev/null

if [ $EXIT_CODE -eq 0 ]; then
    # v2: per-fold permutation_importance replaces the post-hoc SHAP refit
    # (E8 V1 method, see scripts/hpc/HPC_CHANGES.md §2.6).
    python scripts/experiments/compute_feature_importance_perfold.py \
        --output-dir "$OUTPUT_DIR" \
        --output-subdir zooimprovement_hpc_v2 \
        --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
        --encodings ordinal onehot fullseq combined \
        --data-sources curated \
        --seeds 42 43 44 45 46 123 456 789 1011 2024 \
        --outer-folds 5
fi

echo "End: $(date) — exit=$EXIT_CODE"
exit $EXIT_CODE
