#!/bin/bash
#SBATCH --job-name=VEP-importance
#SBATCH --output=logs/vep_importance_%j.out
#SBATCH --error=logs/vep_importance_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --partition=hpc

# Usage:
#   sbatch --export=PDB_ID=6BQN   scripts/hpc/hpc_feature_importance_posthoc.sh
#   sbatch --export=PDB_ID=6WTH   scripts/hpc/hpc_feature_importance_posthoc.sh
#   sbatch --export=PDB_ID=6WTH_6BQN scripts/hpc/hpc_feature_importance_posthoc.sh

if [ -z "$PDB_ID" ]; then
    echo "ERROR: PDB_ID not set. Submit with --export=PDB_ID=..."
    exit 1
fi
case "$PDB_ID" in
    6BQN|6WTH|6WTH_6BQN) ;;
    *) echo "ERROR: PDB_ID must be 6BQN, 6WTH, or 6WTH_6BQN"; exit 1 ;;
esac

source /home/ahagg2s/miniforge3/bin/activate vep
mkdir -p logs
cd "${SLURM_SUBMIT_DIR}" || exit 1

OUTPUT_DIR=$(python scripts/hpc/resolve_outdir.py --experiment feature_importance)

echo "=========================================="
echo "Feature Importance — $PDB_ID"
echo "Output: $OUTPUT_DIR"
echo "Start:  $(date)"
echo "=========================================="

python scripts/experiments/compute_feature_importance_posthoc.py \
    --output-dir "$OUTPUT_DIR" \
    --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
    --encodings ordinal onehot fullseq combined \
    --data-sources cleaned_noconflict \
    --outer-folds 5

echo "End: $(date) — exit=$?"
