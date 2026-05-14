#!/bin/bash
#SBATCH --job-name=VEP-importance
#SBATCH --output=logs/vep_importance_%A.out
#SBATCH --error=logs/vep_importance_%A.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=12:00:00
#SBATCH --mem=64G
#SBATCH --partition=hpc

# =============================================================================
# VEP Post-hoc Feature Importance — Conflict-Free Dataset
# =============================================================================
# Loads saved .joblib models from a previous --save-models run and computes
# SHAP / built-in feature importance on the held-out test folds.
#
# Run this after hpc_species_transfer_noconflict.sh has completed and the
# models/ subdirectory is populated.
#
# Usage:
#   sbatch scripts/hpc/hpc_feature_importance_posthoc.sh
#   (must be submitted from the repository root)
# =============================================================================

echo "=========================================="
echo "VEP Post-hoc Feature Importance"
echo "=========================================="
echo "SLURM Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "CPUs: $SLURM_NTASKS_PER_NODE"
echo "Start Time: $(date)"
echo "=========================================="

# Activate conda environment
source /home/ahagg2s/miniforge3/bin/activate vep

mkdir -p logs

cd "${SLURM_SUBMIT_DIR}" || exit 1

# Verify that saved models exist
if [ ! -d "results/species_transfer_noconflict/models" ]; then
    echo "ERROR: results/species_transfer_noconflict/models/ not found."
    echo "       Run hpc_species_transfer_noconflict.sh with --save-models first."
    exit 1
fi

echo ""
echo "Computing post-hoc feature importance from saved models..."
echo "  Output: results/species_transfer_noconflict/"
echo ""

python scripts/experiments/compute_feature_importance_posthoc.py \
    --output-dir results/species_transfer_noconflict \
    --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
    --encodings ordinal onehot fullseq combined \
    --data-sources cleaned_noconflict \
    --outer-folds 5

EXIT_CODE=$?

echo ""
echo "=========================================="
echo "End Time: $(date)"
echo "Exit Code: $EXIT_CODE"

if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ Post-hoc feature importance completed"
    echo "  Run 'python scripts/paper/generate_report.py' to include in HTML report"
else
    echo "✗ FAILED: Post-hoc feature importance"
fi

echo "=========================================="
exit $EXIT_CODE
