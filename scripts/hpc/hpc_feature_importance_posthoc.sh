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
# Loads saved .joblib models from a species-transfer run and computes
# SHAP / built-in feature importance on the held-out test folds.
#
# Resolves the PDB structure from vep/config.py (PDB_ID) and auto-increments
# an output directory: results/<PDB_ID>/run_<N>/feature_importance/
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

# ── Resolve PDB_ID and output directory ─────────────────────────────
PDB_ID_VALUE=$(python -c "from vep.config import PDB_ID; print(PDB_ID)")
OUTPUT_DIR=$(python scripts/hpc/resolve_outdir.py --experiment feature_importance)

echo ""
echo "PDB structure: $PDB_ID_VALUE"
echo "Output:        $OUTPUT_DIR"
echo ""

python scripts/experiments/compute_feature_importance_posthoc.py \
    --output-dir "$OUTPUT_DIR" \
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
else
    echo "✗ FAILED: Post-hoc feature importance"
fi

echo "=========================================="
exit $EXIT_CODE
