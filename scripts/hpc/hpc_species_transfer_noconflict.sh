#!/bin/bash
#SBATCH --job-name=VEP-species-nc
#SBATCH --output=logs/vep_species_nc_%A_%a.out
#SBATCH --error=logs/vep_species_nc_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=72:00:00
#SBATCH --mem=128G
#SBATCH --partition=hpc

# =============================================================================
# VEP Species Transfer Experiment — Conflict-Free Dataset
# =============================================================================
# Replicates the main species-transfer experiment using the
# cleaned_noconflict dataset, which removes all 36 mutation identities
# that carry irresolvably conflicting effect labels.
#
# This provides a clean-room validation: results free from any label noise
# introduced by contradictory experimental annotations.
#
# Three conditions compared on identical human test folds:
#   1. Human-only:  Baseline (~human samples, conflict-free)
#   2. Mouse-only:  Cross-species transfer (conflict-free mouse samples)
#   3. Mixed:       Human + all mouse data (augmentation, conflict-free)
#
# Uses 10 seeds for statistical robustness due to small human sample size.
#
# Usage:
#   sbatch scripts/hpc/hpc_species_transfer_noconflict.sh
#   (must be submitted from the repository root)
#
# Prerequisites:
#   Run scripts/data/analyze_duplicates.py to generate
#   data/processed/cleaned_mutations_noconflict.csv first.
#
# Expected runtime: ~24-48 hours depending on n_trials
# =============================================================================

echo "=========================================="
echo "VEP Species Transfer Experiment (Conflict-Free Dataset)"
echo "=========================================="
echo "SLURM Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "CPUs: $SLURM_NTASKS_PER_NODE"
echo "Memory: $SLURM_MEM_PER_NODE"
echo "Start Time: $(date)"
echo "=========================================="

# Activate conda environment
source /home/ahagg2s/miniforge3/bin/activate vep

# Create logs directory if needed
mkdir -p logs

# Change to repository root
cd "${SLURM_SUBMIT_DIR}" || exit 1

# Verify that the conflict-free dataset exists before launching
if [ ! -f "data/processed/cleaned_mutations_noconflict.csv" ]; then
    echo "ERROR: data/processed/cleaned_mutations_noconflict.csv not found."
    echo "       Run: python scripts/data/analyze_duplicates.py"
    exit 1
fi

echo ""
echo "Running species transfer comparison (conflict-free dataset)..."
echo "  Models: all 10 models"
echo "  Encodings: ordinal, onehot, fullseq, combined"
echo "  Seeds: 10 (for statistical robustness)"
echo "  Data: cleaned_noconflict"
echo ""

# ── Resolve PDB_ID and output directory ─────────────────────────────
PDB_ID_VALUE=$(python -c "from vep.config import PDB_ID; print(PDB_ID)")
OUTPUT_DIR=$(python scripts/hpc/resolve_outdir.py --experiment species_transfer)
echo "  PDB structure: $PDB_ID_VALUE"
echo "  Output:        $OUTPUT_DIR"
echo ""

# Background memory logger — writes RSS every 60s for post-mortem analysis
(while true; do
    echo "--- $(date) ---" >> "logs/mem_nc_${SLURM_JOB_ID}.log"
    free -h >> "logs/mem_nc_${SLURM_JOB_ID}.log"
    sleep 60
done) &
MEM_PID=$!

python scripts/experiments/run_comparison.py \
    --species-transfer \
    --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
    --encodings ordinal onehot fullseq combined \
    --data-sources cleaned_noconflict \
    --outer-folds 5 \
    --inner-folds 5 \
    --n-trials 50 \
    --n-jobs 60 \
    --verbose 1 \
    --save-models \
    --output-dir "$OUTPUT_DIR"

EXIT_CODE=$?

# Stop memory logger
kill $MEM_PID 2>/dev/null

echo ""
echo "=========================================="
echo "End Time: $(date)"
echo "Exit Code: $EXIT_CODE"

if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ Species transfer (conflict-free) experiment completed successfully"
    echo ""
    echo "Results saved to: results/species_transfer_noconflict/"

    # --- Post-hoc feature importance ---
    # Feature importance is computed after the CV loop so that seeds can run
    # in parallel during training (inline importance forces sequential seeds).
    echo ""
    echo "Computing post-hoc feature importance from saved models..."
    python scripts/experiments/compute_feature_importance_posthoc.py \
        --output-dir "$OUTPUT_DIR" \
        --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
        --encodings ordinal onehot fullseq combined \
        --data-sources cleaned_noconflict \
        --outer-folds 5

    IMPORTANCE_EXIT=$?
    if [ $IMPORTANCE_EXIT -eq 0 ]; then
        echo "✓ Post-hoc feature importance computed"
        echo ""
        echo "Run 'python scripts/paper/generate_report.py' to include in HTML report"
    else
        echo "⚠ Feature importance step failed (exit $IMPORTANCE_EXIT) — main results are still valid"
    fi
else
    echo "✗ FAILED: Species transfer (conflict-free) experiment"
fi

echo "=========================================="
exit $EXIT_CODE
