#!/bin/bash
#SBATCH --job-name=VEP-species
#SBATCH --output=logs/vep_species_%A_%a.out
#SBATCH --error=logs/vep_species_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=72:00:00
#SBATCH --mem=128G
#SBATCH --partition=hpc

# =============================================================================
# VEP Species Transfer Experiment
# =============================================================================
# Tests the hypothesis: Does adding mouse data improve human prediction?
#
# Three conditions compared on identical human test folds:
#   1. Human-only:  Baseline (~80 human samples)
#   2. Mouse-only:  Cross-species transfer (~242 mouse samples)
#   3. Mixed:       Human + all mouse data (augmentation)
#
# Uses 10 seeds for statistical robustness due to small human sample size.
#
# Usage:
#   sbatch scripts/hpc_species_transfer.sh
#
# Expected runtime: ~24-48 hours depending on n_trials
# =============================================================================

echo "=========================================="
echo "VEP Species Transfer Experiment"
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

echo ""
echo "Running species transfer comparison..."
echo "  Models: random_forest, lightgbm"
echo "  Encodings: engineered, engineered_original, combined"
echo "  Seeds: 10 (for statistical robustness)"
echo "  Data: cleaned_nodup"
echo ""

# Run species transfer experiment
# - Tree-based models (random_forest, lightgbm) for SHAP compatibility
# - Engineered feature encodings (most interpretable)
# - 10 seeds for robust statistics with small human sample size
# - Full HP optimization (50 trials)

# Background memory logger — writes RSS every 60s for post-mortem analysis
(while true; do
    echo "--- $(date) ---" >> "logs/mem_${SLURM_JOB_ID}.log"
    free -h >> "logs/mem_${SLURM_JOB_ID}.log"
    sleep 60
done) &
MEM_PID=$!
   
python scripts/run_comparison.py \
    --species-transfer \
    --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost\
    --encodings ordinal onehot fullseq engineered engineered_original combined \
    --data-sources noah cleaned_nodup \
    --outer-folds 5 \
    --inner-folds 5 \
    --n-trials 50 \
    --n-jobs 64 \
    --verbose 1 \
    --feature-importance \
    --save-models

EXIT_CODE=$?

# Stop memory logger
kill $MEM_PID 2>/dev/null

echo ""
echo "=========================================="
echo "End Time: $(date)"
echo "Exit Code: $EXIT_CODE"

if [ $EXIT_CODE -eq 0 ]; then
    echo "✓ Species transfer experiment completed successfully"
    echo ""
    echo "Results saved to: results/species_transfer/"
    echo "Run 'python scripts/generate_report.py' to include in HTML report"
else
    echo "✗ FAILED: Species transfer experiment"
fi

echo "=========================================="
exit $EXIT_CODE
