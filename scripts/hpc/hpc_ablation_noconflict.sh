#!/usr/bin/env bash
#SBATCH --job-name=VEP-ablation-nc
#SBATCH --output=logs/vep_ablation_nc_%A_%a.out
#SBATCH --error=logs/vep_ablation_nc_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=72:00:00
#SBATCH --mem=128G
#SBATCH --partition=hpc
# =============================================================================
#  Feature-group ablation — Conflict-Free Dataset
#  Resolves the PDB structure from vep/config.py (PDB_ID) and auto-increments
#  an output directory: results/<PDB_ID>/run_<N>/ablation/
#
#  Prerequisites:
#    Run scripts/data/analyze_duplicates.py to generate
#    data/processed/cleaned_mutations_noconflict.csv first.
#
#  Submit:  sbatch scripts/hpc/hpc_ablation_noconflict.sh
#           (must be submitted from the repository root)
# ===========================================================================

# ── Environment ──────────────────────────────────────────────────────
source /home/ahagg2s/miniforge3/bin/activate vep

mkdir -p logs
cd "${SLURM_SUBMIT_DIR}" || exit 1

# Verify that the conflict-free dataset exists before launching
if [ ! -f "data/processed/cleaned_mutations_noconflict.csv" ]; then
    echo "ERROR: data/processed/cleaned_mutations_noconflict.csv not found."
    echo "       Run: python scripts/data/analyze_duplicates.py"
    exit 1
fi

# ── Resolve PDB_ID and output directory ─────────────────────────────
PDB_ID_VALUE=$(python -c "from vep.config import PDB_ID; print(PDB_ID)")
OUTPUT_DIR=$(python scripts/hpc/resolve_outdir.py --experiment ablation)

echo "============================================================"
echo "VEP FEATURE-GROUP ABLATION (Conflict-Free Dataset)"
echo "Date:       $(date)"
echo "Host:       $(hostname)"
echo "Job ID:     ${SLURM_JOB_ID}"
echo "CPUs:       ${SLURM_NTASKS_PER_NODE}"
echo "Memory:     128 GB"
echo "PDB:        $PDB_ID_VALUE"
echo "Output:     $OUTPUT_DIR"
echo "============================================================"

# ── Run ablation ─────────────────────────────────────────────────────
python scripts/experiments/run_ablation.py \
    --models catboost xgboost lightgbm random_forest svm_rbf logistic_regression svm_linear knn mlp gaussian_nb \
    --encodings combined \
    --data-source cleaned_noconflict \
    --outer-folds 5 --inner-folds 5 \
    --n-trials 50 --n-jobs 64 \
    --verbose 1

EXIT_CODE=$?

echo "============================================================"
echo "Ablation (conflict-free) finished at $(date)"
echo "Exit Code: $EXIT_CODE"
echo "============================================================"
exit $EXIT_CODE
