#!/bin/bash
#SBATCH --job-name=VEP-ablation-nc
#SBATCH --output=logs/vep_ablation_nc_%j.out
#SBATCH --error=logs/vep_ablation_nc_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=72:00:00
#SBATCH --mem=128G
#SBATCH --partition=hpc

# Usage:
#   sbatch --export=PDB_ID=6BQN,PSEUDO_RESOLUTION=1  scripts/hpc/hpc_ablation_noconflict.sh
#   sbatch --export=PDB_ID=6WTH,PSEUDO_RESOLUTION=1 scripts/hpc/hpc_ablation_noconflict.sh
#   sbatch --export=PDB_ID=6WTH_6BQN,PSEUDO_RESOLUTION=1   scripts/hpc/hpc_ablation_noconflict.sh
#   sbatch --export=PDB_ID=6WTH_6BQN_fixed,PSEUDO_RESOLUTION=1   scripts/hpc/hpc_ablation_noconflict.sh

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

[ -f data/processed/cleaned_mutations_noconflict.csv ] || {
    echo "ERROR: cleaned_mutations_noconflict.csv not found"; exit 1; }

OUTPUT_DIR=$(python scripts/hpc/resolve_outdir.py --experiment ablation)

echo "=========================================="
echo "Ablation — $PDB_ID"
echo "Output: $OUTPUT_DIR"
echo "Start:  $(date)"
echo "=========================================="

python scripts/experiments/run_ablation.py \
    --models catboost xgboost lightgbm random_forest svm_rbf logistic_regression svm_linear knn mlp gaussian_nb \
    --encodings combined \
    --data-source cleaned_noconflict \
    --outer-folds 5 --inner-folds 5 \
    --n-trials 50 --n-jobs 64 \
    --verbose 1 \
    --output-dir "$OUTPUT_DIR"

echo "End: $(date) — exit=$?"
