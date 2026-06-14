#!/bin/bash
#SBATCH --job-name=VEP-ablation-curated
#SBATCH --output=logs/vep_ablation_curated_%j.out
#SBATCH --error=logs/vep_ablation_curated_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=72:00:00
#SBATCH --mem=128G
#SBATCH --partition=hpc

# Usage:
#   sbatch --export=PDB_ID=6BQN,PSEUDO_RESOLUTION=1  scripts/hpc/hpc_ablation_noconflict.sh
#   sbatch --export=PDB_ID=6WTH,PSEUDO_RESOLUTION=1 scripts/hpc/hpc_ablation_noconflict.sh
#   sbatch --export=PDB_ID=6WTH_6BQN,PSEUDO_RESOLUTION=1   scripts/hpc/hpc_ablation_noconflict.sh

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

OUTPUT_DIR=$(python scripts/hpc/resolve_outdir.py --experiment ablation --output-subdir zooimprovement_hpc_v2)

echo "=========================================="
echo "Ablation (curated data) — $PDB_ID (v2)"
echo "Output: $OUTPUT_DIR"
echo "Start:  $(date)"
echo "=========================================="

# v2 defaults: StratifiedGroupKFold + inverse class weights + macro-F1 inner objective
# + 10 seeds.  See scripts/hpc/HPC_CHANGES.md §2.1-2.4.
python scripts/experiments/run_ablation.py \
    --models catboost xgboost lightgbm random_forest svm_rbf logistic_regression svm_linear knn mlp gaussian_nb \
    --encodings combined \
    --data-source curated \
    --outer-folds 5 --inner-folds 5 \
    --n-trials 50 --n-jobs 64 \
    --verbose 1 \
    --cv-splitter stratified_group_position \
    --imbalance inverse \
    --optuna-objective macro_f1 \
    --seeds 42 43 44 45 46 123 456 789 1011 2024 \
    --output-subdir zooimprovement_hpc_v2 \
    --output-dir "$OUTPUT_DIR"

echo "End: $(date) — exit=$?"
