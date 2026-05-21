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
#   sbatch --export=PDB_ID=6BQN,PSEUDO_RESOLUTION=1   scripts/hpc/hpc_feature_importance_posthoc.sh
#   sbatch --export=PDB_ID=6WTH,PSEUDO_RESOLUTION=1   scripts/hpc/hpc_feature_importance_posthoc.sh
#   sbatch --export=PDB_ID=6WTH_6BQN,PSEUDO_RESOLUTION=1 scripts/hpc/hpc_feature_importance_posthoc.sh
#   sbatch --export=PDB_ID=6WTH_6BQN_fixed,PSEUDO_RESOLUTION=1 scripts/hpc/hpc_feature_importance_posthoc.sh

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

OUTPUT_DIR=$(python scripts/hpc/resolve_outdir.py --experiment feature_importance)

# Find the most recent species_transfer run for this PDB_ID — that is where
# the saved models live (run_comparison.py --save-models writes them there).
SPECIES_TRANSFER_DIR=$(python - <<'EOF'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(".").resolve()))
from vep.config import PDB_ID, RESULTS_DIR
base = RESULTS_DIR / PDB_ID
runs = sorted(
    [d for d in base.iterdir() if d.is_dir() and d.name.startswith("run_")],
    key=lambda d: int(d.name.split("_")[1]),
)
# Pick the most recent run that contains a species_transfer subdirectory with models
for run in reversed(runs):
    candidate = run / "species_transfer"
    if (candidate / "models").exists():
        print(candidate)
        sys.exit(0)
print("", end="")  # none found
EOF
)

echo "=========================================="
echo "Feature Importance — $PDB_ID"
echo "Output:      $OUTPUT_DIR"
echo "Models from: ${SPECIES_TRANSFER_DIR:-NOT FOUND}"
echo "Start:  $(date)"
echo "=========================================="

if [ -z "$SPECIES_TRANSFER_DIR" ]; then
    echo "ERROR: No species_transfer run with saved models found under results/$PDB_ID/"
    exit 1
fi

python scripts/experiments/compute_feature_importance_posthoc.py \
    --output-dir "$OUTPUT_DIR" \
    --models-dir "$SPECIES_TRANSFER_DIR" \
    --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
    --encodings ordinal onehot fullseq combined \
    --data-sources cleaned_noconflict \
    --outer-folds 5

echo "End: $(date) — exit=$?"
