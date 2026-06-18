#!/bin/bash
#SBATCH --job-name=VEP-species-curated-v3
#SBATCH --output=logs/vep_species_curated_v3_%j.out
#SBATCH --error=logs/vep_species_curated_v3_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=64
#SBATCH --time=72:00:00
#SBATCH --mem=128G
#SBATCH --partition=hpc

# v3 HPC species-transfer driver — see scripts/hpc/V3_CHANGES.md
#
# Usage:
#   sbatch --export=PDB_ID=6BQN,PSEUDO_RESOLUTION=1              scripts/hpc/hpc_species_transfer_v3.sh
#   sbatch --export=PDB_ID=6WTH,PSEUDO_RESOLUTION=1              scripts/hpc/hpc_species_transfer_v3.sh
#   sbatch --export=PDB_ID=6WTH_6BQN,PSEUDO_RESOLUTION=1        scripts/hpc/hpc_species_transfer_v3.sh
#
# Optional env vars (with defaults):
#   V3_IMBALANCE   = cost_sensitive  # v3 imbalance strategy (none|cost_sensitive|ros|brfc|xgb_inverse)
#   V3_TAG         = v3_hpc_pilot    # output subfolder tag
#   V3_SEEDS       = "42 43 44"      # outer-CV seeds (3 for pilot, 10 for full)

if [ -z "$PDB_ID" ]; then
    echo "ERROR: PDB_ID not set. Submit with --export=PDB_ID=..."
    exit 1
fi
case "$PDB_ID" in
    6BQN|6WTH|6WTH_6BQN|6WTH_6BQN_fixed) ;;
    *) echo "ERROR: PDB_ID must be 6BQN, 6WTH, 6WTH_6BQN, or 6WTH_6BQN_fixed"; exit 1 ;;
esac

V3_IMBALANCE=${V3_IMBALANCE:-cost_sensitive}
V3_TAG=${V3_TAG:-v3_hpc_pilot}
V3_SEEDS=${V3_SEEDS:-"42 43 44"}
# v3.1.0: V3_CV_SPLITTER controls the species-transfer outer CV.
#   - 'plain' (= StratifiedKFold): matches the v2 v-actual; for v2 vs v3 DeltaF1 comparability.
#   - 'position_ssp' (= StratifiedGroupKFold): the v3.1.0 honest readout; prevents
#     position-level leakage between train and test folds (v2 E1 finding: -4.68 pp).
V3_CV_SPLITTER=${V3_CV_SPLITTER:-position_ssp}
# v3.1.2: V3_SAVE_MODELS controls whether per-fold models are saved
# to output_dir/models/ via joblib.dump.  Default: false (saves disk).
V3_SAVE_MODELS=${V3_SAVE_MODELS:-false}

source /home/ahagg2s/miniforge3/bin/activate vep
mkdir -p logs
cd "${SLURM_SUBMIT_DIR}" || exit 1

[ -f "data/VEP Revised data 08062026 KL.csv" ] || {
    echo "ERROR: VEP Revised data 08062026 KL.csv not found"; exit 1; }

echo "=========================================="
echo "v3 Species Transfer (curated data) — $PDB_ID"
echo "Output: results/zooimprovement_hpc_v3/species_transfer/$PDB_ID/$V3_TAG/"
echo "Imbalance: $V3_IMBALANCE  CV splitter: $V3_CV_SPLITTER  Seeds: $V3_SEEDS  Tag: $V3_TAG"
echo "Start:  $(date)"
echo "=========================================="

# v3 defaults: StratifiedGroupKFold + macro-F1 inner objective
# + the v3 per-model class-imbalance strategy (default: cost_sensitive)
# + per-class 3-tuple (ΔF_LoF, ΔF_NnE, ΔF_GoF) readout.
# See scripts/hpc/V3_CHANGES.md for the full rationale.
python scripts/experiments/run_comparison_v3.py \
    --models logistic_regression svm_rbf svm_linear random_forest lightgbm knn mlp gaussian_nb xgboost catboost \
    --encodings combined \
    --data-sources curated \
    --outer-folds 5 --inner-folds 5 --n-trials 50 \
    --n-jobs 60 --verbose 1 \
    --cv-splitter position_ssp \
    --imbalance "$V3_IMBALANCE" \
    --optuna-objective macro_f1 \
    --cv-splitter "$V3_CV_SPLITTER" \
    --per-class-report \
    --seeds $V3_SEEDS \
    --save-models \
    --tag "$V3_TAG"

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    # v3: per-class summary replaces the v2 post-hoc permutation_importance
    # (the v3 species-transfer run does not save per-fold models by
    # default in v3.0.0, so true permutation_importance is deferred).
    python scripts/experiments/compute_feature_importance_perfold_v3.py \
        --output-dir "results/zooimprovement_hpc_v3/species_transfer/$PDB_ID/$V3_TAG"
fi

echo "End: $(date) — exit=$EXIT_CODE"
exit $EXIT_CODE
