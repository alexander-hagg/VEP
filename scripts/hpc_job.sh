#!/bin/bash
#SBATCH --job-name=vep-compare
#SBATCH --output=logs/vep-%A_%a.out
#SBATCH --error=logs/vep-%A_%a.err
#SBATCH --array=0-15
#SBATCH --time=04:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4

# VEP HPC Job Script
# Runs one model/encoding combination per array task
#
# Usage:
#   sbatch scripts/hpc_job.sh
#
# The array jobs will cover all 16 combinations:
#   4 models x 4 encodings

# Activate environment
source ~/.bashrc
mamba activate vep

# Define models and encodings
MODELS=("logistic_regression" "svm_rbf" "random_forest" "lightgbm")
ENCODINGS=("ordinal" "onehot" "fullseq" "engineered")

# Calculate which model/encoding this task should run
N_ENCODINGS=${#ENCODINGS[@]}
MODEL_IDX=$((SLURM_ARRAY_TASK_ID / N_ENCODINGS))
ENCODING_IDX=$((SLURM_ARRAY_TASK_ID % N_ENCODINGS))

MODEL=${MODELS[$MODEL_IDX]}
ENCODING=${ENCODINGS[$ENCODING_IDX]}

echo "=========================================="
echo "VEP Experiment"
echo "Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Model: ${MODEL}"
echo "Encoding: ${ENCODING}"
echo "=========================================="

# Create logs directory
mkdir -p logs

# Change to repository root
cd "${SLURM_SUBMIT_DIR}/.."

# Run experiment
python -m vep.training.runner single \
    --model "${MODEL}" \
    --encoding "${ENCODING}" \
    --data-source original \
    --outer-folds 5 \
    --inner-folds 5 \
    --n-trials 50 \
    --seeds 42 123 456 789 1011 \
    --n-jobs 4 \
    --verbose 1

echo "Done: ${MODEL} / ${ENCODING}"
