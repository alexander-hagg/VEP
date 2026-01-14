#!/bin/bash
# Aggregate results from HPC jobs
#
# Usage:
#   ./scripts/aggregate_results.sh

cd "$(dirname "$0")/.."

echo "Aggregating VEP results..."

# Activate environment
source ~/.bashrc
mamba activate vep

# Run aggregation
python -m vep.training.runner aggregate \
    --results-dir results/experiments \
    --output-file results/final_comparison.csv

echo ""
echo "Results saved to: results/final_comparison.csv"
