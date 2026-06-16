#!/usr/bin/env bash
# run_all.sh — Run the 10 zooimprovement experiments in sequence.
#
# Configurable via env vars (with defaults):
#   SEEDS       comma-separated random seeds (default: 42,43,44)
#   N_TRIALS    Optuna trials per inner HP search (default: 30)
#   OUTER_FOLDS outer CV folds (default: 5)
#   INNER_FOLDS inner CV folds (default: 3)
#   N_JOBS      Optuna trials in parallel -- passed to every experiment as
#               --n-jobs "$N_JOBS" and stored in summary.json (default: 1)
#   QUICK       if non-empty, run in --quick mode (1 seed × 3 trials × 3-fold × 2-fold)
#   PYTHON      python executable (default: /home/alex/miniforge3/envs/vep/bin/python)
#
# Stdout+stderr from all experiments is captured to results/zooimprovement/run_all.log.
# The script exits non-zero on the first failure.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RESULTS_DIR="${PROJECT_ROOT}/results/zooimprovement"
LOG_FILE="${RESULTS_DIR}/run_all.log"

SEEDS="${SEEDS:-42,43,44}"
N_TRIALS="${N_TRIALS:-30}"
OUTER_FOLDS="${OUTER_FOLDS:-5}"
INNER_FOLDS="${INNER_FOLDS:-3}"
N_JOBS="${N_JOBS:-1}"
QUICK_FLAG=""
if [[ -n "${QUICK:-}" ]]; then
    QUICK_FLAG="--quick"
fi
PYTHON="${PYTHON:-/home/alex/miniforge3/envs/vep/bin/python}"

mkdir -p "${RESULTS_DIR}"

echo "=================================================================="
echo " zooimprovement suite"
echo " SEEDS=${SEEDS}  N_TRIALS=${N_TRIALS}  OUTER=${OUTER_FOLDS}  INNER=${INNER_FOLDS}"
echo " N_JOBS=${N_JOBS}  QUICK=${QUICK:-no}  PYTHON=${PYTHON}"
echo " RESULTS_DIR=${RESULTS_DIR}"
echo " LOG_FILE=${LOG_FILE}"
echo " Started: $(date -Iseconds)"
echo "=================================================================="

# 0. Run the unit tests
echo
echo "--- 0/10  tests/test_common.py ---"
"${PYTHON}" -m pytest "${SCRIPT_DIR}/tests/test_common.py" -v -o addopts="" \
    2>&1 | tee -a "${LOG_FILE}"

# 1..10. Run the experiments
for n in 01 02 03 04 05 06 07 08 09 10; do
    script="${SCRIPT_DIR}/exp${n}_$(ls "${SCRIPT_DIR}" | grep -E "^exp${n}_" | sed "s/^exp${n}_//; s/\.py$//").py"
    echo
    echo "--- ${n}/10  ${script} ---"
    "${PYTHON}" "${script}" \
        --seeds "${SEEDS}" \
        --n-trials "${N_TRIALS}" \
        --outer-folds "${OUTER_FOLDS}" \
        --inner-folds "${INNER_FOLDS}" \
        --n-jobs "${N_JOBS}" \
        ${QUICK_FLAG} \
        2>&1 | tee -a "${LOG_FILE}"
done

echo
echo "=================================================================="
echo " Finished: $(date -Iseconds)"
echo " See ${LOG_FILE} for full output."
echo " Per-experiment artefacts: ${RESULTS_DIR}/exp*"
echo "=================================================================="
