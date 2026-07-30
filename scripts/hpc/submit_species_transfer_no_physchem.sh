#!/bin/bash
# =============================================================================
# submit_species_transfer_no_physchem.sh — Submit no-physicochem HPC jobs
# =============================================================================
#
# Submits 5 fine-grained jobs (1 PDB × 5 seed-groups) for the
# species-transfer experiment without physicochemical features.
#
# 50 seeds are generated (or read from V3_SEEDS) and split into 5 groups
# of 10 for 5× parallelism per PDB.
#
# Usage:
#   bash scripts/hpc/submit_species_transfer_no_physchem.sh
#
# Optional env vars (defaults shown):
#   V3_SEEDS       = (50 random seeds generated if empty)
#   V3_IMBALANCE   = cost_sensitive
#   V3_SAVE_MODELS = true
#
# =============================================================================

set -euo pipefail

# ---- Defaults ---------------------------------------------------------------
V3_SEEDS=${V3_SEEDS:-""}
V3_IMBALANCE=${V3_IMBALANCE:-cost_sensitive}
V3_SAVE_MODELS=${V3_SAVE_MODELS:-true}

# ---- Configuration ----------------------------------------------------------
PDBS=("6BQN" "6WTH" "6WTH_6BQN")
SCRIPT="scripts/hpc/hpc_species_transfer_no_physchem.sh"
TAG="v3_hpc_no_physchem"

# Seed groups: 5 groups of 10 seeds each.
SEED_GROUPS=(
    "1:10"
    "11:20"
    "21:30"
    "31:40"
    "41:50"
)

# ---- Random seed generation --------------------------------------------------
if [[ -z "${V3_SEEDS}" ]]; then
    RANDOM_SEEDS=""
    for i in $(seq 1 50); do
        RANDOM_SEED=$(( RANDOM % 100000 + 1 ))
        if [[ -z "${RANDOM_SEEDS}" ]]; then
            RANDOM_SEEDS="${RANDOM_SEED}"
        else
            RANDOM_SEEDS="${RANDOM_SEEDS} ${RANDOM_SEED}"
        fi
    done
    V3_SEEDS="${RANDOM_SEEDS}"
fi

# Convert space-separated seeds into a bash array for splitting.
IFS=' ' read -ra SEEDS_ARRAY <<< "${V3_SEEDS}"

# Models expected in the results CSV.
EXPECTED_MODELS=("logistic_regression" "svm_rbf" "svm_linear" "random_forest" "lightgbm" "knn" "mlp" "gaussian_nb" "xgboost" "catboost")

# ---- Helper: check if a job is already complete -----------------------------
_is_complete() {
    local results_csv="$1"
    if [[ ! -f "${results_csv}" ]]; then
        return 1  # not found → incomplete
    fi
    # File exists — verify it contains data for all expected models.
    # Count unique models in the CSV; if fewer than expected, re-run.
    local n_models
    n_models=$(cut -d',' -f1 "${results_csv}" | grep -v "^model$" | sort -u | wc -l)
    if [[ "${n_models}" -lt "${#EXPECTED_MODELS[@]}" ]]; then
        echo "  [RE-RUN] ${results_csv} has only ${n_models}/${#EXPECTED_MODELS[@]} models — re-running"
        return 1  # incomplete → re-run
    fi
    return 0  # exists with all models → complete
}

# ---- Validate script exists -------------------------------------------------
if [ ! -f "${SCRIPT}" ]; then
    echo "ERROR: Script not found: ${SCRIPT}" >&2
    exit 1
fi

# ---- Validate V3_SAVE_MODELS ------------------------------------------------
if [[ "${V3_SAVE_MODELS}" != "true" && "${V3_SAVE_MODELS}" != "false" ]]; then
    echo "ERROR: V3_SAVE_MODELS must be 'true' or 'false'; got '${V3_SAVE_MODELS}'" >&2
    exit 1
fi

# ---- Compute job counts -----------------------------------------------------
N_SEED_GROUPS=${#SEED_GROUPS[@]}
N_TOTAL_JOBS=$(( ${#PDBS[@]} * N_SEED_GROUPS ))

# ---- Header -----------------------------------------------------------------
echo "=========================================="
echo "v3 No-Physicochem Species-Transfer Campaign"
echo "=========================================="
echo "PDBs:           ${PDBS[*]}"
echo "Jobs:           ${N_TOTAL_JOBS} (${#PDBS[@]} PDBs × ${N_SEED_GROUPS} seed-groups)"
echo "Models:         ${EXPECTED_MODELS[*]}"
echo "Encoding:       combined (physicochemical features dropped)"
echo "Seeds:          ${V3_SEEDS}"
echo "Seed groups:    ${SEED_GROUPS[*]}"
echo "Imbalance:      ${V3_IMBALANCE}"
echo "Save models:    ${V3_SAVE_MODELS}"
echo "Tag:            ${TAG}"
echo "Start:          $(date)"
echo "=========================================="
echo ""

# ---- Save seed report -------------------------------------------------------
SEED_REPORT_DIR="results/zooimprovement_hpc_v3/seed_reports"
mkdir -p "${SEED_REPORT_DIR}"
SEED_REPORT_FILE="${SEED_REPORT_DIR}/seeds_no_physchem_$(date +%Y%m%d_%H%M%S).csv"
echo "experiment,pdb,seed_group,seeds,timestamp" > "${SEED_REPORT_FILE}"
for pdb in "${PDBS[@]}"; do
    for sg in "${SEED_GROUPS[@]}"; do
        IFS=':' read -r sg_start sg_end <<< "${sg}"
        sg_label="${sg_start}_${sg_end}"
        sg_seeds="${SEEDS_ARRAY[@]:$((sg_start - 1)):10}"
        echo "no_physchem,${pdb},${sg_label},\"${sg_seeds}\",$(date -Iseconds)" >> "${SEED_REPORT_FILE}"
    done
done
echo "Seed report saved to: ${SEED_REPORT_FILE}"
echo ""

# ---- Track job IDs ----------------------------------------------------------
declare -a JOB_ENTRIES=()
JOB_COUNTER=0
N_SKIPPED=0

# ---- Submit jobs ------------------------------------------------------------
echo "=== Submitting no-physicochem species-transfer jobs ==="
for pdb in "${PDBS[@]}"; do
    for sg in "${SEED_GROUPS[@]}"; do
        IFS=':' read -r sg_start sg_end <<< "${sg}"
        sg_label="${sg_start}_${sg_end}"
        sg_seeds="${SEEDS_ARRAY[@]:$((sg_start - 1)):10}"

        sg_tag="${TAG}_seeds${sg_label}"
        out_dir="results/zooimprovement_hpc_v3/species_transfer/${pdb}/${sg_tag}"
        results_csv="${out_dir}/results.csv"

        # ---- Completion check ----
        if _is_complete "${results_csv}"; then
            echo "  [SKIP] PDB=${pdb}  seeds=${sg_label}  (${results_csv} exists)"
            N_SKIPPED=$((N_SKIPPED + 1))
            continue
        fi

        # ---- Submit ----
        JOB_COUNTER=$((JOB_COUNTER + 1))
        echo "  [$JOB_COUNTER] PDB=${pdb}  seeds=${sg_label}  tag=${sg_tag}"
        job_id=$(sbatch \
            --export=PDB_ID="${pdb}",V3_TAG="${sg_tag}",V3_SEEDS="${sg_seeds}",V3_IMBALANCE="${V3_IMBALANCE}",V3_SAVE_MODELS="${V3_SAVE_MODELS}" \
            "${SCRIPT}" | awk '{print $NF}')
        echo "          -> Job ID: ${job_id}"
        JOB_ENTRIES+=("${JOB_COUNTER} | ${pdb} | seeds${sg_label} | ${job_id}")
    done
done
echo ""

# ---- Summary ----------------------------------------------------------------
echo "=========================================="
if [ "${N_SKIPPED}" -gt 0 ]; then
    echo "Jobs submitted: ${JOB_COUNTER}  (${N_SKIPPED} skipped — results already exist)"
else
    echo "All ${JOB_COUNTER} jobs submitted successfully."
fi
echo "=========================================="
echo ""
printf "%-6s | %-12s | %-30s | %s\n" "Job #" "PDB" "Seed Group" "Job ID"
printf "%-6s-+-%-12s-+-%-30s-+-%s\n" "------" "------------" "------------------------------" "------"
for entry in "${JOB_ENTRIES[@]}"; do
    IFS='|' read -r num pdb sg jid <<< "$entry"
    num=$(echo "$num" | xargs)
    pdb=$(echo "$pdb" | xargs)
    sg=$(echo "$sg" | xargs)
    jid=$(echo "$jid" | xargs)
    printf "%-6s | %-12s | %-30s | %s\n" "$num" "$pdb" "$sg" "$jid"
done
echo ""
echo "Monitor with: squeue -u \$USER"
echo ""
# Build the scancel command
SCANCEL_CMD="scancel"
for entry in "${JOB_ENTRIES[@]}"; do
    jid=$(echo "$entry" | awk -F'|' '{print $4}' | xargs)
    SCANCEL_CMD+=" ${jid}"
done
echo "Cancel all with: ${SCANCEL_CMD}"
echo ""
echo "Outputs will land in:"
echo "  results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/v3_hpc_no_physchem_seeds{start}_{end}/"
echo ""
echo "Resume-friendly: re-run the same submit command to skip completed jobs."
echo ""
echo "End: $(date)"