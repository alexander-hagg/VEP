#!/bin/bash
# =============================================================================
# submit_all_v3_max_parallel.sh — Submit all v3 HPC jobs for maximum parallelism
# =============================================================================
#
# Submits 42 fine-grained jobs:
#   - 30 ablation jobs (3 PDBs × 10 models)
#   - 12 species-transfer jobs (3 PDBs × 4 encodings)
#
# All jobs have zero dependencies and run in parallel.
# Total wall-clock: ~2h if cluster has enough cores (2688).
#
# Usage:
#   bash scripts/hpc/submit_all_v3_max_parallel.sh
#
# Optional env vars (defaults shown):
#   V3_SEEDS       = "42 43 44 45 46 123 456 789 1011 2024"   # 10 seeds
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

ABLATION_SCRIPT="scripts/hpc/hpc_ablation_v3_model.sh"
SPECIES_SCRIPT="scripts/hpc/hpc_species_transfer_v3_encoding.sh"

ALL_MODELS=(
    logistic_regression
    svm_rbf
    svm_linear
    random_forest
    lightgbm
    knn
    mlp
    gaussian_nb
    xgboost
    catboost
)

ALL_ENCODINGS=(
    ordinal
    onehot
    fullseq
    combined
)

# ---- Random seed generation --------------------------------------------------
# If no seeds provided, generate random seeds.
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

# ---- Validate V3_SAVE_MODELS -------------------------------------------------
if [[ "${V3_SAVE_MODELS}" != "true" && "${V3_SAVE_MODELS}" != "false" ]]; then
    echo "ERROR: V3_SAVE_MODELS must be 'true' or 'false'; got '${V3_SAVE_MODELS}'" >&2
    exit 1
fi

# ---- Validate scripts exist -------------------------------------------------
for script in "${ABLATION_SCRIPT}" "${SPECIES_SCRIPT}"; do
    if [ ! -f "${script}" ]; then
        echo "ERROR: Script not found: ${script}" >&2
        exit 1
    fi
done

# ---- Header -----------------------------------------------------------------
echo "=========================================="
echo "v3 HPC max-parallel campaign — 42 jobs"
echo "=========================================="
echo "PDBs:           ${PDBS[*]}"
echo "Ablation:       ${#ALL_MODELS[@]} models × ${#PDBS[@]} PDBs = $(( ${#ALL_MODELS[@]} * ${#PDBS[@]} )) jobs"
echo "Species-trans:  ${#ALL_ENCODINGS[@]} encodings × ${#PDBS[@]} PDBs = $(( ${#ALL_ENCODINGS[@]} * ${#PDBS[@]} )) jobs"
echo "Total:          $(( (${#ALL_MODELS[@]} + ${#ALL_ENCODINGS[@]}) * ${#PDBS[@]} )) jobs"
echo "Seeds:          ${V3_SEEDS}"
echo "Imbalance:      ${V3_IMBALANCE}"
echo "Save models:    ${V3_SAVE_MODELS}"
echo "Start:          $(date)"
echo "=========================================="
echo ""

# ---- Save seed report -------------------------------------------------------
SEED_REPORT_DIR="results/zooimprovement_hpc_v3/seed_reports"
mkdir -p "${SEED_REPORT_DIR}"
SEED_REPORT_FILE="${SEED_REPORT_DIR}/seeds_max_parallel_$(date +%Y%m%d_%H%M%S).csv"
echo "experiment,pdb,model_or_encoding,seeds,timestamp" > "${SEED_REPORT_FILE}"
for pdb in "${PDBS[@]}"; do
    for model in "${ALL_MODELS[@]}"; do
        echo "ablation,${pdb},${model},\"${V3_SEEDS}\",$(date -Iseconds)" >> "${SEED_REPORT_FILE}"
    done
    for encoding in "${ALL_ENCODINGS[@]}"; do
        echo "species_transfer,${pdb},${encoding},\"${V3_SEEDS}\",$(date -Iseconds)" >> "${SEED_REPORT_FILE}"
    done
done
echo "Seed report saved to: ${SEED_REPORT_FILE}"

# ---- Track job IDs ----------------------------------------------------------
# Each entry: "JOB_NUMBER | PDB | TYPE | MODEL_OR_ENCODING | JOB_ID"
declare -a JOB_ENTRIES=()
JOB_COUNTER=0

# ---- Group 1: Ablation (3 PDBs × 10 models = 30 jobs) ----------------------
echo "=== Group 1: Ablation — per-model (30 jobs) ==="
for pdb in "${PDBS[@]}"; do
    for model in "${ALL_MODELS[@]}"; do
        JOB_COUNTER=$((JOB_COUNTER + 1))
        tag="v3_hpc_ablation_featuregroup_${model}"
        echo "  [$JOB_COUNTER] PDB=${pdb}  model=${model}"
        job_id=$(sbatch \
            --export=PDB_ID="${pdb}",MODEL="${model}",V3_TAG="${tag}",V3_SEEDS="${V3_SEEDS}",V3_IMBALANCE="${V3_IMBALANCE}",V3_SAVE_MODELS="${V3_SAVE_MODELS}" \
            "${ABLATION_SCRIPT}" | awk '{print $NF}')
        echo "          -> Job ID: ${job_id}"
        JOB_ENTRIES+=("${JOB_COUNTER} | ${pdb} | ablation | ${model} | ${job_id}")
    done
done
echo ""

# ---- Group 2: Species-transfer (3 PDBs × 4 encodings = 12 jobs) ------------
echo "=== Group 2: Species-transfer — per-encoding (12 jobs) ==="
for pdb in "${PDBS[@]}"; do
    for encoding in "${ALL_ENCODINGS[@]}"; do
        JOB_COUNTER=$((JOB_COUNTER + 1))
        tag="v3_hpc_species_ssp_${encoding}"
        echo "  [$JOB_COUNTER] PDB=${pdb}  encoding=${encoding}"
        job_id=$(sbatch \
            --export=PDB_ID="${pdb}",ENCODING="${encoding}",V3_TAG="${tag}",V3_SEEDS="${V3_SEEDS}",V3_IMBALANCE="${V3_IMBALANCE}",V3_SAVE_MODELS="${V3_SAVE_MODELS}" \
            "${SPECIES_SCRIPT}" | awk '{print $NF}')
        echo "          -> Job ID: ${job_id}"
        JOB_ENTRIES+=("${JOB_COUNTER} | ${pdb} | species | ${encoding} | ${job_id}")
    done
done
echo ""

# ---- Summary ----------------------------------------------------------------
echo "=========================================="
echo "All ${JOB_COUNTER} jobs submitted successfully."
echo "=========================================="
echo ""
printf "%-6s | %-12s | %-10s | %-22s | %s\n" "Job #" "PDB" "Type" "Model/Encoding" "Job ID"
printf "%-6s-+-%-12s-+-%-10s-+-%-22s-+-%s\n" "------" "------------" "----------" "----------------------" "------"
for entry in "${JOB_ENTRIES[@]}"; do
    IFS='|' read -r num pdb type model_or_enc jid <<< "$entry"
    # Trim whitespace
    num=$(echo "$num" | xargs)
    pdb=$(echo "$pdb" | xargs)
    type=$(echo "$type" | xargs)
    model_or_enc=$(echo "$model_or_enc" | xargs)
    jid=$(echo "$jid" | xargs)
    printf "%-6s | %-12s | %-10s | %-22s | %s\n" "$num" "$pdb" "$type" "$model_or_enc" "$jid"
done
echo ""
echo "Monitor with: squeue -u \$USER"
echo ""
# Build the scancel command with all job IDs
SCANCEL_CMD="scancel"
for entry in "${JOB_ENTRIES[@]}"; do
    jid=$(echo "$entry" | awk -F'|' '{print $5}' | xargs)
    SCANCEL_CMD+=" ${jid}"
done
echo "Cancel all with: ${SCANCEL_CMD}"
echo ""
echo "Outputs will land in:"
echo "  results/zooimprovement_hpc_v3/ablation/{PDB_ID}/v3_hpc_ablation_featuregroup_{model}/"
echo "  results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/v3_hpc_species_ssp_{encoding}/"
echo ""
echo "End: $(date)"