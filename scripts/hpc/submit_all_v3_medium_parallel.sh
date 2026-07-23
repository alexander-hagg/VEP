#!/bin/bash
# =============================================================================
# submit_all_v3_medium_parallel.sh — Submit 180 v3 HPC jobs for medium parallelism
# =============================================================================
#
# Submits 180 fine-grained jobs:
#   -  60 ablation jobs (3 PDBs × 10 models × 2 seed-groups)
#   - 120 species-transfer jobs (3 PDBs × 4 encodings × 10 models)
#
# Ablation splits 50 seeds into two groups of 25 (seeds 1–25 and 26–50).
# Species transfer uses all 50 seeds per job.
#
# All jobs have zero dependencies and run in parallel.
# Wall time: 24h per job.
#
# Usage:
#   bash scripts/hpc/submit_all_v3_medium_parallel.sh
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

ABLATION_SCRIPT="scripts/hpc/hpc_ablation_v3_model_seeds.sh"
SPECIES_SCRIPT="scripts/hpc/hpc_species_transfer_v3_model_encoding.sh"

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

# Split into two groups of 25.
GROUP1_SEEDS="${SEEDS_ARRAY[@]:0:25}"
GROUP2_SEEDS="${SEEDS_ARRAY[@]:25:25}"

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
echo "v3 HPC medium-parallel campaign — 180 jobs"
echo "=========================================="
echo "PDBs:           ${PDBS[*]}"
echo "Ablation:       ${#ALL_MODELS[@]} models × ${#PDBS[@]} PDBs × 2 seed-groups = $(( ${#ALL_MODELS[@]} * ${#PDBS[@]} * 2 )) jobs"
echo "Species-trans:  ${#ALL_ENCODINGS[@]} encodings × ${#ALL_MODELS[@]} models × ${#PDBS[@]} PDBs = $(( ${#ALL_ENCODINGS[@]} * ${#ALL_MODELS[@]} * ${#PDBS[@]} )) jobs"
echo "Total:          $(( ((${#ALL_MODELS[@]} * 2) + (${#ALL_ENCODINGS[@]} * ${#ALL_MODELS[@]})) * ${#PDBS[@]} )) jobs"
echo "Seeds:          ${V3_SEEDS}"
echo "Group 1 seeds:  ${GROUP1_SEEDS}"
echo "Group 2 seeds:  ${GROUP2_SEEDS}"
echo "Imbalance:      ${V3_IMBALANCE}"
echo "Save models:    ${V3_SAVE_MODELS}"
echo "Start:          $(date)"
echo "=========================================="
echo ""

# ---- Save seed report -------------------------------------------------------
SEED_REPORT_DIR="results/zooimprovement_hpc_v3/seed_reports"
mkdir -p "${SEED_REPORT_DIR}"
SEED_REPORT_FILE="${SEED_REPORT_DIR}/seeds_medium_parallel_$(date +%Y%m%d_%H%M%S).csv"
echo "experiment,pdb,model_or_encoding,seed_group,seeds,timestamp" > "${SEED_REPORT_FILE}"

# Ablation seed entries
for pdb in "${PDBS[@]}"; do
    for model in "${ALL_MODELS[@]}"; do
        echo "ablation,${pdb},${model},1_25,\"${GROUP1_SEEDS}\",$(date -Iseconds)" >> "${SEED_REPORT_FILE}"
        echo "ablation,${pdb},${model},26_50,\"${GROUP2_SEEDS}\",$(date -Iseconds)" >> "${SEED_REPORT_FILE}"
    done
done

# Species-transfer seed entries
for pdb in "${PDBS[@]}"; do
    for encoding in "${ALL_ENCODINGS[@]}"; do
        for model in "${ALL_MODELS[@]}"; do
            echo "species_transfer,${pdb},${encoding}_${model},all,\"${V3_SEEDS}\",$(date -Iseconds)" >> "${SEED_REPORT_FILE}"
        done
    done
done
echo "Seed report saved to: ${SEED_REPORT_FILE}"

# ---- Track job IDs ----------------------------------------------------------
# Each entry: "JOB_NUMBER | PDB | TYPE | MODEL_OR_ENCODING | JOB_ID"
declare -a JOB_ENTRIES=()
JOB_COUNTER=0

# =============================================================================
# Group 1: Ablation — per-(model, seed-group) (3 PDBs × 10 models × 2 groups = 60 jobs)
# =============================================================================
echo "=== Group 1: Ablation — per-(model, seed-group) (60 jobs) ==="
for pdb in "${PDBS[@]}"; do
    for model in "${ALL_MODELS[@]}"; do
        # ---- Seed group 1: seeds 1-25 ---------------------------------------
        JOB_COUNTER=$((JOB_COUNTER + 1))
        tag="v3_hpc_ablation_featuregroup"
        echo "  [$JOB_COUNTER] PDB=${pdb}  model=${model}  seeds=1-25"
        job_id=$(sbatch \
            --export=PDB_ID="${pdb}",MODEL="${model}",V3_TAG="${tag}",V3_SEEDS="${GROUP1_SEEDS}",V3_SEED_START=1,V3_SEED_END=25,V3_IMBALANCE="${V3_IMBALANCE}",V3_SAVE_MODELS="${V3_SAVE_MODELS}" \
            "${ABLATION_SCRIPT}" | awk '{print $NF}')
        echo "          -> Job ID: ${job_id}"
        JOB_ENTRIES+=("${JOB_COUNTER} | ${pdb} | ablation | ${model} (seeds1-25) | ${job_id}")

        # ---- Seed group 2: seeds 26-50 --------------------------------------
        JOB_COUNTER=$((JOB_COUNTER + 1))
        echo "  [$JOB_COUNTER] PDB=${pdb}  model=${model}  seeds=26-50"
        job_id=$(sbatch \
            --export=PDB_ID="${pdb}",MODEL="${model}",V3_TAG="${tag}",V3_SEEDS="${GROUP2_SEEDS}",V3_SEED_START=26,V3_SEED_END=50,V3_IMBALANCE="${V3_IMBALANCE}",V3_SAVE_MODELS="${V3_SAVE_MODELS}" \
            "${ABLATION_SCRIPT}" | awk '{print $NF}')
        echo "          -> Job ID: ${job_id}"
        JOB_ENTRIES+=("${JOB_COUNTER} | ${pdb} | ablation | ${model} (seeds26-50) | ${job_id}")
    done
done
echo ""

# =============================================================================
# Group 2: Species-transfer — per-(model, encoding) (3 PDBs × 4 encodings × 10 models = 120 jobs)
# =============================================================================
echo "=== Group 2: Species-transfer — per-(model, encoding) (120 jobs) ==="
for pdb in "${PDBS[@]}"; do
    for encoding in "${ALL_ENCODINGS[@]}"; do
        for model in "${ALL_MODELS[@]}"; do
            JOB_COUNTER=$((JOB_COUNTER + 1))
            tag="v3_hpc_species_ssp_${encoding}"
            echo "  [$JOB_COUNTER] PDB=${pdb}  encoding=${encoding}  model=${model}"
            job_id=$(sbatch \
                --export=PDB_ID="${pdb}",ENCODING="${encoding}",MODEL="${model}",V3_TAG="${tag}",V3_SEEDS="${V3_SEEDS}",V3_IMBALANCE="${V3_IMBALANCE}",V3_SAVE_MODELS="${V3_SAVE_MODELS}" \
                "${SPECIES_SCRIPT}" | awk '{print $NF}')
            echo "          -> Job ID: ${job_id}"
            JOB_ENTRIES+=("${JOB_COUNTER} | ${pdb} | species | ${encoding}_${model} | ${job_id}")
        done
    done
done
echo ""

# =============================================================================
# Summary
# =============================================================================
echo "=========================================="
echo "All ${JOB_COUNTER} jobs submitted successfully."
echo "=========================================="
echo ""
printf "%-6s | %-12s | %-10s | %-30s | %s\n" "Job #" "PDB" "Type" "Model/Encoding" "Job ID"
printf "%-6s-+-%-12s-+-%-10s-+-%-30s-+-%s\n" "------" "------------" "----------" "------------------------------" "------"
for entry in "${JOB_ENTRIES[@]}"; do
    IFS='|' read -r num pdb type model_or_enc jid <<< "$entry"
    num=$(echo "$num" | xargs)
    pdb=$(echo "$pdb" | xargs)
    type=$(echo "$type" | xargs)
    model_or_enc=$(echo "$model_or_enc" | xargs)
    jid=$(echo "$jid" | xargs)
    printf "%-6s | %-12s | %-10s | %-30s | %s\n" "$num" "$pdb" "$type" "$model_or_enc" "$jid"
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
echo "  results/zooimprovement_hpc_v3/ablation/{PDB_ID}/v3_hpc_ablation_featuregroup_{model}_seeds{start}_{end}/"
echo "  results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/v3_hpc_species_ssp_{encoding}_{model}/"
echo ""
echo "End: $(date)"