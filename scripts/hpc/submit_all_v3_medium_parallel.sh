#!/bin/bash
# =============================================================================
# submit_all_v3_medium_parallel.sh — Submit 750 v3 HPC jobs for max parallelism
# =============================================================================
#
# Submits 750 fine-grained jobs:
#   - 150 ablation jobs (3 PDBs × 10 models × 5 seed-groups)
#   - 600 species-transfer jobs (3 PDBs × 4 encodings × 10 models × 5 seed-groups)
#
# All jobs split 50 seeds into 5 groups of 10 for 5× parallelism.
# MLP and Random Forest use --n-trials 100 (instead of 250) for 2.5× more speedup.
# Skips jobs where results.csv already exists (resume-friendly).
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
SPECIES_SCRIPT="scripts/hpc/hpc_species_transfer_v3_model_encoding_seeds.sh"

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

# Models that need reduced HP trials (too slow at 250).
SLOW_MODELS=("mlp" "random_forest")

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

# ---- Helper: check if a model is in the slow list ---------------------------
_is_slow_model() {
    local model="$1"
    for sm in "${SLOW_MODELS[@]}"; do
        if [[ "${model}" == "${sm}" ]]; then
            return 0
        fi
    done
    return 1
}

# ---- Helper: check if a job is already complete -----------------------------
_is_complete() {
    local results_csv="$1"
    if [[ -f "${results_csv}" ]]; then
        return 0  # exists → complete
    fi
    return 1  # not found → incomplete
}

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

# ---- Compute job counts -----------------------------------------------------
N_SEED_GROUPS=${#SEED_GROUPS[@]}
N_ABLATION_JOBS=$(( ${#ALL_MODELS[@]} * ${#PDBS[@]} * N_SEED_GROUPS ))
N_SPECIES_JOBS=$(( ${#ALL_ENCODINGS[@]} * ${#ALL_MODELS[@]} * ${#PDBS[@]} * N_SEED_GROUPS ))
N_TOTAL_JOBS=$(( N_ABLATION_JOBS + N_SPECIES_JOBS ))

# ---- Header -----------------------------------------------------------------
echo "=========================================="
echo "v3 HPC max-parallel campaign — ${N_TOTAL_JOBS} jobs"
echo "=========================================="
echo "PDBs:           ${PDBS[*]}"
echo "Ablation:       ${#ALL_MODELS[@]} models × ${#PDBS[@]} PDBs × ${N_SEED_GROUPS} seed-groups = ${N_ABLATION_JOBS} jobs"
echo "Species-trans:  ${#ALL_ENCODINGS[@]} encodings × ${#ALL_MODELS[@]} models × ${#PDBS[@]} PDBs × ${N_SEED_GROUPS} seed-groups = ${N_SPECIES_JOBS} jobs"
echo "Total:          ${N_TOTAL_JOBS} jobs"
echo "Seeds:          ${V3_SEEDS}"
echo "Seed groups:    ${SEED_GROUPS[*]}"
echo "Slow models:    ${SLOW_MODELS[*]} (n_trials=100)"
echo "Other models:   n_trials=250"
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

for pdb in "${PDBS[@]}"; do
    for model in "${ALL_MODELS[@]}"; do
        for sg in "${SEED_GROUPS[@]}"; do
            IFS=':' read -r sg_start sg_end <<< "${sg}"
            sg_label="${sg_start}_${sg_end}"
            sg_seeds="${SEEDS_ARRAY[@]:$((sg_start - 1)):10}"
            echo "ablation,${pdb},${model},${sg_label},\"${sg_seeds}\",$(date -Iseconds)" >> "${SEED_REPORT_FILE}"
        done
    done
    for encoding in "${ALL_ENCODINGS[@]}"; do
        for model in "${ALL_MODELS[@]}"; do
            for sg in "${SEED_GROUPS[@]}"; do
                IFS=':' read -r sg_start sg_end <<< "${sg}"
                sg_label="${sg_start}_${sg_end}"
                sg_seeds="${SEEDS_ARRAY[@]:$((sg_start - 1)):10}"
                echo "species_transfer,${pdb},${encoding}_${model},${sg_label},\"${sg_seeds}\",$(date -Iseconds)" >> "${SEED_REPORT_FILE}"
            done
        done
    done
done
echo "Seed report saved to: ${SEED_REPORT_FILE}"

# ---- Track job IDs ----------------------------------------------------------
declare -a JOB_ENTRIES=()
JOB_COUNTER=0
N_SKIPPED=0

# =============================================================================
# Group 1: Ablation — per-(model, seed-group) (150 jobs)
# =============================================================================
echo "=== Group 1: Ablation — per-(model, seed-group) (${N_ABLATION_JOBS} jobs) ==="
for pdb in "${PDBS[@]}"; do
    for model in "${ALL_MODELS[@]}"; do
        # Determine n_trials for this model
        if _is_slow_model "${model}"; then
            n_trials=100
        else
            n_trials=250
        fi

        for sg in "${SEED_GROUPS[@]}"; do
            IFS=':' read -r sg_start sg_end <<< "${sg}"
            sg_label="${sg_start}_${sg_end}"
            sg_seeds="${SEEDS_ARRAY[@]:$((sg_start - 1)):10}"

            tag="v3_hpc_ablation_featuregroup"
            out_dir="results/zooimprovement_hpc_v3/ablation/${pdb}/${tag}_${model}_seeds${sg_label}"
            results_csv="${out_dir}/results.csv"

            # ---- Completion check ----
            if _is_complete "${results_csv}"; then
                echo "  [SKIP] PDB=${pdb}  model=${model}  seeds=${sg_label}  (${results_csv} exists)"
                N_SKIPPED=$((N_SKIPPED + 1))
                continue
            fi

            # ---- Submit ----
            JOB_COUNTER=$((JOB_COUNTER + 1))
            echo "  [$JOB_COUNTER] PDB=${pdb}  model=${model}  seeds=${sg_label}  n_trials=${n_trials}"
            job_id=$(sbatch \
                --export=PDB_ID="${pdb}",MODEL="${model}",V3_TAG="${tag}",V3_SEEDS="${sg_seeds}",V3_SEED_START="${sg_start}",V3_SEED_END="${sg_end}",V3_N_TRIALS="${n_trials}",V3_IMBALANCE="${V3_IMBALANCE}",V3_SAVE_MODELS="${V3_SAVE_MODELS}" \
                "${ABLATION_SCRIPT}" | awk '{print $NF}')
            echo "          -> Job ID: ${job_id}"
            JOB_ENTRIES+=("${JOB_COUNTER} | ${pdb} | ablation | ${model} (seeds${sg_label}) | ${job_id}")
        done
    done
done
echo ""

# =============================================================================
# Group 2: Species-transfer — per-(model, encoding, seed-group) (600 jobs)
# =============================================================================
echo "=== Group 2: Species-transfer — per-(model, encoding, seed-group) (${N_SPECIES_JOBS} jobs) ==="
for pdb in "${PDBS[@]}"; do
    for encoding in "${ALL_ENCODINGS[@]}"; do
        for model in "${ALL_MODELS[@]}"; do
            # Determine n_trials for this model
            if _is_slow_model "${model}"; then
                n_trials=100
            else
                n_trials=250
            fi

            # ---- Completion check: also check old layout (no _seeds suffix) ----
            # Models completed with the original per-model script have
            # {tag}_{model}/results.csv (no _seeds suffix). If that exists,
            # skip ALL seed groups for this model.
            tag="v3_hpc_species_ssp_${encoding}"
            old_dir="results/zooimprovement_hpc_v3/species_transfer/${pdb}/${tag}_${model}"
            if _is_complete "${old_dir}/results.csv"; then
                echo "  [SKIP] PDB=${pdb}  encoding=${encoding}  model=${model}  (${old_dir}/results.csv exists — old layout)"
                N_SKIPPED=$((N_SKIPPED + 5))
                continue
            fi

            for sg in "${SEED_GROUPS[@]}"; do
                IFS=':' read -r sg_start sg_end <<< "${sg}"
                sg_label="${sg_start}_${sg_end}"
                sg_seeds="${SEEDS_ARRAY[@]:$((sg_start - 1)):10}"

                out_dir="results/zooimprovement_hpc_v3/species_transfer/${pdb}/${tag}_${model}_seeds${sg_label}"
                results_csv="${out_dir}/results.csv"

                # ---- Completion check (new layout) ----
                if _is_complete "${results_csv}"; then
                    echo "  [SKIP] PDB=${pdb}  encoding=${encoding}  model=${model}  seeds=${sg_label}  (${results_csv} exists)"
                    N_SKIPPED=$((N_SKIPPED + 1))
                    continue
                fi

                # ---- Submit ----
                JOB_COUNTER=$((JOB_COUNTER + 1))
                echo "  [$JOB_COUNTER] PDB=${pdb}  encoding=${encoding}  model=${model}  seeds=${sg_label}  n_trials=${n_trials}"
                job_id=$(sbatch \
                    --export=PDB_ID="${pdb}",ENCODING="${encoding}",MODEL="${model}",V3_TAG="${tag}",V3_SEEDS="${sg_seeds}",V3_SEED_START="${sg_start}",V3_SEED_END="${sg_end}",V3_N_TRIALS="${n_trials}",V3_IMBALANCE="${V3_IMBALANCE}",V3_SAVE_MODELS="${V3_SAVE_MODELS}" \
                    "${SPECIES_SCRIPT}" | awk '{print $NF}')
                echo "          -> Job ID: ${job_id}"
                JOB_ENTRIES+=("${JOB_COUNTER} | ${pdb} | species | ${encoding}_${model} (seeds${sg_label}) | ${job_id}")
            done
        done
    done
done
echo ""

# =============================================================================
# Summary
# =============================================================================
echo "=========================================="
echo "All ${JOB_COUNTER} jobs submitted successfully."
if [ "${N_SKIPPED}" -gt 0 ]; then
    echo "(${N_SKIPPED} jobs skipped — results already exist)"
fi
echo "=========================================="
echo ""
printf "%-6s | %-12s | %-10s | %-35s | %s\n" "Job #" "PDB" "Type" "Model/Encoding" "Job ID"
printf "%-6s-+-%-12s-+-%-10s-+-%-35s-+-%s\n" "------" "------------" "----------" "-----------------------------------" "------"
for entry in "${JOB_ENTRIES[@]}"; do
    IFS='|' read -r num pdb type model_or_enc jid <<< "$entry"
    num=$(echo "$num" | xargs)
    pdb=$(echo "$pdb" | xargs)
    type=$(echo "$type" | xargs)
    model_or_enc=$(echo "$model_or_enc" | xargs)
    jid=$(echo "$jid" | xargs)
    printf "%-6s | %-12s | %-10s | %-35s | %s\n" "$num" "$pdb" "$type" "$model_or_enc" "$jid"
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
echo "  results/zooimprovement_hpc_v3/species_transfer/{PDB_ID}/v3_hpc_species_ssp_{encoding}_{model}_seeds{start}_{end}/"
echo ""
echo "End: $(date)"