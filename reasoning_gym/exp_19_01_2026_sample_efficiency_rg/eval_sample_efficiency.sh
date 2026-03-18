#!/bin/bash

# Evaluate sample-efficiency runs across 5 environments and multiple step counts.

set -u

BASE_DIR="/home/saagashe/CO-Agents"
TRAINING_DIR="${BASE_DIR}/training"
EVALUATIONS_DIR="${TRAINING_DIR}/evaluations"
EXP_DIR="${TRAINING_DIR}/exp_19_01_205_sample_efficiency_rg"
CHECKPOINT_ROOT="/data2/saaket/checkpoints/rg-grpo-sample-efficiency"
EVAL_OUTPUT_ROOT="${EXP_DIR}/eval_outputs"

ENVIRONMENTS=("puzzle24")
TRAINING_STEPS=(100 300 500)

declare -A ENV_EVAL_CONFIGS
ENV_EVAL_CONFIGS["arc_1d"]="arc1d_eval.yaml"
ENV_EVAL_CONFIGS["word_sorting"]="word_sorting_eval.yaml"
ENV_EVAL_CONFIGS["puzzle24"]="puzzle24_eval.yaml"
ENV_EVAL_CONFIGS["spell_backward"]="spell_backward_eval.yaml"
ENV_EVAL_CONFIGS["manipulate_matrix"]="manipulate_matrix_eval.yaml"

cd "${BASE_DIR}"
source .venv/bin/activate

cd "${TRAINING_DIR}"

mkdir -p "${EVAL_OUTPUT_ROOT}"

echo "=========================================="
echo "Evaluating sample-efficiency runs"
echo "Environments: ${ENVIRONMENTS[*]}"
echo "Steps: ${TRAINING_STEPS[*]}"
echo "=========================================="
echo ""

run_eval() {
    local env_name="$1"
    local steps="$2"
    local gpu_id="$3"
    local eval_config="${ENV_EVAL_CONFIGS[$env_name]}"

    local experiment_name="${env_name}_qwen_3b_steps_${steps}"
    local checkpoint_dir="${CHECKPOINT_ROOT}/${experiment_name}"
    local fsdp_checkpoint="${checkpoint_dir}/global_step_${steps}/actor"
    local base_model_path="Qwen/Qwen2.5-3B"
    local model_output_dir="${checkpoint_dir}/hf_eval_${steps}"
    local log_file="${EVAL_OUTPUT_ROOT}/${env_name}_steps_${steps}.log"

    echo "=========================================="
    echo "Evaluating ${env_name} at ${steps} steps on GPU ${gpu_id}"
    echo "Checkpoint: ${fsdp_checkpoint}"
    echo "Log: ${log_file}"
    echo "=========================================="

    set +e
    echo "Converting FSDP checkpoint to HuggingFace format..."
    python3 utils/load_fsdp_to_hf.py "${fsdp_checkpoint}" "${base_model_path}" "${model_output_dir}"
    if [ $? -ne 0 ]; then
        echo "Failed to convert checkpoint for ${env_name} at ${steps} steps, skipping evaluation..."
        set -e
        return
    fi
    set -e

    echo "Running evaluation..."
    local eval_config_path="${EVALUATIONS_DIR}/intra-generalisation/${eval_config}"
    local tmp_eval_config
    tmp_eval_config="$(mktemp)"
    cp "${eval_config_path}" "${tmp_eval_config}"
    sed -i.bak "s|^model_path:.*|model_path: ${model_output_dir}|" "${tmp_eval_config}"
    CUDA_VISIBLE_DEVICES="${gpu_id}" python3 "${EVALUATIONS_DIR}/evaluate_model.py" \
        --config "${tmp_eval_config}" | tee "${log_file}"
    local eval_exit_code=${PIPESTATUS[0]}
    rm -f "${tmp_eval_config}" "${tmp_eval_config}.bak"

    echo "Cleaning up HuggingFace model directory..."
    if [ -d "${model_output_dir}" ]; then
        rm -rf "${model_output_dir}"
        echo "Deleted ${model_output_dir}"
    fi

    if [ ${eval_exit_code} -ne 0 ]; then
        echo "Evaluation failed for ${env_name} at ${steps} steps"
    else
        echo "Evaluation completed for ${env_name} at ${steps} steps"
    fi

    echo ""
}

declare -A GPU_JOBS
for STEPS in "${TRAINING_STEPS[@]}"; do
    for idx in "${!ENVIRONMENTS[@]}"; do
        E="${ENVIRONMENTS[$idx]}"
        GPU_ID=$((idx % 4))
        GPU_JOBS["${GPU_ID}"]+="${E},${STEPS} "
    done
done

pids=()
for GPU_ID in 0 1 2 3; do
    (
        for job in ${GPU_JOBS[${GPU_ID}]}; do
            env_name="${job%,*}"
            steps="${job#*,}"
            run_eval "${env_name}" "${steps}" "${GPU_ID}"
        done
    ) &
    pids+=($!)
done

for pid in "${pids[@]}"; do
    wait "${pid}"
done

echo "All sample-efficiency evaluations completed!"
