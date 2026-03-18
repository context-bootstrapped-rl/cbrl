#!/bin/bash

set -e

BASE_DIR="/home/saagashe/CO-Agents"
TRAINING_DIR="${BASE_DIR}/training"
EVALUATIONS_DIR="${TRAINING_DIR}/evaluations"
CHECKPOINT_BASE="/data2/saaket/checkpoints/rg-grpo-5env"

declare -A ENV_EVAL_CONFIGS
ENV_EVAL_CONFIGS["arc_1d"]="arc1d_eval.yaml"
ENV_EVAL_CONFIGS["word_sorting"]="word_sorting_eval.yaml"
ENV_EVAL_CONFIGS["puzzle_24"]="puzzle24_eval.yaml"
ENV_EVAL_CONFIGS["spell_backward"]="spell_backward_eval.yaml"
ENV_EVAL_CONFIGS["manipulate_matrix"]="manipulate_matrix_eval.yaml"

ENVIRONMENTS=("arc_1d" "word_sorting")
TOTAL_STEPS="${1:-500}"

cd "${BASE_DIR}"
source .venv/bin/activate

cd "${TRAINING_DIR}"

echo "Starting evaluation for 5 environments (step=${TOTAL_STEPS})..."
echo ""

for E in "${ENVIRONMENTS[@]}"; do
    echo "=========================================="
    echo "Evaluating environment: ${E}"
    echo "=========================================="

    EVAL_CONFIG="${ENV_EVAL_CONFIGS[$E]}"
    EXPERIMENT_NAME="${E}_qwen_3b"

    CHECKPOINT_DIR="${CHECKPOINT_BASE}/${EXPERIMENT_NAME}"
    FSDP_CHECKPOINT="${CHECKPOINT_DIR}/global_step_${TOTAL_STEPS}/actor"
    BASE_MODEL_PATH="Qwen/Qwen2.5-3B"
    MODEL_OUTPUT_DIR="${CHECKPOINT_BASE}/${EXPERIMENT_NAME}_hf"

    set +e
    echo "Converting FSDP checkpoint to HuggingFace format..."
    python3 utils/load_fsdp_to_hf.py "${FSDP_CHECKPOINT}" "${BASE_MODEL_PATH}" "${MODEL_OUTPUT_DIR}"
    if [ $? -ne 0 ]; then
        echo "Failed to convert checkpoint for ${E}, skipping evaluation..."
        set -e
        continue
    fi
    set -e

    echo "Running evaluation for ${E}..."
    cd "${EVALUATIONS_DIR}"

    EVAL_CONFIG_PATH="intra-generalisation/${EVAL_CONFIG}"

    sed -i.bak "s|^model_path:.*|model_path: ${MODEL_OUTPUT_DIR}|" "${EVAL_CONFIG_PATH}"

    python3 evaluate_model.py --config "${EVAL_CONFIG_PATH}" --base-model-mode
    EVAL_EXIT_CODE=$?

    mv "${EVAL_CONFIG_PATH}.bak" "${EVAL_CONFIG_PATH}"

    if [ ${EVAL_EXIT_CODE} -ne 0 ]; then
        echo "Evaluation failed for ${E}"
    else
        echo "Evaluation completed for ${E}"
    fi

    cd "${TRAINING_DIR}"

    echo "Cleaning up HuggingFace model directory..."
    if [ -d "${MODEL_OUTPUT_DIR}" ]; then
        rm -rf "${MODEL_OUTPUT_DIR}"
        echo "Deleted ${MODEL_OUTPUT_DIR}"
    fi

    echo "Completed ${E}"
    echo "---"
    echo ""
done

echo "All 5 environments evaluated!"
