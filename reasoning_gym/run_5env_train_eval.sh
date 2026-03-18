#!/bin/bash

set -e

BASE_DIR="/home/saagashe/CO-Agents"
TRAINING_DIR="${BASE_DIR}/training"
EVALUATIONS_DIR="${TRAINING_DIR}/evaluations"
CHECKPOINT_BASE="/data2/saaket/checkpoints/rg-grpo-5env"

declare -A ENV_TRAIN_CONFIGS
ENV_TRAIN_CONFIGS["arc_1d"]="arc1d_qwen_3b.yaml"
ENV_TRAIN_CONFIGS["word_sorting"]="word_sorting_qwen_3b.yaml"
ENV_TRAIN_CONFIGS["puzzle_24"]="puzzle24_qwen_3b.yaml"
ENV_TRAIN_CONFIGS["spell_backward"]="spell_backward_qwen_3b.yaml"
ENV_TRAIN_CONFIGS["manipulate_matrix"]="manipulate_matrix_qwen_3b.yaml"

declare -A ENV_EVAL_CONFIGS
ENV_EVAL_CONFIGS["arc_1d"]="arc1d_eval.yaml"
ENV_EVAL_CONFIGS["word_sorting"]="word_sorting_eval.yaml"
ENV_EVAL_CONFIGS["puzzle_24"]="puzzle24_eval.yaml"
ENV_EVAL_CONFIGS["spell_backward"]="spell_backward_eval.yaml"
ENV_EVAL_CONFIGS["manipulate_matrix"]="manipulate_matrix_eval.yaml"

ENVIRONMENTS=("spell_backward" "manipulate_matrix" "puzzle_24" )
TOTAL_STEPS=500
PROJECT_NAME="rg-grpo-5env"

cd "${BASE_DIR}"
source .venv/bin/activate

cd "${TRAINING_DIR}"

echo "Starting training and evaluation for 5 environments..."
echo ""

for E in "${ENVIRONMENTS[@]}"; do
    echo "=========================================="
    echo "Processing environment: ${E}"
    echo "=========================================="
    
    TRAIN_CONFIG="${ENV_TRAIN_CONFIGS[$E]}"
    EVAL_CONFIG="${ENV_EVAL_CONFIGS[$E]}"
    EXPERIMENT_NAME="${E}_qwen_3b_baseline"
    
    CHECKPOINT_DIR="${CHECKPOINT_BASE}/${EXPERIMENT_NAME}"
    FSDP_CHECKPOINT="${CHECKPOINT_DIR}/global_step_${TOTAL_STEPS}/actor"
    BASE_MODEL_PATH="Qwen/Qwen2.5-3B"
    MODEL_OUTPUT_DIR="${CHECKPOINT_BASE}/${EXPERIMENT_NAME}_hf"
    TRAIN_LOG_DIR="${CHECKPOINT_BASE}/${EXPERIMENT_NAME}/rollout_logs"
    
    echo "Training ${E} with config: ${TRAIN_CONFIG}"
    python3 -u train_grpo.py --config-path configs/intra_generalisation --config-name "${TRAIN_CONFIG}" \
        actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
        trainer.n_gpus_per_node=4 \
        trainer.project_name="${PROJECT_NAME}" \
        trainer.experiment_name="${EXPERIMENT_NAME}" \
        trainer.total_training_steps=${TOTAL_STEPS} \
        actor_rollout_ref.actor.optim.total_training_steps=${TOTAL_STEPS} \
        actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
        trainer.save_freq=${TOTAL_STEPS} \
        trainer.default_local_dir="${CHECKPOINT_BASE}/${EXPERIMENT_NAME}" \
        +trainer.rollout_data_dir="${TRAIN_LOG_DIR}" \
        +trainer.rollout_data_log_steps="[1,2,3]" \
        +trainer.rollout_data_log_samples=8 \
        example_injection.enabled=False \
        +data.base_model_mode=True \
        actor_rollout_ref.model.path=Qwen/Qwen2.5-3B
    
    echo "Training completed for ${E}. Stopping Ray..."
    ray stop
    sleep 10
    
    set +e
    
    echo "Converting FSDP checkpoint to HuggingFace format..."
    python3 utils/load_fsdp_to_hf.py "${FSDP_CHECKPOINT}" "${BASE_MODEL_PATH}" "${MODEL_OUTPUT_DIR}"
    
    if [ $? -ne 0 ]; then
        echo "Failed to convert checkpoint for ${E}, skipping evaluation..."
        set -e
        continue
    fi
    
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
    
    set -e
    
    echo "Completed ${E}"
    echo "---"
    echo ""
done

echo "All 5 environments completed!"
