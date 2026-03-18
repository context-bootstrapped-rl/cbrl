#!/bin/bash

set -e

BASE_DIR="/home/saagashe/CO-Agents"
TRAINING_DIR="${BASE_DIR}/training"
EVALUATIONS_DIR="${TRAINING_DIR}/evaluations"

ENVIRONMENTS=("arc1d")
STEPS=(200 400 600 800 1000)
CHECKPOINT_TYPES=("cbrl_matched_retrieval_1000step")
MODELS=("qwen")

cd "${BASE_DIR}"
source .venv/bin/activate

cd "${TRAINING_DIR}"

# echo "Starting training runs..."
# for E in "${ENVIRONMENTS[@]}"; do
#     for CHECKPOINT_TYPE in "${CHECKPOINT_TYPES[@]}"; do
#         echo "Training E=${E}, TYPE=${CHECKPOINT_TYPE}"
        
#         if [ "${CHECKPOINT_TYPE}" = "baseline" ]; then
#             CONFIG_NAME="${E}_qwen_3b.yaml"
#         else
#             CONFIG_NAME="${E}_qwen_3b_${CHECKPOINT_TYPE}.yaml"
#         fi
        
#         EXPERIMENT_NAME="${E}_qwen_3b_${CHECKPOINT_TYPE}"
        
#         python3 -u train_grpo.py --config-path configs/intra_generalisation --config-name "${CONFIG_NAME}" \
#             actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
#             trainer.n_gpus_per_node=4 \
#             trainer.project_name=rg-grpo \
#             trainer.experiment_name="${EXPERIMENT_NAME}"
        
#         if [ $? -ne 0 ]; then
#             echo "Training failed for E=${E}, TYPE=${CHECKPOINT_TYPE}, exiting..."
#             exit 1
#         fi
        
#         echo "Completed training E=${E}, TYPE=${CHECKPOINT_TYPE}"
#         echo "Sleeping for 30 seconds before next training run..."
#         ray stop
#         sleep 30
#         echo "---"
#     done
# done

# echo "Training completed! Starting evaluations..."
# echo ""

for E in "${ENVIRONMENTS[@]}"; do
    for CHECKPOINT_TYPE in "${CHECKPOINT_TYPES[@]}"; do
        for MODEL in "${MODELS[@]}"; do
            for N in "${STEPS[@]}"; do
                echo "Processing E=${E}, TYPE=${CHECKPOINT_TYPE}, MODEL=${MODEL}, N=${N}"
                
                set +e
                
                INPUT_PATH="/data2/saaket/checkpoints/rg-grpo/${E}_${MODEL}_3b_${CHECKPOINT_TYPE}/global_step_${N}/actor"
                OUTPUT_PATH="/data2/saaket/checkpoints/rg-grpo/${E}_${MODEL}_3b_${CHECKPOINT_TYPE}/global_step_${N}/actor/huggingface"
                MODEL_NAME="${E}_${MODEL}_3b_${CHECKPOINT_TYPE}_${N}"
                MODEL_OUTPUT_DIR="/data2/saaket/checkpoints/rg-grpo/${MODEL_NAME}"
                
                if [ ! -d "${INPUT_PATH}" ]; then
                    echo "Checkpoint ${INPUT_PATH} does not exist, skipping..."
                    set -e
                    continue
                fi
                
                echo "Running load_fsdp_to_hf.py..."
                python3 utils/load_fsdp_to_hf.py "${INPUT_PATH}" "${OUTPUT_PATH}" "${MODEL_OUTPUT_DIR}"
                
                if [ $? -ne 0 ]; then
                    echo "Failed to load FSDP checkpoint for E=${E}, TYPE=${CHECKPOINT_TYPE}, MODEL=${MODEL}, N=${N}, skipping..."
                    set -e
                    continue
                fi
                
                echo "Running evaluation..."
                cd "${EVALUATIONS_DIR}"
                
                EVAL_CONFIG="intra-generalisation/${E}_eval.yaml"
                
                sed -i.bak "s|^model_path:.*|model_path: ${MODEL_OUTPUT_DIR}|" "${EVAL_CONFIG}"
                
                python3 evaluate_model.py --config "${EVAL_CONFIG}"
                EVAL_EXIT_CODE=$?
                
                mv "${EVAL_CONFIG}.bak" "${EVAL_CONFIG}"
                
                if [ ${EVAL_EXIT_CODE} -ne 0 ]; then
                    echo "Failed to evaluate model for E=${E}, TYPE=${CHECKPOINT_TYPE}, MODEL=${MODEL}, N=${N}, skipping cleanup..."
                    cd "${TRAINING_DIR}"
                    set -e
                    continue
                fi
                
                cd "${TRAINING_DIR}"
                
                echo "Deleting ${MODEL_NAME} directory..."
                if [ -d "${MODEL_OUTPUT_DIR}" ]; then
                    rm -rf "${MODEL_OUTPUT_DIR}"
                    echo "Deleted ${MODEL_OUTPUT_DIR}"
                else
                    echo "Directory ${MODEL_OUTPUT_DIR} not found, skipping deletion"
                fi
                
                set -e
                echo "Completed E=${E}, TYPE=${CHECKPOINT_TYPE}, MODEL=${MODEL}, N=${N}"
                echo "---"
            done
        done
    done
done

echo "All evaluations completed!"

