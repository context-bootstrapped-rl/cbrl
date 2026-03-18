#!/bin/bash

set -e

BASE_DIR="/home/saagashe/reasoning_gym"
TRAINING_DIR="${BASE_DIR}/training"
EVALUATIONS_DIR="${TRAINING_DIR}/evaluations"

ENVIRONMENTS=("arc1d")
MODELS=("qwen")
STEPS=(500)
PROGRESS_SCALES=("0.50" "0.25")

CONFIG_PATH="configs/intra_generalisation"
CONFIG_NAME="arc1d_qwen_3b_cbrl"
PROJECT_NAME="rg-grpo-progress-scale"
CHECKPOINT_ROOT="/data2/saaket/checkpoints/${PROJECT_NAME}"

cd "${BASE_DIR}"
source .venv/bin/activate

cd "${TRAINING_DIR}"

for ENV in "${ENVIRONMENTS[@]}"; do
    for SCALE in "${PROGRESS_SCALES[@]}"; do
        SCALE_ID=$(echo "${SCALE}" | sed 's/\./_/g')
        EXPERIMENT_NAME="${ENV}_qwen_3b_cbrl_pscale_${SCALE_ID}"
        RUN_DIR="${CHECKPOINT_ROOT}/${EXPERIMENT_NAME}"
        set +e
        python3 -u train_grpo.py --config-path "${CONFIG_PATH}" --config-name "${CONFIG_NAME}" \
            trainer.project_name="${PROJECT_NAME}" \
            trainer.experiment_name="${EXPERIMENT_NAME}" \
            trainer.default_local_dir="${RUN_DIR}" \
            +example_injection.progress_scale="${SCALE}" \
            actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
            trainer.n_gpus_per_node=4
        TRAIN_EXIT_CODE=$?
        set -e
        if [ ${TRAIN_EXIT_CODE} -ne 0 ]; then
            echo "Training failed for ENV=${ENV}, SCALE=${SCALE}, skipping cleanup..."
            continue
        fi
        ray stop
        sleep 30
        ls -1dt "${RUN_DIR}"/global_step_* | tail -n +2 | xargs -r rm -rf
    done
done

# for ENV in "${ENVIRONMENTS[@]}"; do
#     for SCALE in "${PROGRESS_SCALES[@]}"; do
#         SCALE_ID=$(echo "${SCALE}" | sed 's/\./_/g')
#         EXPERIMENT_NAME="${ENV}_qwen_3b_cbrl_pscale_${SCALE_ID}"
#         for MODEL in "${MODELS[@]}"; do
#             for STEP in "${STEPS[@]}"; do
#                 INPUT_PATH="${CHECKPOINT_ROOT}/${EXPERIMENT_NAME}/global_step_${STEP}/actor"
#                 OUTPUT_PATH="${INPUT_PATH}/huggingface"
#                 MODEL_NAME="${EXPERIMENT_NAME}_${STEP}"
#                 MODEL_OUTPUT_DIR="${CHECKPOINT_ROOT}/${MODEL_NAME}"

#                 uv run utils/load_fsdp_to_hf.py "${INPUT_PATH}" "${OUTPUT_PATH}" "${MODEL_OUTPUT_DIR}"

#                 cd "${EVALUATIONS_DIR}"
#                 EVAL_CONFIG="intra-generalisation/${ENV}_eval.yaml"
#                 sed -i.bak "s|^model_path:.*|model_path: ${MODEL_OUTPUT_DIR}|" "${EVAL_CONFIG}"
#                 uv run evaluate_model.py --config "${EVAL_CONFIG}"
#                 mv "${EVAL_CONFIG}.bak" "${EVAL_CONFIG}"
#                 cd "${TRAINING_DIR}"

#                 rm -rf "${MODEL_OUTPUT_DIR}"
#             done
#         done
#     done
# done

echo "Progress scale ablation complete."

