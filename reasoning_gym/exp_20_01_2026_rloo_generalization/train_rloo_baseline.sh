#!/bin/bash

# RLOO baseline runs across 5 environments without CBRL (ICL injections off).

set -u
shopt -s nullglob

BASE_DIR="/home/saagashe/CO-Agents"
TRAINING_DIR="${BASE_DIR}/training"
CHECKPOINT_ROOT="/data2/saaket/checkpoints/rg-rloo-baseline"
PROJECT_NAME="rg-rloo-baseline"

ENVIRONMENTS=("arc_1d")
TOTAL_STEPS=500

declare -A ENV_CONFIGS
ENV_CONFIGS["arc_1d"]="arc1d_qwen_3b.yaml"
ENV_CONFIGS["word_sorting"]="word_sorting_qwen_3b.yaml"
ENV_CONFIGS["puzzle_24"]="puzzle24_qwen_3b.yaml"
ENV_CONFIGS["spell_backward"]="spell_backward_qwen_3b.yaml"
ENV_CONFIGS["manipulate_matrix"]="manipulate_matrix_qwen_3b.yaml"

cd "${BASE_DIR}"
source .venv/bin/activate

cd "${TRAINING_DIR}"

echo "=========================================="
echo "RLOO baseline sweep (no ICL, steps=${TOTAL_STEPS})"
echo "Environments: ${ENVIRONMENTS[*]}"
echo "=========================================="
echo ""

for ENV in "${ENVIRONMENTS[@]}"; do
    CONFIG_NAME="${ENV_CONFIGS[$ENV]}"
    EXPERIMENT_NAME="${ENV}_qwen_3b_rloo_baseline_steps_${TOTAL_STEPS}"
    RUN_DIR="${CHECKPOINT_ROOT}/${EXPERIMENT_NAME}"

    echo "------------------------------------------"
    echo "Training ${ENV} baseline with RLOO"
    echo "Config: ${CONFIG_NAME}"
    echo "Experiment: ${EXPERIMENT_NAME}"
    echo "Checkpoint dir: ${RUN_DIR}"
    echo "------------------------------------------"

    python3 -u train_grpo.py \
        --config-path configs/intra_generalisation \
        --config-name "${CONFIG_NAME}" \
        trainer.project_name="${PROJECT_NAME}" \
        trainer.experiment_name="${EXPERIMENT_NAME}" \
        trainer.total_training_steps=${TOTAL_STEPS} \
        actor_rollout_ref.actor.optim.total_training_steps=${TOTAL_STEPS} \
        trainer.save_freq=${TOTAL_STEPS} \
        trainer.test_freq=0 \
        trainer.val_before_train=False \
        trainer.default_local_dir="${RUN_DIR}" \
        algorithm.adv_estimator="rloo" \
        example_injection.enabled=False \
        actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
        trainer.n_gpus_per_node=4
    STATUS=$?

    if [ ${STATUS} -ne 0 ]; then
        echo "⚠️  WARNING: Training failed for ${ENV} baseline (exit code ${STATUS})"
    else
        echo "✓ Completed baseline training for ${ENV}"
    fi

    echo "Stopping Ray and sleeping for 30 seconds before next run..."
    ray stop || true
    sleep 30
    echo ""
done

echo "=========================================="
echo "RLOO baseline sweep complete!"
echo "Project: ${PROJECT_NAME}"
echo "Checkpoints root: ${CHECKPOINT_ROOT}"
echo "ICL injections disabled for baseline runs"
echo "=========================================="
echo ""
