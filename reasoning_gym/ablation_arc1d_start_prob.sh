#!/bin/bash

# Ablation study on initial injection probability (p_start) for arc-1d CBRL
# Tests p_start values: 0.25, 0.5, 0.75, 1.0

set -u
shopt -s nullglob

BASE_DIR="/home/saagashe/reasoning_gym"
TRAINING_DIR="${BASE_DIR}/training"
EVALUATIONS_DIR="${TRAINING_DIR}/evaluations"

cd "${BASE_DIR}"
source .venv/bin/activate

cd "${TRAINING_DIR}"

ENVIRONMENT="arc1d"
START_PROBS=(0.25)
CHECKPOINT_ROOT="/data2/saaket/checkpoints/rg-grpo-ablation"

echo "=========================================="
echo "Arc-1D CBRL: Start Probability Ablation"
echo "=========================================="
echo "Testing start_probability values: ${START_PROBS[@]}"
echo ""

for P_START in "${START_PROBS[@]}"; do
    echo "=========================================="
    echo "Training with p_start=${P_START}"
    echo "=========================================="
    
    # Convert to string for experiment name (e.g., 0.75 -> 0_75, 1.0 -> 1_0)
    P_START_STR=$(echo "${P_START}" | sed 's/\./_/')
    
    EXPERIMENT_NAME="arc1d_qwen_3b_cbrl_pstart_${P_START_STR}"
    CONFIG_NAME="arc1d_qwen_3b_cbrl.yaml"
    
    echo "Experiment name: ${EXPERIMENT_NAME}"
    echo "Start probability: ${P_START}"
    echo "Config: ${CONFIG_NAME}"
    echo ""
    
    python3 -u train_grpo.py \
        --config-path configs/intra_generalisation \
        --config-name "${CONFIG_NAME}" \
        actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
        trainer.n_gpus_per_node=4 \
        trainer.project_name=rg-grpo-ablation \
        trainer.experiment_name="${EXPERIMENT_NAME}" \
        trainer.default_local_dir=${CHECKPOINT_ROOT}/${EXPERIMENT_NAME} \
        example_injection.enabled=True \
        example_injection.start_probability=${P_START} \
        example_injection.end_probability=0.0 \
        example_injection.num_examples=2 \
        example_injection.train_json_path=/home/saagashe/reasoning_gym/training/utils/datasets/arc_1d/train.json
    STATUS=$?

    CHECKPOINT_DIR="${CHECKPOINT_ROOT}/${EXPERIMENT_NAME}"
    if [ ${STATUS} -ne 0 ]; then
        echo "⚠️  WARNING: Training failed for p_start=${P_START} (exit code ${STATUS})"
    else
        echo ""
        echo "✓ Completed training with p_start=${P_START}"
    fi

    if [ -d "${CHECKPOINT_DIR}" ]; then
        if [ "${P_START}" = "0.5" ]; then
            echo "Skipping checkpoint pruning for p_start=0.5 (keeping all checkpoints)."
        else
            echo "Pruning checkpoints in ${CHECKPOINT_DIR} (keeping latest only)..."
            mapfile -t CKPTS < <(ls -1dt "${CHECKPOINT_DIR}"/${EXPERIMENT_NAME}_* 2>/dev/null)
            if [ ${#CKPTS[@]} -gt 1 ]; then
                for ((i=1; i<${#CKPTS[@]}; i++)); do
                    rm -rf "${CKPTS[i]}"
                done
            fi
        fi
    else
        echo "Checkpoint directory not found: ${CHECKPOINT_DIR}"
    fi

    echo "Stopping Ray and sleeping for 30 seconds before next run..."
    ray stop || true
    sleep 30
    echo ""
done

echo "=========================================="
echo "Ablation study complete!"
echo "=========================================="
echo "Trained models for p_start values: ${START_PROBS[@]}"
echo "Project: rg-grpo-ablation"
echo "Checkpoints saved with naming: arc1d_qwen_3b_cbrl_pstart_XXX under ${CHECKPOINT_ROOT}"
echo ""

