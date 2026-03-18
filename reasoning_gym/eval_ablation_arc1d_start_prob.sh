#!/bin/bash

# Evaluation script for arc-1d start_probability ablation study
# Evaluates checkpoints at steps: 100, 200, 300, 400, 500

set -e

ENVIRONMENT="arc1d"
START_PROBS=(0.5 0.75 1.0)
STEPS=(100 200 300 400 500)
CHECKPOINT_BASE="/data2/saaket/checkpoints/rg-grpo-ablation"

echo "=========================================="
echo "Arc-1D CBRL: Evaluating Start Probability Ablation"
echo "=========================================="
echo ""

for P_START in "${START_PROBS[@]}"; do
    # Convert to string for experiment name
    P_START_STR=$(echo "${P_START}" | sed 's/\./_/')
    EXPERIMENT_PREFIX="arc1d_qwen_3b_cbrl_pstart_${P_START_STR}"
    
    echo "=========================================="
    echo "Evaluating p_start=${P_START}"
    echo "=========================================="
    
    for STEP in "${STEPS[@]}"; do
        CHECKPOINT_PATH="${CHECKPOINT_BASE}/${EXPERIMENT_PREFIX}/${EXPERIMENT_PREFIX}_${STEP}"
        
        echo ""
        echo "Evaluating checkpoint at step ${STEP}..."
        echo "Path: ${CHECKPOINT_PATH}"
        
        # Check if checkpoint exists
        if [ ! -d "${CHECKPOINT_PATH}" ]; then
            echo "⚠ Warning: Checkpoint not found at ${CHECKPOINT_PATH}, skipping..."
            continue
        fi
        
        python3 -u eval_grpo.py \
            --config-path evaluations/intra-generalisation \
            --config-name arc1d_eval.yaml \
            model_path="${CHECKPOINT_PATH}" \
            output_dir="evaluations/results/ablation_pstart_${P_START_STR}_step${STEP}"
        
        if [ $? -ne 0 ]; then
            echo "⚠ Warning: Evaluation failed for p_start=${P_START}, step=${STEP}"
            continue
        fi
        
        echo "✓ Completed evaluation for p_start=${P_START}, step=${STEP}"
    done
    
    echo ""
    echo "Completed all evaluations for p_start=${P_START}"
    echo ""
done

echo "=========================================="
echo "Ablation evaluation complete!"
echo "=========================================="
echo "Results saved in: evaluations/results/ablation_pstart_*"
echo ""

