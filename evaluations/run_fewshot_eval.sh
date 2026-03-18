#!/bin/bash
# Evaluate Q code generation with few-shot injection
# Usage: ./run_fewshot_eval.sh [model_path] [num_shots] [base_model_mode]
#   base_model_mode: 0 = chat template (default), 1 = plain text

set -e

# Configuration
MODEL_PATH="${1:-morganstanley/qqWen-7B-pretrain}"
NUM_SHOTS="${2:-3}"
BASE_MODEL_MODE="${3:-0}"
DATASET_PATH="${DATASET_PATH:-/path/to/data/sft_python_q_problems/validation.parquet}"
FEWSHOTS_PATH="${FEWSHOTS_PATH:-/path/to/data/qprog_fewshots.json}"
OUTPUT_BASE="${OUTPUT_BASE:-./evaluations/fewshot_eval}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Evaluation parameters
NUM_SAMPLES=16
TEMPERATURE=0.7
MAX_TOKENS=2048
MAX_PROBLEMS=185  # Evaluate all validation problems
SEED=42

# vLLM parameters
GPU_MEM_UTIL=0.85
MAX_NUM_SEQS=128

# Determine chat template flag
if [ "$BASE_MODEL_MODE" = "1" ]; then
    CHAT_TEMPLATE_FLAG="--no-chat-template"
    MODE_SUFFIX="plain"
else
    CHAT_TEMPLATE_FLAG="--use-chat-template"
    MODE_SUFFIX="chat"
fi

# Create output directory
MODEL_NAME=$(basename "$MODEL_PATH")
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="${OUTPUT_BASE}/${MODEL_NAME}_${NUM_SHOTS}shot_${MODE_SUFFIX}_${TIMESTAMP}"
mkdir -p "$OUTPUT_DIR"

echo "=============================================="
echo "Few-Shot Injection Evaluation"
echo "=============================================="
echo "Model: $MODEL_PATH"
echo "Few-shots: $NUM_SHOTS examples"
echo "Few-shots file: $FEWSHOTS_PATH"
echo "Dataset: $DATASET_PATH"
echo "Mode: $MODE_SUFFIX (base_model_mode=$BASE_MODEL_MODE)"
echo "Output: $OUTPUT_DIR"
echo "=============================================="

# Run evaluation
echo ""
echo "Running evaluation ($MODE_SUFFIX mode)..."
python "$SCRIPT_DIR/eval_qprog_fewshot.py" \
    --model-path "$MODEL_PATH" \
    --dataset-path "$DATASET_PATH" \
    --fewshots-path "$FEWSHOTS_PATH" \
    --output-dir "$OUTPUT_DIR" \
    --num-shots "$NUM_SHOTS" \
    --num-samples $NUM_SAMPLES \
    --max-problems $MAX_PROBLEMS \
    --temperature $TEMPERATURE \
    --max-tokens $MAX_TOKENS \
    --seed $SEED \
    --gpu-memory-utilization $GPU_MEM_UTIL \
    --max-num-seqs $MAX_NUM_SEQS \
    --raw
    $CHAT_TEMPLATE_FLAG

echo ""
echo "=============================================="
echo "Evaluation complete!"
echo "Results saved to: $OUTPUT_DIR"
echo "=============================================="
