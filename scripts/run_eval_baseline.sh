#!/bin/bash
# ==============================================================================
# Baseline Model Evaluation Script (non-SLURM)
#
# Evaluates a HuggingFace model directly (no checkpoint conversion needed).
#
# Usage (from repo root):
#   MODEL=Qwen/Qwen2.5-7B EVAL_NAME=qwen7b bash scripts/run_eval_baseline.sh
#
# Required env vars:
#   MODEL             - HF model path or local path
#   EVAL_NAME         - name for the output file
#
# Optional env vars:
#   PROMPT_MODE       - "raw" or "chat" (default: raw)
#   FEWSHOT           - "true" or "false" (default: false)
#   NUM_FEWSHOTS      - number of few-shot examples (default: 2)
#   FEWSHOT_JSON      - path to few-shot examples JSON (required if FEWSHOT=true)
#   PARQUET_PATH      - path to test parquet (default: ./data/sft_python_q_problems/test.parquet)
#   EVAL_OUTPUT_DIR   - output directory (default: ./eval_results)
#   EVAL_WORKERS      - number of Q interpreter workers (default: 8)
# ==============================================================================

set -ex

# Validate required environment variables
if [ -z "$MODEL" ] || [ -z "$EVAL_NAME" ]; then
    echo "ERROR: MODEL and EVAL_NAME must be set"
    echo "Usage: MODEL=<hf_model> EVAL_NAME=<name> bash scripts/run_eval_baseline.sh"
    exit 1
fi

# --- Defaults ---
PROMPT_MODE="${PROMPT_MODE:-raw}"
FEWSHOT="${FEWSHOT:-false}"
NUM_FEWSHOTS="${NUM_FEWSHOTS:-2}"
PARQUET_PATH="${PARQUET_PATH:-./data/sft_python_q_problems/test.parquet}"
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-./eval_results}"
EVAL_WORKERS="${EVAL_WORKERS:-8}"

EVAL_OUTPUT_FILE="${EVAL_OUTPUT_DIR}/${EVAL_NAME}_eval.json"
mkdir -p "${EVAL_OUTPUT_DIR}"

# Script directory (repo root)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR" || exit 1
echo "Working directory: $(pwd)"
export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"

# Print config
echo "=========================================="
echo "Start time: $(date)"
echo "Model: ${MODEL}"
echo "Eval Name: ${EVAL_NAME}"
echo "Prompt Mode: ${PROMPT_MODE}"
echo "Few-shot: ${FEWSHOT} (${NUM_FEWSHOTS} examples)"
echo "Output: ${EVAL_OUTPUT_FILE}"
echo "=========================================="

# Build prompt flag
PROMPT_FLAG="--raw-prompt"
if [ "$PROMPT_MODE" = "chat" ]; then
    PROMPT_FLAG="--use-chat-template"
fi

# Build few-shot flags
FEWSHOT_FLAGS=""
if [ "$FEWSHOT" = "true" ]; then
    if [ -z "$FEWSHOT_JSON" ]; then
        echo "ERROR: FEWSHOT_JSON must be set when FEWSHOT=true" >&2
        exit 1
    fi
    FEWSHOT_FLAGS="--fewshot-json $FEWSHOT_JSON --num-fewshots ${NUM_FEWSHOTS}"
fi

# ==============================================================================
# Run evaluation
# ==============================================================================
echo "Running qprog pass@k evaluation..."

python3 evaluations/eval_qprog_passk.py \
    --model-path "${MODEL}" \
    --parquet "${PARQUET_PATH}" \
    --output "${EVAL_OUTPUT_FILE}" \
    --difficulty all \
    --trials 5 \
    --tensor-parallel-size 1 \
    --max-tokens 2048 \
    --eval-workers $EVAL_WORKERS \
    --gpu-memory-utilization 0.85 \
    --max-num-seqs 256 \
    ${PROMPT_FLAG} \
    ${FEWSHOT_FLAGS}

if [ $? -ne 0 ]; then
    echo "ERROR: Evaluation failed!"
    exit 1
fi

echo "=========================================="
echo "Evaluation complete!"
echo "Results saved to: ${EVAL_OUTPUT_FILE}"
echo "Job finished: $(date)"
echo "=========================================="
