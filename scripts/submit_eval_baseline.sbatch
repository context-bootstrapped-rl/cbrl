#!/bin/bash
#SBATCH --job-name=qprog_eval
#SBATCH --partition=<your-partition>
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=120G
#SBATCH --time=00:30:00
#SBATCH --output=logs/qprog_eval_%j.out
#SBATCH --error=logs/qprog_eval_%j.err
### GPU options ###
#SBATCH --gpus-per-node=1

# ==============================================================================
# Baseline Model Evaluation - Sbatch Script
# Evaluates a HuggingFace model directly (no checkpoint conversion needed)
# Usage:
#   sbatch --export=ALL,MODEL=morganstanley/qqWen-7B-pretrain,EVAL_NAME=pretrain submit_eval_baseline.sbatch
#   sbatch --export=ALL,MODEL=morganstanley/qqWen-7B-sft,EVAL_NAME=sft submit_eval_baseline.sbatch
#
# Optional:
#   PROMPT_MODE    - "raw" or "chat" (default: raw)
#   FEWSHOT        - "true" or "false" (default: false) — prepend few-shot examples
#   NUM_FEWSHOTS   - number of few-shot examples (default: 2)
# ==============================================================================

set -ex

# Validate required environment variables
if [ -z "$MODEL" ] || [ -z "$EVAL_NAME" ]; then
    echo "ERROR: MODEL and EVAL_NAME must be set via --export"
    echo "Usage: sbatch --export=ALL,MODEL=<hf_model>,EVAL_NAME=<name> submit_eval_baseline.sbatch"
    exit 1
fi

PROMPT_MODE="${PROMPT_MODE:-raw}"
FEWSHOT="${FEWSHOT:-false}"
NUM_FEWSHOTS="${NUM_FEWSHOTS:-2}"

# Create logs directory if it doesn't exist
mkdir -p logs

# Paths
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-${CHECKPOINT_DIR}/base_model_eval}"
PARQUET_PATH="${PARQUET_PATH:-${DATA_DIR}/sft_python_q_problems/test.parquet}"
EVAL_OUTPUT_FILE="${EVAL_OUTPUT_DIR}/${EVAL_NAME}_eval.json"

mkdir -p "${EVAL_OUTPUT_DIR}"

# Print job info
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $SLURM_GPUS_ON_NODE"
echo "Start time: $(date)"
echo "Model: ${MODEL}"
echo "Eval Name: ${EVAL_NAME}"
echo "Prompt Mode: ${PROMPT_MODE}"
echo "Few-shot: ${FEWSHOT} (${NUM_FEWSHOTS} examples)"
echo "Output: ${EVAL_OUTPUT_FILE}"
echo "=========================================="

# Script directory
SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$SCRIPT_DIR" || exit 1
echo "Working directory: $(pwd)"
export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"

# Environment
export HF_HOME="${HF_HOME:-/path/to/huggingface_cache}"
export VLLM_LOGGING_LEVEL=WARN
export QHOME=~/q
export Q_INTERPRETER_PATH=$QHOME/l64arm/q
export TIKTOKEN_ENCODINGS_BASE="$HOME/tiktoken_encodings"

# Build prompt flag
PROMPT_FLAG="--raw-prompt"
if [ "$PROMPT_MODE" = "chat" ]; then
    PROMPT_FLAG="--use-chat-template"
fi

# Build few-shot flags
FEWSHOT_FLAGS=""
if [ "$FEWSHOT" = "true" ]; then
    FEWSHOT_FLAGS="--fewshot-json ${FEWSHOT_JSON:-${DATA_DIR}/qprog_fewshots.json} --num-fewshots ${NUM_FEWSHOTS}"
fi

# ==============================================================================
# Run evaluation
# ==============================================================================
echo "=========================================="
echo "Running qprog pass@k evaluation..."
echo "=========================================="

python3 evaluations/eval_qprog_passk.py \
    --model-path "${MODEL}" \
    --parquet "${PARQUET_PATH}" \
    --output "${EVAL_OUTPUT_FILE}" \
    --difficulty all \
    --trials 5 \
    --tensor-parallel-size 1 \
    --max-tokens 2048 \
    --eval-workers 8 \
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
