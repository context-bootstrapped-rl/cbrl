#!/bin/bash
# ==============================================================================
# Checkpoint Evaluation Script (non-SLURM)
#
# Converts an FSDP checkpoint to HuggingFace format, then runs pass@k eval.
#
# Usage (from repo root):
#   CHECKPOINT_DIR=/path/to/checkpoint STEP=512 bash scripts/run_eval.sh
#
# Required env vars:
#   CHECKPOINT_DIR    - path to the training checkpoint directory
#   STEP              - training step to evaluate (e.g. 512)
#
# Optional env vars:
#   PARQUET_PATH      - path to test parquet (default: ./data/sft_python_q_problems/test.parquet)
#   EVAL_WORKERS      - number of Q interpreter workers (default: 16)
# ==============================================================================

set -ex

# Validate required environment variables
if [ -z "$CHECKPOINT_DIR" ] || [ -z "$STEP" ]; then
    echo "ERROR: CHECKPOINT_DIR and STEP must be set"
    echo "Usage: CHECKPOINT_DIR=/path/to/checkpoint STEP=512 bash scripts/run_eval.sh"
    exit 1
fi

# --- Defaults ---
PARQUET_PATH="${PARQUET_PATH:-./data/sft_python_q_problems/test.parquet}"
EVAL_WORKERS="${EVAL_WORKERS:-16}"

# Paths
FSDP_PATH="${CHECKPOINT_DIR}/global_step_${STEP}/actor"
HF_OUTPUT_DIR="${CHECKPOINT_DIR}/hf_models/global_step_${STEP}"
EVAL_OUTPUT_DIR="${CHECKPOINT_DIR}/eval_results"

mkdir -p "${HF_OUTPUT_DIR}"
mkdir -p "${EVAL_OUTPUT_DIR}"

# Script directory (repo root)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$SCRIPT_DIR" || exit 1
echo "Working directory: $(pwd)"
export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"

# Print config
echo "=========================================="
echo "Start time: $(date)"
echo "Checkpoint: ${CHECKPOINT_DIR}"
echo "Step: ${STEP}"
echo "FSDP Path: ${FSDP_PATH}"
echo "HF Output: ${HF_OUTPUT_DIR}"
echo "=========================================="

# ==============================================================================
# Step 1: Convert FSDP checkpoint to HuggingFace format
# ==============================================================================
echo "Converting FSDP checkpoint to HuggingFace format..."

if [ -f "${HF_OUTPUT_DIR}/config.json" ]; then
    echo "HF model already exists at ${HF_OUTPUT_DIR}, skipping conversion..."
else
    python3 -m verl.model_merger merge \
        --backend fsdp \
        --local_dir "${FSDP_PATH}" \
        --target_dir "${HF_OUTPUT_DIR}"

    if [ $? -ne 0 ]; then
        echo "ERROR: FSDP to HF conversion failed!"
        exit 1
    fi
    echo "Conversion complete!"
fi

# ==============================================================================
# Step 2: Run evaluation
# ==============================================================================
echo "Running qprog pass@k evaluation..."

EVAL_OUTPUT_FILE="${EVAL_OUTPUT_DIR}/step_${STEP}_eval.json"

python3 evaluations/eval_qprog_passk.py \
    --model-path "${HF_OUTPUT_DIR}" \
    --parquet "${PARQUET_PATH}" \
    --output "${EVAL_OUTPUT_FILE}" \
    --difficulty all \
    --trials 5 \
    --tensor-parallel-size 1 \
    --max-tokens 2048 \
    --eval-workers $EVAL_WORKERS \
    --gpu-memory-utilization 0.85 \
    --max-num-seqs 256 \
    --raw-prompt

if [ $? -ne 0 ]; then
    echo "ERROR: Evaluation failed!"
    exit 1
fi

echo "=========================================="
echo "Evaluation complete!"
echo "Results saved to: ${EVAL_OUTPUT_FILE}"
echo "Job finished: $(date)"
echo "=========================================="
