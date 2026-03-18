#!/bin/bash
#SBATCH --job-name=qprog_eval
#SBATCH --partition=<your-partition>
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --mem=120G
#SBATCH --time=00:20:00
#SBATCH --output=logs/qprog_eval_%j.out
#SBATCH --error=logs/qprog_eval_%j.err
### GPU options ###
#SBATCH --gpus-per-node=1

# ==============================================================================
# Checkpoint Evaluation - Sbatch Script
# Usage:
#   sbatch --export=ALL,CHECKPOINT_NAME=grpo_injection_1920080,STEP=512 submit_eval.sbatch
# ==============================================================================

set -ex

# Validate required environment variables
if [ -z "$CHECKPOINT_NAME" ] || [ -z "$STEP" ]; then
    echo "ERROR: CHECKPOINT_NAME and STEP must be set via --export"
    echo "Usage: sbatch --export=ALL,CHECKPOINT_NAME=<name>,STEP=<step> submit_eval.sbatch"
    exit 1
fi

# Create logs directory if it doesn't exist
mkdir -p logs

# Paths
CHECKPOINT_ROOT="${CHECKPOINT_DIR}"
CKPT_PATH="${CHECKPOINT_ROOT}/${CHECKPOINT_NAME}"
FSDP_PATH="${CKPT_PATH}/global_step_${STEP}/actor"
HF_OUTPUT_DIR="${CKPT_PATH}/hf_models/global_step_${STEP}"
EVAL_OUTPUT_DIR="${CKPT_PATH}/eval_results"
PARQUET_PATH="${PARQUET_PATH:-${DATA_DIR}/sft_python_q_problems/test.parquet}"

# Create directories
mkdir -p "${HF_OUTPUT_DIR}"
mkdir -p "${EVAL_OUTPUT_DIR}"

# Print job info
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $SLURM_GPUS_ON_NODE"
echo "Start time: $(date)"
echo "Checkpoint: ${CHECKPOINT_NAME}"
echo "Step: ${STEP}"
echo "FSDP Path: ${FSDP_PATH}"
echo "HF Output: ${HF_OUTPUT_DIR}"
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

# ==============================================================================
# Step 1: Convert FSDP checkpoint to HuggingFace format
# ==============================================================================
echo "=========================================="
echo "Converting FSDP checkpoint to HuggingFace format..."
echo "=========================================="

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
echo "=========================================="
echo "Running qprog pass@k evaluation..."
echo "=========================================="

EVAL_OUTPUT_FILE="${EVAL_OUTPUT_DIR}/step_${STEP}_eval.json"

python3 evaluations/eval_qprog_passk.py \
    --model-path "${HF_OUTPUT_DIR}" \
    --parquet "${PARQUET_PATH}" \
    --output "${EVAL_OUTPUT_FILE}" \
    --difficulty all \
    --trials 5 \
    --tensor-parallel-size 1 \
    --max-tokens 2048 \
    --eval-workers 16 \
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
