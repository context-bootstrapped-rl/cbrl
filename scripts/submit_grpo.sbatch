#!/bin/bash
#SBATCH --job-name=qprog_grpo
#SBATCH --partition=<your-partition>
#SBATCH --account=<your-account>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --mem=480G
#SBATCH --time=30:00:00
#SBATCH --output=logs/qprog_grpo_%j.out
#SBATCH --error=logs/qprog_grpo_%j.err
### GPU options ###
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=verbose,closest

# ==============================================================================
# Unified GRPO Training Script
#
# Required env vars (pass via sbatch --export):
#   MODEL             - HF model path (e.g. morganstanley/qqWen-7B-sft)
#   EXPERIMENT_NAME   - wandb experiment name
#
# Optional env vars:
#   FORMAT            - "raw" or "chat" (default: chat)
#   CBRL              - "true" or "false" (default: false)
#   CHECKPOINT_PREFIX - prefix for checkpoint dir (default: grpo)
# ==============================================================================

set -x

# --- Validate required variables ---
if [ -z "$MODEL" ]; then
    echo "ERROR: MODEL is not set. Pass via --export=ALL,MODEL=..." >&2
    exit 1
fi
if [ -z "$EXPERIMENT_NAME" ]; then
    echo "ERROR: EXPERIMENT_NAME is not set. Pass via --export=ALL,EXPERIMENT_NAME=..." >&2
    exit 1
fi

# --- Defaults ---
FORMAT="${FORMAT:-chat}"
CBRL="${CBRL:-false}"
CHECKPOINT_PREFIX="${CHECKPOINT_PREFIX:-grpo}"

# Create logs directory if it doesn't exist
mkdir -p logs

# Print job info
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $SLURM_GPUS_ON_NODE"
echo "Start time: $(date)"
echo "MODEL: $MODEL"
echo "EXPERIMENT_NAME: $EXPERIMENT_NAME"
echo "FORMAT: $FORMAT"
echo "CBRL: $CBRL"
echo "CHECKPOINT_PREFIX: $CHECKPOINT_PREFIX"
echo "=========================================="

# Activate conda environment
source ~/.bashrc
conda activate qprog

# Environment setup
export HF_HOME="${HF_HOME:-/path/to/huggingface_cache}"
export VLLM_LOGGING_LEVEL=WARN
export QHOME=~/q
export Q_INTERPRETER_PATH=$QHOME/l64arm/q

# Tiktoken encodings (for vLLM/openai)
ENC_DIR=$HOME/tiktoken_encodings
export TIKTOKEN_ENCODINGS_BASE="$ENC_DIR"

# Data/checkpoint directories
DATA_DIR="${DATA_DIR}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-./checkpoints}/${CHECKPOINT_PREFIX}_${SLURM_JOB_ID}"

# Script directory and Python path
# Use SLURM_SUBMIT_DIR (where sbatch was called) - more reliable than BASH_SOURCE
SCRIPT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$SCRIPT_DIR" || exit 1
echo "Working directory: $(pwd)"
export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"

# Print environment info
echo "Python: $(which python3)"
echo "PYTHONPATH: $PYTHONPATH"
nvidia-smi

# ==============================================================================
# Build conditional Hydra overrides
# ==============================================================================
FORMAT_ARGS=()
if [ "$FORMAT" = "raw" ]; then
    FORMAT_ARGS+=(
        "+data.base_model_mode=True"
        "+data.apply_chat_template_kwargs.chat_template='{% for m in messages %}{{ m[\"content\"] }}{% endfor %}'"
    )
fi

CBRL_ARGS=()
if [ "$CBRL" = "true" ]; then
    CBRL_ARGS=(
        "example_injection.enabled=true"
        "example_injection.train_json_path=${DATA_DIR}/qprog_fewshots.json"
        "example_injection.num_examples=2"
        "example_injection.start_probability=0.5"
        "example_injection.end_probability=0.0"
        "example_injection.seed=42"
    )
else
    CBRL_ARGS=(
        "example_injection.enabled=false"
        "example_injection.seed=42"
    )
fi

# ==============================================================================
# Main Training Command
# ==============================================================================
srun --unbuffered python3 -m cbrl.trainers.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$DATA_DIR/sft_python_q_problems/train.parquet \
    data.val_files=$DATA_DIR/sft_python_q_problems/test.parquet \
    data.train_batch_size=64 \
    data.max_prompt_length=4096 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.custom_cls.path="$SCRIPT_DIR/cbrl/utils/dataset/rl_dataset.py" \
    data.custom_cls.name=RLHFDataset \
    "${FORMAT_ARGS[@]}" \
    actor_rollout_ref.model.path=$MODEL \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.max_num_seqs=256 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    algorithm.kl_ctrl.kl_coef=0.001 \
    custom_reward_function.path="$SCRIPT_DIR/q_reward.py" \
    custom_reward_function.name=compute_score \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='qprog_grpo' \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.default_local_dir=$CHECKPOINT_DIR \
    trainer.save_freq=200 \
    trainer.test_freq=100 \
    trainer.total_epochs=64 \
    "${CBRL_ARGS[@]}" \
    trainer.val_before_train=True \
    +trainer.reward_eval_workers=8 \
    "$@"

echo "=========================================="
echo "Job finished: $(date)"
echo "=========================================="
