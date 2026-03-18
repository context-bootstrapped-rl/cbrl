#!/bin/bash

# Wait for all 4 GPUs to be free before starting the baseline training sweep.

set -u

BASE_DIR="/home/saagashe/CO-Agents"
SCRIPT_DIR="${BASE_DIR}/training/exp_20_01_2026_rloo_generalization"

while true; do
    gpu_processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)

    if [ -z "${gpu_processes}" ]; then
        echo "All 4 GPUs are free! Starting train_rloo_baseline.sh"
        bash "${SCRIPT_DIR}/train_rloo_baseline.sh"
        exit 0
    fi

    echo "$(date): GPUs still in use, waiting..."
    sleep 900
done
