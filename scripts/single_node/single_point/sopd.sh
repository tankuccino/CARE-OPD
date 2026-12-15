#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

python -m accelerate.commands.launch \
    --config_file configs/accelerate/multi_gpu.yaml \
    --num_machines=1 \
    --num_processes="${GPUS:-4}" \
    --main_process_port 29500 \
    -m care_opd.trainers.single_point \
    --config configs/single_point.py:sopd_pickscore --config.max_steps="${MAX_STEPS:-751}"
