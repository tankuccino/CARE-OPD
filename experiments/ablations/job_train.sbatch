#!/bin/bash
# One training run of the control batch (RUN=<name>, CONFIG=<config in configs/ablations.py>)
# on one node x 4 GPUs; stops at MAX_STEPS. Submitted by run_isambard.sh, which sets the job
# name, output, partition/account; network logging is optional.
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --time=10:00:00
set -euo pipefail
source "$ROOT/experiments/ablations/env.sh"
export VIRTUAL_ENV="$VENV" PATH="$VENV/bin:$PATH"
export HF_HUB_OFFLINE=1   # all weights are local

cd "$ROOT"
echo "===== $(hostname) | run=$RUN | config=$CONFIG | max_steps=$MAX_STEPS | wandb=${WANDB_MODE:-online} ($WANDB_PROJECT) | $(date) ====="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

accelerate launch --config_file configs/accelerate/multi_gpu.yaml \
  --num_machines 1 --num_processes 4 --main_process_port $((29500 + SLURM_JOB_ID % 1000)) \
  -m care_opd.trainers.dense --config "configs/ablations.py:$CONFIG" \
  --config.max_steps="$MAX_STEPS" \
  --config.run_name="$RUN" \
  --config.run_project="$WANDB_PROJECT" \
  --config.save_dir="$OUT/train/$RUN" \
  --config.save_eval_dir="$OUT/train/$RUN/epoch0_images"

echo "===== done run=$RUN | $(date) ====="
ls "$OUT/train/$RUN/checkpoints"
