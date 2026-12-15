#!/bin/bash
# Single-node MOPD training: 1 node x 4 H200 (schedules far faster than 2-node).
# Same faithful 3-teacher distillation; global batch is ~half the 8-GPU run.
#SBATCH --job-name=mopd-1node
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out
set -uo pipefail
mkdir -p logs/slurm
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate training-env
cd /path/to/code
export HF_HOME=/path/to/.cache/huggingface
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export WANDB_MODE=offline

CONFIG="${1:-mopd_pickproxy}"   # pass a config name as arg1 (e.g. mopd_single_online_pt2_strat)
echo "===== node $(hostname) | config=$CONFIG | $(date) ====="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

accelerate launch --config_file configs/accelerate/multi_gpu.yaml \
  --num_machines 1 --num_processes 4 --main_process_port 29503 \
  -m care_opd.trainers.single_point --config "configs/single_point.py:$CONFIG"

echo "===== MOPD 1-node EXIT=$? | $(date) ====="
