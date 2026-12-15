#!/bin/bash
# BASELINE B2: Flow-OPD (arXiv 2605.08063) official repo, kl_only main method,
# adapted config mix_opd_4gpu_ours (our SD3.5-M + our 3 teacher LoRAs, 1 node x 4 GPU).
#   sbatch flowopd_train.sbatch [time override via sbatch --time]
#SBATCH --job-name=flowopd-base
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --time=05:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out
set -uo pipefail
cd /path/to/code/baselines/Flow-OPD
mkdir -p ../logs/slurm logs
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate training-env
export HF_HOME=/path/to/.cache/huggingface
export PYTHONPATH="/path/to/code/baselines/Flow-OPD:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 WANDB_MODE=offline

echo "===== node $(hostname) | Flow-OPD kl_only baseline | $(date) ====="
nvidia-smi --query-gpu=index,name --format=csv,noheader

accelerate launch --config_file scripts/accelerate_configs/multi_gpu.yaml \
  --num_machines 1 --num_processes 4 --main_process_port 29517 \
  scripts/train_sd3_opd_mix.py --config "config/grpo.py:${1:-mix_opd_4gpu_ours}"

echo "===== Flow-OPD EXIT=$? | $(date) ====="
