#!/bin/bash
# E-V2: within-trajectory gradient-correlation probe (zero training).
#   sbatch scripts/slurm/single_point/grad_corr.sbatch
#SBATCH --job-name=lopd-gradcorr
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:30:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out
set -uo pipefail
cd /path/to/code
mkdir -p logs/slurm probe_out
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate training-env
export HF_HOME=/path/to/.cache/huggingface
export PYTHONPATH="/path/to/code:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8

P4="logs/[LIGHTNING ONLINE single EXTRAP pt2 (1.25/2/2)]/checkpoints"
echo "===== grad-corr probe @ ckpt-331 (mid-training) | $(date) ====="
python -m experiments.analysis.grad_corr_probe "$P4/checkpoint-331/lora" ckpt331 24 2>&1 | grep -avE 'Loading pipeline|Loading checkpoint|it/s\]|UserWarning|warnings.warn'
echo "===== grad-corr probe @ ckpt-61 (early) | $(date) ====="
python -m experiments.analysis.grad_corr_probe "$P4/checkpoint-61/lora" ckpt61 24 2>&1 | grep -avE 'Loading pipeline|Loading checkpoint|it/s\]|UserWarning|warnings.warn'
echo "===== DONE $(date) ====="
