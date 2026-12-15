#!/bin/bash
# LoRA-scale reward probe v2 — pass probe args straight through:
#   sbatch scripts/slurm/single_point/reward_probe_v2.sbatch --adapter OCRTeacher --dataset ocr --rewards ocr ...
#SBATCH --job-name=opd-rprobe2
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=01:30:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out
set -uo pipefail
cd /path/to/code
mkdir -p logs/slurm probe_out
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate opd_reward
export HF_HOME=/path/to/.cache/huggingface
export PYTHONPATH="/path/to/code:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16
echo "===== probe v2 args: $* | $(date) ====="
python -m experiments.analysis.reward_probe_v2 "$@" 2>&1 | grep -avE 'Loading pipeline|Loading checkpoint|it/s\]|UserWarning|warnings.warn|add_prefix'
echo "===== DONE $(date) ====="
