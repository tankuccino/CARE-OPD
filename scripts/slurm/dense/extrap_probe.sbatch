#!/bin/bash
# E-V5 function-space extrapolation probe — pass args straight through:
#   sbatch scripts/slurm/dense/extrap_probe.sbatch --adapter OCRTeacher --dataset ocr --rewards ocr
#SBATCH --job-name=opd-extrap
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:30:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out
set -uo pipefail
export TMPDIR=/tmp
cd /path/to/code
mkdir -p logs/slurm probe_out
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate opd_reward
export HF_HOME=/path/to/.cache/huggingface
export PYTHONPATH="/path/to/code:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16
echo "===== extrap probe args: $* | $(date) ====="
python -m experiments.analysis.extrap_field_probe "$@" 2>&1 | grep -avE 'Loading pipeline|Loading checkpoint|it/s\]|UserWarning|warnings.warn|add_prefix'
echo "===== DONE $(date) ====="
