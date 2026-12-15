#!/bin/bash
# Soft-blend multi-teacher inference-time extrapolation, probe protocol, 3 tasks.
#SBATCH --job-name=opd-blend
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
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate opd_reward
export HF_HOME=/path/to/.cache/huggingface
export PYTHONPATH="/path/to/code:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16
for CFG in "1.25,3,3 pt3" "1.25,2,2 pt2"; do
  set -- $CFG; LAMS=$1; TAG=$2
  python -m experiments.analysis.extrap_blend_probe --lams "$LAMS" --dataset pickscore --rewards aesthetic,pickscore,clipscore,hpsv2,imagereward --n 32 --out "probe_out/blend_${TAG}_pickscore.json" 2>&1 | grep -aE "MEANS|wrote|blend probe"
  python -m experiments.analysis.extrap_blend_probe --lams "$LAMS" --dataset ocr --rewards ocr --n 48 --out "probe_out/blend_${TAG}_ocr.json" 2>&1 | grep -aE "MEANS|wrote|blend probe"
  python -m experiments.analysis.extrap_blend_probe --lams "$LAMS" --dataset geneval --rewards geneval --n 48 --out "probe_out/blend_${TAG}_geneval.json" 2>&1 | grep -aE "MEANS|wrote|blend probe"
done
echo "===== DONE $(date) ====="
