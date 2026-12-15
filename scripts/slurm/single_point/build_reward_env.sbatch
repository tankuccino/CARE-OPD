#!/bin/bash
# Build the isolated reward env `opd_reward` (clone of training-env) on a compute node:
#   clone -> OCR (CPU paddle) -> GenEval (mmcv/mmdet source build), verifying torch
#   survives each step. Resilient: continues past a failing phase and reports what works.
#SBATCH --job-name=opd-build-reward
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=64
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out
set -uo pipefail
cd /path/to/code
mkdir -p logs/slurm
CONDA=/path/to/miniconda3
source "$CONDA/etc/profile.d/conda.sh"

echo "===== reward env build on $(hostname) | $(date) ====="

echo "----- PHASE0: pickscore/clip cache (idempotent) -----"
bash scripts/setup/reward_stack_setup.sh phase0 || echo "[warn] phase0 had issues"

echo "----- PHASE A: clone training-env -> opd_reward -----"
bash scripts/setup/reward_stack_setup.sh envA || echo "[warn] clone had issues"

echo "----- PHASE1: OCR (CPU paddle) -----"
bash scripts/setup/reward_stack_setup.sh phase1 || echo "[warn] phase1 (paddle) failed"
echo "----- verify torch intact in opd_reward after paddle -----"
conda activate opd_reward
python -c "import numpy,torch; print('numpy',numpy.__version__,'| torch',torch.__version__,'| cuda',torch.cuda.is_available())" || echo "[ALERT] TORCH BROKEN after paddle install"
conda deactivate

echo "----- PHASE2: GenEval (mmcv/mmdet source build) -----"
bash scripts/setup/reward_stack_setup.sh phase2 || echo "[warn] phase2 (mmcv/mmdet) failed"

echo "===== FINAL VERIFY (opd_reward) ====="
conda activate opd_reward
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())" || echo "[ALERT] torch broken"
python -c "import paddle,paddleocr;print('paddle',paddle.__version__,'| paddleocr ok')" || echo "[note] paddle/paddleocr NOT importable (OCR reward unavailable)"
python -c "import mmcv,mmdet;print('mmcv',mmcv.__version__,'| mmdet',mmdet.__version__)" || echo "[note] mmcv/mmdet NOT importable (GenEval reward unavailable)"
echo "===== DONE $(date) ====="
