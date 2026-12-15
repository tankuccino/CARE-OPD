#!/bin/bash
# BASELINE B3: DiffusionNFT (arXiv 2509.16117, NVlabs) official repo, adapted
# config sd3_ours_multitask_4gpu (our SD3.5-M, our 3 rewards on their own
# prompt sets, task alternation ocr:geneval:pickscore = 1:1:1, 1 node x 4 GPU).
#   sbatch nft_train.sbatch [config_name]
#SBATCH --job-name=nft-base
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --time=05:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out
set -uo pipefail
cd /path/to/code/baselines/DiffusionNFT
mkdir -p ../logs/slurm logs
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate opd_reward
export HF_HOME=/path/to/.cache/huggingface
export PYTHONPATH="/path/to/code/baselines/DiffusionNFT:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 WANDB_MODE=offline TMPDIR=/tmp
# Paddle 3.0 strided kernels trigger "Resize is only supported for contiguous
# Tensor" inside PaddleOCR under NFT's threaded reward calls;
# disable them as a second layer of defense beside the OcrScorer lock.
export FLAGS_use_stride_kernel=0

echo "===== node $(hostname) | DiffusionNFT multitask baseline | $(date) ====="
nvidia-smi --query-gpu=index,name --format=csv,noheader

torchrun --nproc_per_node=4 --master_port=29521 \
  scripts/train_nft_sd3.py --config "config/nft.py:${1:-sd3_ours_multitask_4gpu}"

echo "===== DiffusionNFT EXIT=$? | $(date) ====="
