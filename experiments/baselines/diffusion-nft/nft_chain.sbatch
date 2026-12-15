#!/bin/bash
# DiffusionNFT self-chaining long run. Each 24h job resumes (full state: optimizer
# + scaler + LoRA + global_step from the ckpt name) from the latest checkpoint and
# submits its successor (afterany) so training continues across the server's 24h
# cap. LR unchanged (3e-4). Checkpoints accumulate in logs/nft-ours-4gpu.
# STOP the chain any time:  touch /path/to/code/STOP_NFT_CHAIN
#SBATCH --job-name=nft-chain
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --time=24:00:00
#SBATCH --output=/path/to/code/baselines/logs/slurm/%x-%j.out
#SBATCH --error=/path/to/code/baselines/logs/slurm/%x-%j.out
set -uo pipefail
ROOT=/path/to/code
cd "$ROOT/baselines/DiffusionNFT"
mkdir -p "$ROOT/baselines/logs/slurm"
STOP="$ROOT/STOP_NFT_CHAIN"
CKDIR="logs/nft-ours-4gpu/checkpoints"
TARGET=1000    # step backstop; chain stops once the latest checkpoint reaches this

LATEST=$(ls -d $CKDIR/checkpoint-* 2>/dev/null | sed 's#.*checkpoint-##' | sort -n | tail -1)
LATEST=${LATEST:-0}
echo "===== nft-chain job $SLURM_JOB_ID | latest ckpt step=$LATEST | $(date) ====="

# --- stop conditions (checked at every job start) ---
if [ -f "$STOP" ]; then echo "STOP sentinel present -> chain ends (no training, no resubmit)"; exit 0; fi
if [ "$LATEST" -ge "$TARGET" ]; then echo "latest step $LATEST >= target $TARGET -> chain ends"; exit 0; fi

# --- submit successor now (afterany = starts after this job ends, any exit status) ---
sbatch --dependency=afterany:$SLURM_JOB_ID --chdir="$ROOT/baselines" "$ROOT/baselines/nft_chain.sbatch" \
  && echo "successor queued (afterany:$SLURM_JOB_ID)" || echo "WARN: successor submit failed"

# --- env (same as nft_train.sbatch, incl. the thread-safety FLAGS) ---
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate opd_reward
export HF_HOME=/path/to/.cache/huggingface
export PYTHONPATH="$ROOT/baselines/DiffusionNFT:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 WANDB_MODE=offline TMPDIR=/tmp FLAGS_use_stride_kernel=0

RESUME_ARG=""
if [ "$LATEST" -gt 0 ]; then RESUME_ARG="--config.resume_from=$CKDIR/checkpoint-$LATEST"; fi
echo "launching (resume from step $LATEST): $RESUME_ARG"
torchrun --nproc_per_node=4 --master_port=29521 \
  scripts/train_nft_sd3.py --config "config/nft.py:sd3_ours_multitask_4gpu" $RESUME_ARG

echo "===== nft-chain job $SLURM_JOB_ID EXIT=$? | $(date) ====="
