#!/bin/bash
# FULL-SET curve eval (max_samples=0 -> all official prompts) for a batch of steps.
# Replaces the noisy 256-subset curve points. Writes OUTPREFIX-<step>/{pickscore,ocr,geneval}.
#   sbatch eval_fullset_batch.sbatch "CKROOT" "OUTPREFIX" STEP1 STEP2 ...
#SBATCH --job-name=lopd-fullcurve
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out
set -uo pipefail
cd /path/to/code
mkdir -p logs/slurm
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate opd_reward
export HF_HOME=/path/to/.cache/huggingface
export PYTHONPATH="/path/to/code:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8

CKROOT="$1"; OUTPREFIX="$2"; shift 2; STEPS="$@"
echo "===== FULL-SET curve eval | root=$CKROOT | prefix=$OUTPREFIX | steps=$STEPS | $(date) ====="
for STEP in $STEPS; do
  CKPT="$CKROOT/checkpoint-$STEP"; OUT="$OUTPREFIX-$STEP"
  test -d "$CKPT/lora" || { echo "MISSING $CKPT/lora"; continue; }
  # skip if this full-set eval already complete (idempotent / resumable)
  if [ -f "$OUT/geneval/average_scores.json" ] && [ -f "$OUT/ocr/average_scores.json" ] && [ -f "$OUT/pickscore/average_scores.json" ]; then
    echo "----- ckpt-$STEP already done, skip -----"; continue
  fi
  echo "----- ckpt-$STEP -> $OUT -----"
  for DS in pickscore ocr geneval; do
    torchrun --nproc_per_node=4 --master_port=29561 --module care_opd.evaluation --legacy_padding \
      --checkpoint_path "$CKPT" --model_type sd3 --dataset "$DS" \
      --guidance_scale 4.5 --num_inference_steps 40 --mixed_precision fp16 \
      --resolution 512 --max_samples 0 \
      --output_dir "$OUT/$DS" 2>&1 | grep -avE 'Timestep:|Evaluating \(Rank|it/s\]' | tail -3 || echo "[FAILED $STEP $DS]"
  done
  echo "done ckpt-$STEP: $(for DS in ocr geneval; do printf '%s=%s ' "$DS" "$(cat "$OUT/$DS/average_scores.json" 2>/dev/null|tr -d '\n '|cut -c1-50)"; done)"
done
echo "===== FULL-SET batch done $(date) ====="
