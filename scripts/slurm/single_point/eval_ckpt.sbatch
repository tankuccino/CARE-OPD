#!/bin/bash
# Faithful eval of a trained student checkpoint across pickscore/ocr/geneval, in opd_reward
# (paddle OCR + mmcv/mmdet GenEval + HF reward models all live there). Quick subset by default.
#SBATCH --job-name=opd-eval
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.out
set -uo pipefail
cd /path/to/code
mkdir -p logs/slurm
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate opd_reward
export HF_HOME=/path/to/.cache/huggingface
export PYTHONPATH="/path/to/code:${PYTHONPATH:-}"   # repo root (care_opd not editable-installed in opd_reward)
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8

CKPT="${1:-logs/[MOPD SD3.5-M Aes+OCR+GenEval pickproxy]/checkpoints/checkpoint-751}"  # arg1 = checkpoint dir
OUT="${2:-eval_out/checkpoint-751}"                                                    # arg2 = output dir
N="${MAX_SAMPLES:-256}"     # override with --export=MAX_SAMPLES=0 for the full sets
echo "===== node $(hostname) | eval $CKPT | max_samples=$N | gs=4.5 | 40 steps | $(date) ====="
test -d "$CKPT/lora" && echo "checkpoint OK" || { echo "MISSING $CKPT/lora"; exit 1; }

for DS in pickscore ocr geneval; do
  echo "########## EVAL: $DS ##########"
  torchrun --nproc_per_node=4 --master_port=29505 --module care_opd.evaluation --legacy_padding \
    --checkpoint_path "$CKPT" --model_type sd3 --dataset "$DS" \
    --guidance_scale 4.5 --num_inference_steps 40 --mixed_precision fp16 \
    --resolution 512 --max_samples "$N" \
    --output_dir "$OUT/$DS" 2>&1 | grep -avE 'Timestep:|Evaluating \(Rank|it/s\]|^\s*$' | tail -30 || echo "[FAILED: $DS]"
done

echo "##################### AVERAGE SCORES (ckpt-751, N=$N) #####################"
for DS in pickscore ocr geneval; do
  echo "----- $DS -----"; cat "$OUT/$DS/average_scores.json" 2>/dev/null || echo "(no scores produced)"
done
echo "===== DONE $(date) ====="
