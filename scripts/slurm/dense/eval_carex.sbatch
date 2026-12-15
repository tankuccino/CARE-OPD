#!/bin/bash
# Full eval of the CARE-OPD student (lambda=1.5, checkpoint-691) on all 3 tasks, opd_reward.
# Compare against eval_out/student-751 (DiffusionOPD baseline) + teachers + base-sd35.
#SBATCH --job-name=opd-eval-carex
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
export PYTHONPATH="/path/to/code:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8

CKPT="${1:-logs/[CAREX MOPD lambda1.5]/checkpoints/checkpoint-691}"   # arg1 = checkpoint dir
OUT="${2:-eval_out/carex-691}"                                        # arg2 = output dir
test -d "$CKPT/lora" && echo "checkpoint OK: $CKPT" || { echo "MISSING $CKPT/lora"; exit 1; }
echo "===== eval CARE-OPD student (lambda=1.5) full sets | $(date) ====="
for DS in pickscore ocr geneval; do
  echo "########## EVAL carex-691 | $DS ##########"
  torchrun --nproc_per_node=4 --master_port=29514 --module care_opd.evaluation --legacy_padding \
    --checkpoint_path "$CKPT" --model_type sd3 --dataset "$DS" \
    --guidance_scale 4.5 --num_inference_steps 40 --mixed_precision fp16 \
    --resolution 512 --max_samples 0 \
    --output_dir "$OUT/$DS" 2>&1 | grep -avE 'Timestep:|Evaluating \(Rank|it/s\]' | tail -20 || echo "[FAILED: $DS]"
done
echo "##### CARE-OPD SCORES #####"
for DS in pickscore ocr geneval; do echo "--- $DS ---"; cat "$OUT/$DS/average_scores.json" 2>/dev/null || echo "(none)"; done
echo "===== DONE $(date) ====="
