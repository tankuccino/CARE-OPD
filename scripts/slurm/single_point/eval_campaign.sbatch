#!/bin/bash
# Full eval campaign: student ckpt-751 + base SD3.5-M + each teacher (own task),
# full test sets, in opd_reward. Each (ckpt,dataset) saves average_scores.json as it
# finishes, so partial results survive a timeout. Order: student -> teachers -> base.
#SBATCH --job-name=opd-eval-campaign
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=03:00:00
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

STUDENT="logs/[MOPD SD3.5-M Aes+OCR+GenEval pickproxy]/checkpoints/checkpoint-751"
N="${N:-0}"   # 0 = full test set

run_eval () {  # $1=label  $2=checkpoint ("" = base SD3.5)  $3=dataset
  local label="$1" ck="$2" ds="$3"
  echo "########## $label | $ds | $(date +%H:%M:%S) ##########"
  local ckargs=(); [ -n "$ck" ] && ckargs=(--checkpoint_path "$ck")
  torchrun --nproc_per_node=4 --master_port=29507 --module care_opd.evaluation --legacy_padding \
    "${ckargs[@]}" --model_type sd3 --dataset "$ds" \
    --guidance_scale 4.5 --num_inference_steps 40 --mixed_precision fp16 \
    --resolution 512 --max_samples "$N" \
    --output_dir "eval_out/$label/$ds" 2>&1 | grep -avE 'Timestep:|Evaluating \(Rank|it/s\]' | tail -18 \
    || echo "[FAILED: $label/$ds]"
}

echo "===== EVAL CAMPAIGN (N=$N=full) on $(hostname) | $(date) ====="
# 1) student (the headline result)
run_eval student-751 "$STUDENT" pickscore
run_eval student-751 "$STUDENT" ocr
run_eval student-751 "$STUDENT" geneval
# 2a) teachers, each on its own task
run_eval teacher-aes "pretrained/DiffusionOPD-weights/AesTeacher"     pickscore
run_eval teacher-ocr "pretrained/DiffusionOPD-weights/OCRTeacher"     ocr
run_eval teacher-gen "pretrained/DiffusionOPD-weights/GenEvalTeacher" geneval
# 2b) base SD3.5-M (no LoRA)
run_eval base-sd35 "" pickscore
run_eval base-sd35 "" ocr
run_eval base-sd35 "" geneval

echo "##################### CAMPAIGN SCORE SUMMARY #####################"
find eval_out -name average_scores.json 2>/dev/null | sort | while read -r f; do
  echo "=== ${f%/average_scores.json} ==="; cat "$f"; echo
done
echo "===== DONE $(date) ====="
