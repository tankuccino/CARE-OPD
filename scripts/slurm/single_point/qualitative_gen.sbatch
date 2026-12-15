#!/bin/bash
# Qualitative image generation for the Table-1 weights: 256 images per model
# (86 preference + 85 OCR + 85 GenEval prompts, the first N of each official
# suite), with --fixed_seed_base so every model sees IDENTICAL noise for the
# same prompt -> side-by-side comparable. Saves images + per-image scores
# (jsonl) so the best panels can be picked by score.
#   sbatch qualitative_gen.sbatch CFG1 [CFG2 ...]
# where CFG is one of: base tAes tOcr tGen dopd dance flowopd carex sp
#SBATCH --job-name=lopd-qualgen
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=04:00:00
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

# This campaign reads archived checkpoints in their original directory layout.
R="${CARE_RESULTS:-/path/to/results}"
QUAL="$R/qualitative"
SEED=4242

for CFG in "$@"; do
  MODEL_ARGS=()
  case "$CFG" in
    base)    ;;
    tAes)    MODEL_ARGS=(--lora_hf_path "pretrained/DiffusionOPD-weights/AesTeacher/lora") ;;
    tOcr)    MODEL_ARGS=(--lora_hf_path "pretrained/DiffusionOPD-weights/OCRTeacher/lora") ;;
    tGen)    MODEL_ARGS=(--lora_hf_path "pretrained/DiffusionOPD-weights/GenEvalTeacher/lora") ;;
    dopd)    MODEL_ARGS=(--checkpoint_path "$R/dense/logs/[MOPD SD3.5-M Aes+OCR+GenEval pickproxy]/checkpoints/checkpoint-751") ;;
    dance)   MODEL_ARGS=(--checkpoint_path "$R/single-point/logs/[BASELINE DanceOPD vMSE lowT single]/checkpoints/checkpoint-1201") ;;
    flowopd) MODEL_ARGS=(--checkpoint_path "$R/baselines/Flow-OPD/logs/flowopd-ours-4gpu-long/checkpoints/checkpoint-1440") ;;
    carex)   MODEL_ARGS=(--checkpoint_path "$R/dense/logs/[CAREX MOPD perteacher aes1.25 ocr2.0 gen2.0]/checkpoints/checkpoint-751") ;;
    sp)      MODEL_ARGS=(--checkpoint_path "$R/single-point/logs/[LIGHTNING ONLINE single EXTRAP pt2 (1.25/2/2)]/checkpoints/checkpoint-1321") ;;
    *) echo "unknown config $CFG"; continue ;;
  esac
  echo "===== qualitative gen: $CFG | $(date) ====="
  for DS_N in "pickscore 86" "ocr 85" "geneval 85"; do
    set -- $DS_N; DS=$1; N=$2
    OUT="$QUAL/$CFG/$DS"
    if [ -f "$OUT/average_scores.json" ] && [ "$(ls "$OUT/images" 2>/dev/null | wc -l)" -ge "$N" ]; then
      echo "--- $CFG/$DS already done, skip"; continue
    fi
    torchrun --nproc_per_node=4 --master_port=29571 --module care_opd.evaluation \
      "${MODEL_ARGS[@]}" --model_type sd3 --dataset "$DS" \
      --guidance_scale 4.5 --num_inference_steps 40 --mixed_precision fp16 \
      --resolution 512 --max_samples "$N" --save_images --fixed_seed_base $SEED \
      --output_dir "$OUT" 2>&1 | grep -avE 'Timestep:|Evaluating \(Rank|it/s\]' | tail -3 || echo "[FAILED $CFG $DS]"
  done
  echo "done $CFG: $(find "$QUAL/$CFG" -name '*.jpg' 2>/dev/null | wc -l) images"
done
echo "===== qualitative batch done $(date) ====="
