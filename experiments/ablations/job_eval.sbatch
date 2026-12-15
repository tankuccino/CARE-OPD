#!/bin/bash
# Evaluates one unit of experiments/ablations/registry.py (UNIT=<name>) on the full official test sets
# (40 steps, CFG 4.5, fp16, 512^2 - the paper's protocol), optionally logs results and
# evaluated checkpoints to wandb, then refreshes the summary. Re-runnable: finished
# evaluations are skipped (and uploaded if they were not yet).
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=128
#SBATCH --time=08:00:00
set -uo pipefail
source "$ROOT/experiments/ablations/env.sh"
export VIRTUAL_ENV="$VENV" PATH="$VENV/bin:$PATH"
export HF_HUB_OFFLINE=1

cd "$ROOT"
PORT=$((30500 + ${SLURM_JOB_ID:-0} % 1000))
GENEVAL_READY=0; [ -f "$VENV/.geneval_ready" ] && GENEVAL_READY=1

upload() {  # upload <kind> <marker dir> <args...>: once per item, marker only on success
  local kind=$1 dir=$2; shift 2
  [ "$WANDB_MODE" = online ] || return 0
  [ -f "$dir/.wandb_$kind" ] && return
  python "$R/wandb_log.py" "$kind" "$@" && touch "$dir/.wandb_$kind"
}

evaluate() {  # evaluate <label> <checkpoint dir containing lora/> <dataset>
  local label=$1 ckpt=$2 ds=$3 out="$OUT/eval/$1/$3" extra=()
  if [ "$ds" = geneval ] && [ $GENEVAL_READY = 0 ]; then
    out="$OUT/eval/$label/geneval_unscored"; extra=(--defer_scoring)   # images only, scored later
  fi
  if [ -s "$out/evaluation_results.jsonl" ]; then
    echo "[skip] $label/$ds"
  elif [ ! -d "$ckpt/lora" ]; then
    echo "[missing] $ckpt/lora"; return
  else
    echo "########## $label | $ds$([ ${#extra[@]} -gt 0 ] && echo ' (unscored)') | $(date +%H:%M) ##########"
    torchrun --nproc_per_node=4 --master_port=$PORT --module care_opd.evaluation \
      --checkpoint_path "$ckpt" --model_type sd3 --dataset "$ds" \
      --guidance_scale 4.5 --num_inference_steps 40 --mixed_precision fp16 \
      --legacy_padding --resolution 512 --max_samples 0 --output_dir "$out" "${extra[@]}" < /dev/null 2>&1 \
      | grep -avE 'Timestep:|Evaluating \(Rank|it/s\]|^\s*$' | tail -12
    [ -s "$out/evaluation_results.jsonl" ] || { echo "[FAILED] $label/$ds"; return; }
  fi
  upload eval "$out" "$UNIT" "$label" "$ds" "$out" "$ckpt"
}

echo "===== $(hostname) | unit=$UNIT | geneval scorer ready=$GENEVAL_READY | wandb=${WANDB_MODE:-online} ($WANDB_PROJECT) | $(date) ====="
mapfile -t SPECS < <(python "$R/registry.py" evals "$UNIT")
for spec in "${SPECS[@]}"; do
  read -r label ckpt datasets <<< "$spec"
  case $ckpt in out/*) ckpt="$R/$ckpt" ;; *) ckpt="$ROOT/$ckpt" ;; esac
  for ds in ${datasets//,/ }; do evaluate "$label" "$ckpt" "$ds"; done
  case $ckpt in "$OUT"/train/*) [ -d "$ckpt/lora" ] && upload ckpt "$ckpt" "$UNIT" "$label" "$ckpt" ;; esac
done

python "$R/summarize.py" "$OUT" > /dev/null && upload_summary=1 || upload_summary=0
[ "$WANDB_MODE" = online ] && [ $upload_summary = 1 ] && python "$R/wandb_log.py" summary "$OUT"
echo "===== done unit=$UNIT | $(date) ====="
