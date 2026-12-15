#!/bin/bash
# One-command runner for the CARE-OPD additional experiments on Isambard-AI (aarch64 GH200, Slurm).
# Experiments, checkpoints and comparisons are listed in experiments/ablations/registry.py.
#
#   bash experiments/ablations/run_isambard.sh all                 # setup + downloads + submit batch 1
#   bash experiments/ablations/run_isambard.sh status              # job states, training and eval progress
#   bash experiments/ablations/run_isambard.sh pack                # small results bundle (+ sha256)
#
# Optional environment: SBATCH_ACCOUNT (project to charge), SBATCH_PARTITION (default workq),
# TORCH_CUDA (cu126 | cu128 | cu130, default cu126), MAX_STEPS (751), WANDB_PROJECT
# (care-opd-controls), HF_TOKEN (only if SD3.5-Medium is not downloaded yet),
# FORCE=1 (resubmit even if batch 1 was submitted), WANDB_MODE=online (enable external logging).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
mkdir -p "$OUT/slurm"
JOBS="$OUT/jobs_batch1.txt"

say() { echo -e "\n=== $* ==="; }
die() { echo "ERROR: $*" >&2; exit 1; }
HF_BIN="$VENV/bin/hf"
source "$ROOT/scripts/download_weights.sh"

setup_env() {
  if [ -f "$VENV/.ready" ]; then say "environment: already built ($VENV)"; else
    say "environment: building $VENV (torch ${TORCH_CUDA:-cu126})"
    if ! command -v uv >/dev/null; then
      mkdir -p "$ROOT/.tools"
      curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ROOT/.tools" UV_NO_MODIFY_PATH=1 sh
    fi
    [ ! -e "$VENV" ] || die "Incomplete environment at $VENV. Move it aside before rebuilding."
    uv venv --python 3.10 "$VENV"
    VIRTUAL_ENV="$VENV" uv pip install torch==2.10.0 torchvision==0.25.0 \
      --index-url "https://download.pytorch.org/whl/${TORCH_CUDA:-cu126}"
    VIRTUAL_ENV="$VENV" uv pip install --no-deps -r "$R/requirements.lock"
    local sp="$VENV/lib/python3.10/site-packages"   # hpsv2's PyPI wheel ships without its vocab file
    cp "$sp/open_clip/bpe_simple_vocab_16e6.txt.gz" "$sp/hpsv2/src/open_clip/" 2>/dev/null || true
    touch "$VENV/.ready"
  fi
  if [ ! -f "$VENV/.ready_eval" ]; then
    say "environment: full evaluation suite (mmcv itself is compiled by a GPU job)"
    VIRTUAL_ENV="$VENV" uv pip install --no-deps -r "$R/requirements-eval.lock"
    mkdir -p "$ROOT/.cache/src"
    if [ ! -d "$ROOT/.cache/src/mmcv-2.1.0" ]; then
      curl -fLsS https://files.pythonhosted.org/packages/source/m/mmcv/mmcv-2.1.0.tar.gz | tar xz -C "$ROOT/.cache/src"
    fi
    touch "$VENV/.ready_eval"
  fi
}

preflight() {
  say "preflight: imports, configs, experiment registry (CPU only)"
  (cd "$ROOT" && "$VENV/bin/python" -W ignore - <<'EOF'
import importlib.util, os, subprocess, sys, torch
import care_opd.rewards.ocr, care_opd.rewards.pickscore_scorer, care_opd.rewards.clip_scorer, care_opd.rewards.aesthetic_scorer  # noqa
import care_opd.rewards.hpsv2_scorer, care_opd.rewards.imagereward_scorer, care_opd.trainers.dense  # noqa
s = importlib.util.spec_from_file_location("o", "configs/ablations.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
R = os.environ["R"]
runs = subprocess.run([sys.executable, f"{R}/registry.py", "train"], capture_output=True, text=True, check=True).stdout.split("\n")
for line in filter(None, runs):
    run, cfg = line.split()
    c = m.get_config(cfg)
    assert c.sample.train_batch_size * c.sample.num_batches_per_epoch * 4 == 36 and c.seed == 42, cfg
for f in ("sac+logos+ava1-l14-linearMSE.pth", "HPS_v2.1_compressed.pt", "open_clip_pytorch_model.bin",
          "mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco_20220504_001756-c9d0c4f2.pth"):
    assert os.path.getsize(f"reward_ckpts/{f}") > 1e6, f
print("torch", torch.__version__, "| configs, scorers and weights OK")
EOF
  )
  df -h "$ROOT" | tail -1
}

sb() {  # sb <job name> <script> [extra sbatch args...] -> job id
  local name=$1 script=$2; shift 2
  local opts=(--parsable --partition "${SBATCH_PARTITION:-workq}" --export=ALL --job-name "$name"
              --output "$OUT/slurm/%x-%j.out")
  [ -n "${SBATCH_ACCOUNT:-}" ] && opts+=(--account "$SBATCH_ACCOUNT")
  sbatch "${opts[@]}" "$@" "$R/$script"
}

submit() {
  command -v sbatch >/dev/null || die "sbatch not found: run this on an Isambard login node"
  [ -f "$JOBS" ] && [ "${FORCE:-0}" != 1 ] && die "batch 1 already submitted ($JOBS); use 'status', or FORCE=1 to resubmit"
  say "submit batch 1 (wandb project: $WANDB_PROJECT)"
  local build ids=() run cfg unit deps dep j
  build=$(sb care-build-geneval job_build_geneval.sbatch)
  echo "build_geneval $build" > "$JOBS"
  declare -A TRAIN_ID
  while read -r run cfg; do
    TRAIN_ID[$run]=$(RUN=$run CONFIG=$cfg sb "care-$run" job_train.sbatch)
    echo "train_$run ${TRAIN_ID[$run]}" >> "$JOBS"
  done < <("$VENV/bin/python" "$R/registry.py" train)
  while read -r unit deps; do
    dep="afterany:$build"
    if [ "$deps" != "-" ]; then for run in ${deps//,/ }; do dep+=":${TRAIN_ID[$run]}"; done; fi
    j=$(UNIT=$unit sb "care-eval-$unit" job_eval.sbatch --dependency "$dep")
    echo "eval_$unit $j" >> "$JOBS"
  done < <("$VENV/bin/python" "$R/registry.py" units)
  cat "$JOBS"
  echo "Expected: training ~3.5-4.5 h per run (in parallel if nodes are free); each eval job starts when"
  echo "its training run and the GenEval build are done. Check with: bash experiments/ablations/run_isambard.sh status"
}

status() {
  [ -f "$JOBS" ] || die "batch 1 not submitted yet"
  say "jobs"
  squeue -j "$(awk '{print $2}' "$JOBS" | paste -sd,)" -o "%.10i %.28j %.10T %.10M %R" 2>/dev/null || true
  say "GenEval scorer: $([ -f "$VENV/.geneval_ready" ] && echo ready || echo 'not ready (see slurm/care-build-geneval-*.out)')"
  say "training progress (optimizer steps / $MAX_STEPS)"
  local run cfg log n
  while read -r run cfg; do
    n=0; log=$(ls -t "$OUT"/slurm/care-$run-*.out 2>/dev/null | head -1) || true
    [ -n "$log" ] && n=$(tr '\r' '\n' < "$log" | grep -oE "Epoch [0-9]+: sampling" | tail -1 | grep -oE "[0-9]+" || echo 0)
    echo "$run: step ~$n | last checkpoint: $(ls -v "$OUT/train/$run/checkpoints" 2>/dev/null | tail -1)"
  done < <("$VENV/bin/python" "$R/registry.py" train)
  say "finished evaluations (label/dataset; * = uploaded to wandb)"
  (cd "$OUT/eval" 2>/dev/null && for d in */*/; do
     [ -s "$d/evaluation_results.jsonl" ] && echo "${d%/}$([ -f "$d/.wandb_eval" ] && echo ' *')"; done) || true
  [ -f "$OUT/summary.md" ] && { say "summary"; cat "$OUT/summary.md"; }
  return 0
}

pack() {
  (cd "$OUT" && "$VENV/bin/python" "$R/summarize.py" "$OUT" > /dev/null) || echo "warning: no evaluations to summarize yet"
  local tarball="$ROOT/care_controls_results.tar.gz"
  tar czf "$tarball" -C "$ROOT" --exclude='images' --exclude='geneval_unscored' \
    experiments/ablations/out/slurm experiments/ablations/out/eval $(cd "$ROOT" && ls experiments/ablations/out/jobs*.txt experiments/ablations/out/summary.* 2>/dev/null)
  (cd "$ROOT" && sha256sum "$(basename "$tarball")" > "$tarball.sha256")
  say "packed (checkpoints are excluded)"; ls -lh "$tarball"; cat "$tarball.sha256"
}

case "${1:-help}" in
  all)    setup_env; prepare_dirs; download; preflight; submit ;;
  setup)  setup_env; prepare_dirs; download; preflight ;;
  submit) submit ;;
  status) status ;;
  pack)   pack ;;
  *) sed -n 2,14p "$0"; exit 1 ;;
esac
