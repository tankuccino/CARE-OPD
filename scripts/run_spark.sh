#!/bin/bash
# DGX Spark (1x GB10, aarch64, CUDA 13) launcher; replaces the 4/8-GPU single_node/slurm scripts.
#   ./scripts/run_spark.sh train {dense|single_point} <config_name>     e.g. train dense mopd_carex_pt2
#   ./scripts/run_spark.sh eval  {dense|single_point} <evaluation.py args...>
# Optional: MAX_STEPS (751), WANDB_MODE (disabled), PORT.
# Env: .venv-reward by default (has every reward backend); VENV=.venv for the numpy-2 training env.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODE="${1:-}"; TREE="${2:-}"
if [[ ! $MODE =~ ^(train|eval)$ || ! $TREE =~ ^(dense|single_point)$ || -z ${3:-} ]]; then
  sed -n 2,6p "$0" | sed 's/^# \{0,1\}//'; exit 1
fi
shift 2

export WANDB_MODE="${WANDB_MODE:-disabled}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

source "$ROOT/${VENV:-.venv-reward}/bin/activate"
cd "$ROOT"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
# imagereward_scorer.py falls back to a literal "~/.cache/" (never expanded) when HF_HOME is unset
export HF_HOME="${HF_HOME:-$ROOT/.cache/hf}"
echo "===== $(hostname) | $MODE $TREE $* | wandb=${WANDB_USER_TAG:-${WANDB_MODE:-?}} | $(date) ====="

if [[ $MODE == train ]]; then
  CONFIG_FILE="$TREE"
  if [[ "$TREE" == dense && "$1" == control_* ]]; then CONFIG_FILE=ablations; fi
  accelerate launch --num_machines 1 --num_processes 1 --mixed_precision fp16 --dynamo_backend no \
    --main_process_port "${PORT:-29513}" -m care_opd.trainers.$TREE --config "configs/$CONFIG_FILE.py:$1" --config.max_steps="${MAX_STEPS:-751}"
else
  torchrun --nproc_per_node=1 --master_port=29502 --module care_opd.evaluation "$@"
fi
