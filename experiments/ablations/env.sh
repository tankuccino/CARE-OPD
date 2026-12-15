# Shared environment for the control jobs; sourced by run_isambard.sh and the sbatch scripts.
# Everything (env, caches, weights, outputs, wandb state) lives inside the repo checkout, so
# clone it on scratch/project storage rather than $HOME, and nothing global is changed.
export ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export R="$ROOT/experiments/ablations"
export OUT="$R/out"
export VENV="$ROOT/.venv-isambard"

export UV_CACHE_DIR="$ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$ROOT/.cache/uv-python"
export HF_HOME="$ROOT/.cache/hf"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export PATH="$ROOT/.tools:$PATH"

# Training length (override from the environment).
export MAX_STEPS="${MAX_STEPS:-751}"          # paper's final checkpoint

# Network logging requires explicit opt-in.
export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_PROJECT="${WANDB_PROJECT:-care-opd-controls}"
export WANDB_DIR="$OUT"
export WANDB_CONFIG_DIR="$ROOT/.cache/wandb-config"
export WANDB_CACHE_DIR="$ROOT/.cache/wandb"
export WANDB_DATA_DIR="$ROOT/.cache/wandb-data"
export WANDB_ARTIFACT_DIR="$ROOT/.cache/wandb-artifacts"
