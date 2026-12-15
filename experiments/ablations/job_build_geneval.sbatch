#!/bin/bash
# Compiles mmcv 2.1.0 with CUDA ops for Hopper (sm_90) into the env, then loads the GenEval
# scorer (Mask2Former + CLIP) on the GPU. On success writes $VENV/.geneval_ready; without it
# the eval jobs still run and save GenEval images unscored (job_eval.sbatch).
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=72
#SBATCH --time=02:00:00
set -uo pipefail
source "$ROOT/experiments/ablations/env.sh"
export VIRTUAL_ENV="$VENV" PATH="$VENV/bin:$PATH"
export HF_HUB_OFFLINE=1
echo "===== $(hostname) | build mmcv for GenEval | $(date) ====="
if [ -f "$VENV/.geneval_ready" ]; then echo "already built"; exit 0; fi

# A CUDA 12.x toolkit (nvcc) matching torch's cu126, and a gcc it accepts, from the module system.
if ! type module >/dev/null 2>&1; then
  for f in /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash /opt/cray/pe/lmod/lmod/init/bash; do
    [ -f "$f" ] && source "$f" && break
  done
fi
echo "--- modules offering cuda/gcc:"; module -t avail 2>&1 | grep -iE "cuda|gcc|nvhpc" | head -30
for m in gcc-native/12.3 gcc-native gcc/12; do module load "$m" 2>/dev/null && break; done
if ! command -v nvcc >/dev/null; then
  for m in cuda/12.6 cudatoolkit/24.11_12.6 cudatoolkit/12.6 cudatoolkit cuda; do
    module load "$m" 2>/dev/null && command -v nvcc >/dev/null && break
  done
fi
if ! command -v nvcc >/dev/null; then
  for d in /usr/local/cuda-12.6 /usr/local/cuda-12 /usr/local/cuda /opt/nvidia/hpc_sdk/Linux_aarch64/*/cuda/12.6; do
    [ -x "$d/bin/nvcc" ] && export PATH="$d/bin:$PATH" && break
  done
fi
command -v nvcc >/dev/null || { echo "[FAILED] no nvcc found: GenEval will be saved unscored"; exit 1; }
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
nvcc --version | tail -2; gcc --version | head -1; echo "CUDA_HOME=$CUDA_HOME"

export MMCV_WITH_OPS=1 FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="9.0" MAX_JOBS="${SLURM_CPUS_PER_TASK:-32}"
time uv pip install --no-build-isolation --no-deps "$ROOT/.cache/src/mmcv-2.1.0" 2>&1 | tail -20

cd "$ROOT"
python -W ignore - <<'EOF' && touch "$VENV/.geneval_ready"
import numpy as np, torch
from mmcv.ops import nms
b = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60.]], device="cuda")
print("mmcv nms on cuda:", nms(b, torch.tensor([.9, .8, .7], device="cuda"), 0.5)[1].tolist())
from care_opd.rewards.scorers import multi_score
score = multi_score("cuda", {"geneval": 1.0})
img = torch.rand(1, 3, 512, 512)
meta = [{"tag": "single_object", "include": [{"class": "dog", "count": 1}], "prompt": "a photo of a dog"}]
print("geneval on a noise image:", score(img, ["a photo of a dog"], meta, only_strict=False)[0]["geneval"])
print("GENEVAL_READY")
EOF
[ -f "$VENV/.geneval_ready" ] && echo "===== GenEval scorer ready | $(date) =====" || { echo "[FAILED] GenEval scorer check"; exit 1; }
