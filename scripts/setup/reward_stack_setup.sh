#!/bin/bash
# =============================================================================
# Reward stack setup for DiffusionOPD on the cluster (aarch64 / H200).
# RUN ON A COMPUTE NODE (compiles CUDA ops; login node will SIGKILL heavy work):
#   srun --account=YOUR_ACCOUNT --partition=workq --nodes=1 --gres=gpu:4 \
#        --cpus-per-task=64 --time=02:00:00 --pty bash
#   bash scripts/setup/reward_stack_setup.sh
#
# Rewards used by MOPD (configs/dense.py:mopd) -> pickscore, ocr, geneval.
# They load IN-PROCESS during training, so they must live in the TRAINING env
# (training-env) UNLESS service-ized.
#
# ⚠️ ISOLATION WARNING: paddleocr / mmcv tend to pin numpy<2 + opencv, which can
# DOWNGRADE training-env's numpy 2.2.6 and break torch 2.10. Do NOT blindly install
# into training-env. Recommended: test in a CLONE first (Phase A), verify the torch
# stack still imports, then decide in-process vs service. This script defaults to
# a separate env `opd_reward` to keep training-env pristine.
# =============================================================================
set -uo pipefail
CONDA=/path/to/miniconda3
source "$CONDA/etc/profile.d/conda.sh"
REPO=/path/to/code
cd "$REPO"

# ---------------------------------------------------------------------------
# Phase 0 — pickscore / clip (pure HF, NO compile). Safe in training-env.
#   These three are already being pre-cached; re-running is idempotent.
# ---------------------------------------------------------------------------
phase0_pickscore() {
  conda activate training-env
  export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HOME=/path/to/.cache/huggingface
  huggingface-cli download yuvalkirstain/PickScore_v1
  huggingface-cli download laion/CLIP-ViT-H-14-laion2B-s32B-b79K
  huggingface-cli download openai/clip-vit-large-patch14
  echo "[phase0] pickscore/clip cached"
}

# ---------------------------------------------------------------------------
# Phase A — make an isolated reward env (clone of training-env) to protect training
# ---------------------------------------------------------------------------
make_reward_env() {
  conda create -y -n opd_reward --clone training-env
  echo "[phaseA] cloned training-env -> opd_reward"
}

# ---------------------------------------------------------------------------
# Phase 1 — OCR reward (PaddleOCR on CPU; aarch64 GPU paddle wheel does NOT exist)
# ---------------------------------------------------------------------------
phase1_ocr() {
  conda activate opd_reward
  pip install paddlepaddle==3.0.0          # CPU build; 3.0.0 imports OK on aarch64 (2.6.2 SEGFAULTS)
  pip install paddleocr==2.9.1 python-Levenshtein
  python - <<'PY'
import paddle, paddleocr; print("paddle", paddle.__version__, "ocr", paddleocr.__version__)
PY
  echo "[phase1] OCR (CPU paddle) installed — VERIFY numpy/torch still ok:"
  python -c "import numpy,torch;print('numpy',numpy.__version__,'torch',torch.__version__,'cuda',torch.cuda.is_available())"
}

# ---------------------------------------------------------------------------
# Phase 2 — GenEval reward (mmcv source build + mmdet). HIGHEST RISK on aarch64.
#   mmcv 1.x vs torch 2.10 may not compile; if it fails, try mmcv-full==1.7.x or
#   pin a CUDA arch, or fall back to running GenEval as a service in its own env.
# ---------------------------------------------------------------------------
phase2_geneval() {
  conda activate opd_reward
  module load cuda/12.6 gcc-native/12.3 2>/dev/null || true
  export MAX_JOBS=32 MMCV_WITH_OPS=1 FORCE_CUDA=1
  export TORCH_CUDA_ARCH_LIST="9.0"        # Hopper (H200)
  pip install -U openmim
  # KEY: --no-build-isolation so mmcv's setup.py can see torch (CUDA-arch detection).
  # Without it, BOTH mmcv 1.x and 2.x fail at "getting requirements to build wheel".
  pip install "mmcv==2.1.0" --no-build-isolation
  pip install "mmdet==3.3.0"
  pip install open-clip-torch clip-benchmark
  # Genuine mmdet-3.x mask2former ckpt (3.x format of the SAME model as geneval's 2.x
  # 743b7d99 -> identical results). The 2.x ckpt name-remaps clean but is semantically
  # wrong after mmdet's refactor (0 detections). gen_eval.py already points at c9d0c4f2.
  mim download mmdet --config mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco --dest "$REPO/reward_ckpts"
  echo "[phase2] verify: python -m care_opd.rewards.gen_eval   (giraffe+stop-sign test -> non-zero Score)"
}

# ---------------------------------------------------------------------------
case "${1:-help}" in
  phase0) phase0_pickscore ;;
  envA)   make_reward_env ;;
  phase1) phase1_ocr ;;
  phase2) phase2_geneval ;;
  all)    phase0_pickscore; make_reward_env; phase1_ocr; phase2_geneval ;;
  *) echo "usage: $0 {phase0|envA|phase1|phase2|all}"; echo "run on a COMPUTE NODE; see header.";;
esac
