#!/usr/bin/env bash
# This file is also sourced by the Slurm runner.
hf() { command "${HF_BIN:-hf}" download "$@" > /dev/null; }
fetch() {  # fetch <url> <file>: download once
  [ -s "$2" ] && return
  curl -fL --retry 3 -sS -o "$2.part" "$1"
  mv "$2.part" "$2"
}

prepare_dirs() {
  mkdir -p "$ROOT/pretrained" "$ROOT/reward_ckpts"
  [ -d "$ROOT/reward_ckpts/paddleocr" ] || cp -r "$ROOT/assets/paddleocr" "$ROOT/reward_ckpts/paddleocr"
}

download() {
  local sd="$ROOT/pretrained/stable-diffusion-3.5-medium" rc="$ROOT/reward_ckpts"
  if [ ! -f "$sd/model_index.json" ] || [ ! -s "$sd/transformer/diffusion_pytorch_model.safetensors" ]; then
    say "download: SD3.5-Medium (gated: the token's account must have accepted the licence)"
    hf stabilityai/stable-diffusion-3.5-medium \
      --exclude "sd3.5_medium.safetensors" "text_encoders/*" "*.fp16*" "*_workflow.json" "*.jpg" "*.png" \
      --local-dir "$sd"
  fi
  say "download: teachers and scorer weights (skips what is present)"
  hf quanhaol/DiffusionOPD --include "AesTeacher/*" "OCRTeacher/*" "GenEvalTeacher/*" \
    --local-dir "$ROOT/pretrained/DiffusionOPD-weights"
  hf yuvalkirstain/PickScore_v1 --include "*.json" "*.txt" "model.safetensors"
  hf laion/CLIP-ViT-H-14-laion2B-s32B-b79K --include "*.json" "*.txt"
  if [ "${1:-eval}" = train ]; then return 0; fi
  # reward_ckpts: Aesthetic MLP, Mask2Former (GenEval), HPSv2.1 and its OpenCLIP backbone
  fetch "https://github.com/christophschuhmann/improved-aesthetic-predictor/raw/refs/heads/main/sac+logos+ava1-l14-linearMSE.pth" \
    "$rc/sac+logos+ava1-l14-linearMSE.pth"
  fetch "https://download.openmmlab.com/mmdetection/v3.0/mask2former/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco_20220504_001756-c9d0c4f2.pth" \
    "$rc/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco_20220504_001756-c9d0c4f2.pth"
  hf xswu/HPSv2 HPS_v2.1_compressed.pt --local-dir "$rc"
  hf laion/CLIP-ViT-H-14-laion2B-s32B-b79K open_clip_pytorch_model.bin --local-dir "$rc"
  hf openai/clip-vit-large-patch14 --include "*.json" "*.txt" "model.safetensors"
  hf timm/vit_large_patch14_clip_224.openai open_clip_model.safetensors
  hf bert-base-uncased --include "*.json" "vocab.txt"
  hf THUDM/ImageReward ImageReward.pt med_config.json --local-dir "$HF_HOME/ImageReward"
  du -sh "$ROOT/pretrained" "$rc" "$HF_HOME" 2>/dev/null
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  set -euo pipefail
  ROOT="$(cd "$(dirname "$0")/.." && pwd)"
  export HF_HOME="${HF_HOME:-$ROOT/.cache/hf}"
  say() { printf '\n%s\n' "$*"; }
  case "${1:-}" in
    link) prepare_dirs ;;
    train|eval) prepare_dirs; download "$1" ;;
    *) echo "Usage: bash scripts/download_weights.sh link|train|eval" >&2; exit 2 ;;
  esac
fi
