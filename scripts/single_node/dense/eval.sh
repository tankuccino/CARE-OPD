#!/usr/bin/env bash
# Usage: eval.sh CHECKPOINT OUTPUT [DATASET] [extra care.py eval options]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
ckpt="${1:?Pass the checkpoint directory or base}"
out="${2:?Pass the output directory}"
ds="${3:-drawbench}"
shift 2
if (( $# )); then shift; fi
exec python "$ROOT/care.py" eval "$ckpt" --output "$out" --dataset "$ds" --save-images "$@"
