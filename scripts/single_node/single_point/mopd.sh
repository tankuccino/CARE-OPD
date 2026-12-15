#!/usr/bin/env bash
# Default to the calibrated three-teacher recipe. Pass --config mopd for the upstream recipe.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
exec python "$ROOT/care.py" train single "$@"
