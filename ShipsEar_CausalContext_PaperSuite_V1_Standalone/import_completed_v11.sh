#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="${1:-/root/autodl-tmp/SEMA_TMSR_SMHL_SOTA_ShipsEar_V11_Standalone}"
python "$ROOT/scripts/import_completed_v11.py" --source "$SRC" --overwrite
