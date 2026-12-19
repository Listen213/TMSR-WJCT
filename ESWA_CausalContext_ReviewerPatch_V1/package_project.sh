#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-/root/autodl-tmp/ESWA_CausalContext_ReviewerPatch_V1_FINAL.zip}"
python -u scripts/build_reviewer_safe_tables.py || true
cd ..
zip -qr "$OUT" ESWA_CausalContext_ReviewerPatch_V1 -x '*/__pycache__/*' '*.pyc' '*/outputs/*/model.pth'
echo "PACKAGED: $OUT"
