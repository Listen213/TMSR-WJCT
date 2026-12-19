#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
python "$ROOT/scripts/check_final_artifacts.py"
NAME="$(basename "$ROOT")"
PARENT="$(dirname "$ROOT")"
OUT="${1:-$PARENT/${NAME}_FINAL.zip}"
mkdir -p "$(dirname "$OUT")"
rm -f "$OUT"
cd "$PARENT"
# Package source, results, tables, reports and figures. Rebuildable feature caches and bytecode are excluded.
zip -qr "$OUT" "$NAME" \
  -x "$NAME/cache/*.pt" \
     "$NAME/**/__pycache__/*" \
     "$NAME/**/*.pyc" \
     "$NAME/.DS_Store"
echo "[PACKAGED] $OUT"
ls -lh "$OUT"
