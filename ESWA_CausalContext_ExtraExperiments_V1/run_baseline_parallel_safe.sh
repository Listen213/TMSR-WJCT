#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Safer default when robustness full is running on the same 24-GB GPU.
export ESWA_BATCH_SIZE="${ESWA_BATCH_SIZE:-128}"
exec bash run_baseline_full_nomobilenet_background.sh
