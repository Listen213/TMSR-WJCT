#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
cd "$(dirname "$0")"
mkdir -p logs
export PYTHONUNBUFFERED=1
python -u -m modules.r1_m1.run "$@" 2>&1 | tee "logs/r1_m1_$(date +%Y%m%d_%H%M%S).log"
