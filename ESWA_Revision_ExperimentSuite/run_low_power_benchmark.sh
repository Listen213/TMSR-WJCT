#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p reports/revision_low_power
python -u -m modules.revision_all.hardware --out reports/revision_low_power "$@" 2>&1 | tee reports/revision_low_power/benchmark.log
