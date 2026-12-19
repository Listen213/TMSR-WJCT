#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Always override malformed inherited values before importing torch/OpenMP.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONUNBUFFERED=1
mkdir -p logs
python -u -m modules.revision_all.run "$@"
