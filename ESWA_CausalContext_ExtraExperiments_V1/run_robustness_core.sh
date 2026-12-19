#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
python -u scripts/verify_robustness_patch.py
python -u scripts/run_wjct_robustness.py --mode core
python -u scripts/summarize_robustness.py --mode core
echo "CORE ROBUSTNESS COMPLETE"
