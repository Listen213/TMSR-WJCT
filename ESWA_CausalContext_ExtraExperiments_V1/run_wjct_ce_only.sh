#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}";export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
python -u scripts/verify_paths.py
for d in shipsear deepship wolfset; do python -u scripts/run_ce_multiseed.py --dataset "$d" 2>&1 | tee "logs/${d}_ce10.log"; done
python -u scripts/summarize_wjct_ce.py | tee logs/wjct_ce_summary.log
python -u scripts/build_final_report.py | tee logs/final_report.log
