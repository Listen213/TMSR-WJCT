#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
mkdir -p logs outputs reports paper_tables
python -u scripts/self_test.py
python -u scripts/verify_paths.py
for d in shipsear deepship wolfset; do
  python -u scripts/run_ce_multiseed.py --dataset "$d" 2>&1 | tee "logs/${d}_ce10.log"
done
python -u scripts/summarize_wjct_ce.py 2>&1 | tee logs/wjct_ce_summary.log
for d in shipsear deepship wolfset; do
  python -u scripts/run_baselines.py --dataset "$d" --mode core 2>&1 | tee "logs/${d}_baselines_core.log"
done
python -u scripts/summarize_baselines.py 2>&1 | tee logs/baseline_summary.log
python -u scripts/build_final_report.py 2>&1 | tee logs/final_report.log
echo "CORE ESWA SUPPLEMENT COMPLETE"
