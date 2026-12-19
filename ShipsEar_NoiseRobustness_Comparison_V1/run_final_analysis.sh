#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo '===== 1/9 Path and checkpoint audit ====='
python scripts/verify_paths.py

echo
echo '===== 2/9 Reuse or complete noisy-condition results (inference only if needed) ====='
python scripts/run_noise_comparison.py

echo
echo '===== 3/9 Re-evaluate WJCT seed 42 to verify cached metrics ====='
python scripts/verify_wjct_cached_results.py

echo
echo '===== 4/9 Evaluate exact checkpoints on clean test reference (no training) ====='
python scripts/evaluate_clean_reference.py

echo
echo '===== 5/9 Audit noise-cache/test-subset alignment ====='
python scripts/audit_noise_protocol.py

echo
echo '===== 6/9 Generate original robustness figures ====='
python scripts/plot_noise_robustness.py

echo
echo '===== 7/9 Class-wise noise error diagnostic (selected SNRs; inference only) ====='
python scripts/evaluate_noise_classwise.py

echo
echo '===== 8/9 Paired statistics, degradation analysis, heatmaps and final report ====='
python scripts/finalize_noise_analysis.py

echo
echo '===== 9/9 Final artifact completeness audit ====='
python scripts/check_final_artifacts.py

echo
echo '===== ALL FINAL ROBUSTNESS ANALYSES COMPLETED ====='
echo "Figures: $(pwd)/figures"
echo "Tables:  $(pwd)/paper_tables"
echo "Reports: $(pwd)/reports"
