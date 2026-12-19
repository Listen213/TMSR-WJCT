#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
mkdir -p logs outputs reports paper_tables

echo "[INFO] Baseline full (NO MobileNetV3-Small)"
echo "[INFO] ESWA_BATCH_SIZE=${ESWA_BATCH_SIZE:-256}"
python -u scripts/self_test.py
python -u scripts/verify_paths.py

for d in shipsear deepship wolfset; do
  echo "===== ${d}: ResNet18 / EfficientNet-B0 / CRNN, 10 seeds ====="
  python -u scripts/run_baselines.py --dataset "$d" --mode full \
    --models resnet18 efficientnet_b0 crnn \
    2>&1 | tee "logs/${d}_baselines_full_nomobilenet.log"

  echo "===== ${d}: reuse/copy TMSR-CE, 10 seeds ====="
  python -u scripts/run_baselines.py --dataset "$d" --mode full \
    --models tmsr_ce \
    2>&1 | tee "logs/${d}_tmsr_ce_reuse_full.log"
done

python -u scripts/summarize_baselines_nomobilenet.py 2>&1 | tee logs/baseline_summary_nomobilenet.log
python -u scripts/build_baseline_nomobilenet_report.py 2>&1 | tee logs/baseline_nomobilenet_report.log

echo "FULL BASELINE NO-MOBILENET COMPLETE"
