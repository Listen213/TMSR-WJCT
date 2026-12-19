#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
export ESWA_BATCH_SIZE="${ESWA_BATCH_SIZE:-256}"
LOG="logs/nohup_baseline_full_nomobilenet.log"
PID="baseline_full_nomobilenet.pid"
nohup bash run_baseline_full_nomobilenet.sh > "$LOG" 2>&1 &
echo $! > "$PID"
echo "started baseline-full-no-mobilenet pid=$(cat "$PID") batch=${ESWA_BATCH_SIZE} log=$LOG"
