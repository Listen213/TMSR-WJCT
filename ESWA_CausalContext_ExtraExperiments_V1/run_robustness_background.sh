#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-core}"
case "$MODE" in core|full) ;; *) echo "usage: bash run_robustness_background.sh [core|full]"; exit 2;; esac
mkdir -p logs
LOG="logs/robustness_${MODE}.log"
PID="robustness_${MODE}.pid"
nohup bash "run_robustness_${MODE}.sh" > "$LOG" 2>&1 &
echo $! > "$PID"
echo "started mode=$MODE pid=$(cat "$PID") log=$LOG"
