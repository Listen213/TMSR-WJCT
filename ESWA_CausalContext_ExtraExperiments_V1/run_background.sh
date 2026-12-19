#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-core}"
if [[ "$MODE" != "core" && "$MODE" != "full" ]]; then echo "usage: bash run_background.sh [core|full]";exit 2;fi
nohup bash "run_${MODE}.sh" > "logs/nohup_${MODE}.log" 2>&1 &
echo $! > run.pid
echo "started PID=$(cat run.pid), log=logs/nohup_${MODE}.log"
