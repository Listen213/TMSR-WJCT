#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
if [[ -f logs/r1_m1.pid ]] && kill -0 "$(cat logs/r1_m1.pid)" 2>/dev/null; then
  echo "A suite is already running; see logs/r1_m1_background.log"; exit 1
fi
nohup bash run_r1_m1.sh "$@" > logs/r1_m1_background.log 2>&1 < /dev/null &
echo $! > logs/r1_m1.pid
echo "Started PID $(cat logs/r1_m1.pid); tail -f logs/r1_m1_background.log"
