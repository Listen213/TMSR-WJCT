#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")";mkdir -p logs
if [[ -f logs/revision_all.pid ]] && kill -0 "$(cat logs/revision_all.pid)" 2>/dev/null; then
  echo "Existing revision process $(cat logs/revision_all.pid) is alive; check status first." >&2;exit 1
fi
log="logs/revision_all_$(date +%Y%m%d_%H%M%S).log"
nohup bash run_all_revision.sh "$@" > "$log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > logs/revision_all.pid
ln -sfn "$(basename "$log")" logs/revision_all_background.log
echo "Started PID $pid; tail -f logs/revision_all_background.log"
