#!/usr/bin/env bash
cd "$(dirname "$0")"
LOG=$(ls -t logs/nohup_*.log logs/*_baselines_*.log logs/*_ce10.log 2>/dev/null | head -1 || true)
if [[ -z "$LOG" ]]; then echo "no log yet";exit 0;fi
echo "==> $LOG";tail -80 "$LOG"
