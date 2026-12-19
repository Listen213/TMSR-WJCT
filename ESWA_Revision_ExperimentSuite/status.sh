#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -f logs/r1_m1.pid ]] && kill -0 "$(cat logs/r1_m1.pid)" 2>/dev/null; then echo "RUNNING $(cat logs/r1_m1.pid)"; else echo "No recorded running process (check completion summary/log)"; fi
if [[ -f logs/r1_m1_background.log ]]; then tail -n 25 logs/r1_m1_background.log; fi
