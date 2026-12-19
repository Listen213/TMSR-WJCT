#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
if [[ -f run.pid ]] && kill -0 "$(cat run.pid)" 2>/dev/null;then echo "RUNNING PID=$(cat run.pid)";else echo "NOT RUNNING";fi
echo "--- latest stages ---";grep -E '^\[.*\] [0-9]+/8|^----- MAIN seed=|DEEPSHIP PAPER SUITE COMPLETE|SEGMENT RANDOM TEST|CV fold' logs/DeepShip_PaperSuite_all.log 2>/dev/null | tail -25 || true
echo "--- last 15 lines ---";tail -15 logs/DeepShip_PaperSuite_all.log 2>/dev/null || true
