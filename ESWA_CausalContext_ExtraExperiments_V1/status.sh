#!/usr/bin/env bash
cd "$(dirname "$0")"
if [[ -f run.pid ]]; then PID=$(cat run.pid); if kill -0 "$PID" 2>/dev/null; then echo "RUNNING PID=$PID"; else echo "NOT RUNNING (old PID=$PID)"; fi; else echo "no run.pid"; fi
find paper_tables reports -maxdepth 1 -type f -printf '%TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | sort | tail -20
