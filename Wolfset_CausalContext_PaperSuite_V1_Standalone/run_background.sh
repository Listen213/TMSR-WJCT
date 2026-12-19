#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)";cd "$ROOT";MODE="${1:-shared}"
mkdir -p logs
if [[ "$MODE" != "shared" && "$MODE" != "solo" ]]; then echo "Usage: ./run_background.sh [shared|solo]"; exit 2; fi
if [[ -f run.pid ]] && kill -0 "$(cat run.pid)" 2>/dev/null;then echo "Already running PID $(cat run.pid)";exit 1;fi
if [[ "$MODE" == "shared" ]];then FRAC="${GPU_MEMORY_FRACTION:-0.45}";BS="${PAPER_SUITE_BATCH_SIZE:-128}";else FRAC="${GPU_MEMORY_FRACTION:-0.90}";BS="${PAPER_SUITE_BATCH_SIZE:-256}";fi
nohup env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" GPU_MEMORY_FRACTION="$FRAC" PAPER_SUITE_BATCH_SIZE="$BS" PYTHONUNBUFFERED=1 bash ./run_all_paper_experiments.sh > logs/nohup_console.log 2>&1 &
echo $! > run.pid
echo "Wolfset PaperSuite started in background: PID=$(cat run.pid) mode=$MODE GPU_MEMORY_FRACTION=$FRAC batch=$BS"
echo "Progress: ./status.sh   or   tail -f logs/Wolfset_PaperSuite_all.log"
