#!/usr/bin/env bash
cd "$(dirname "$0")" || exit 1
if [[ -f run.pid ]];then P=$(cat run.pid);if kill -0 "$P" 2>/dev/null;then kill "$P";echo "sent TERM to PID $P";else echo "PID $P not running";fi;else echo "run.pid missing";fi
