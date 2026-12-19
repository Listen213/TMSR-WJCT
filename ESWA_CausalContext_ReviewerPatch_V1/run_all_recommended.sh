#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
bash run_eval_only.sh
bash run_component_ablation_core.sh
