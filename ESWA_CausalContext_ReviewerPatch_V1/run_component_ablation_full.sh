#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python -u scripts/self_test.py
python -u scripts/train_component_ablation.py --mode full
python -u scripts/summarize_component_ablation.py
