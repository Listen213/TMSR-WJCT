#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python scripts/run_noise_comparison.py --plot-only
python scripts/plot_noise_robustness.py
