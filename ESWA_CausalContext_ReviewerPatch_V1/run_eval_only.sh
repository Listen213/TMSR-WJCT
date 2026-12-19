#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs paper_tables reports
python -u scripts/self_test.py
python -u scripts/inventory.py
python -u scripts/collect_existing_results.py || echo "WARN: server source results not fully available; packaged snapshots will still be used."
python -u scripts/build_reviewer_safe_tables.py
python -u scripts/benchmark_cpu.py
