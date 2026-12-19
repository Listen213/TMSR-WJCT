#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python scripts/self_test.py
python scripts/prepare_data.py
python scripts/audit_protocol.py
python scripts/import_existing_checkpoints.py
python scripts/train_component_ablation.py
python scripts/train_reference_tmsr.py
python scripts/train_modern_baselines.py
python scripts/train_component_ablation.py --seeds 48 --audit-dir training_cost_audit
python scripts/benchmark_hardware.py
python scripts/evaluate_calibration.py
python scripts/summarize_final.py
