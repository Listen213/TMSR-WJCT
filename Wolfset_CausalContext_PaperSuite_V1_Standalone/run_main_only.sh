#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)";cd "$ROOT"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}" NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}" PYTHONUNBUFFERED=1
python -u scripts/audit_dependencies.py
python -u scripts/verify_source.py
python -u scripts/self_test.py
python -u scripts/build_profile_cache.py
python -u scripts/validate_cache.py
for SEED in 42 43 44 45 46 47 48 49 50 51; do
  python -u scripts/build_manifest.py --seed "$SEED"
  [[ -f "outputs/seed${SEED}/encoder_wjct/model.pth" ]] || python -u scripts/train_encoder_wjct.py --seed "$SEED"
  [[ -f "outputs/seed${SEED}/sema/stream_model.pth" ]] || python -u scripts/train_sema.py --seed "$SEED"
  python -u scripts/evaluate_streaming.py --seed "$SEED"
done
python -u scripts/summarize_main_10seeds.py
