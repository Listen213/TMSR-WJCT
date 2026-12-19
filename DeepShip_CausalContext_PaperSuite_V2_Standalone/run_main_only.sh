#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")";export PYTHONUNBUFFERED=1;mkdir -p logs outputs reports paper_tables cache manifests
python scripts/audit_dependencies.py;python scripts/verify_source.py;python scripts/self_test.py;python scripts/build_profile_cache.py
for S in 42 43 44 45 46 47 48 49 50 51;do python scripts/build_manifest.py --seed "$S";[[ -f "outputs/seed${S}/encoder_wjct/model.pth" ]] || python scripts/train_encoder_wjct.py --seed "$S";[[ -f "outputs/seed${S}/sema/stream_model.pth" ]] || python scripts/train_sema.py --seed "$S";python scripts/evaluate_streaming.py --seed "$S";done
python scripts/summarize_main_10seeds.py
