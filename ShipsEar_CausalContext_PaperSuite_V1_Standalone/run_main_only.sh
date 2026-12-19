#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)";cd "$ROOT"
SEEDS=(42 43 44 45 46 47 48 49 50 51)
python scripts/build_profile_cache.py
for SEED in "${SEEDS[@]}"; do
 python scripts/build_manifest.py --seed "$SEED"
 [[ -f "outputs/seed${SEED}/encoder_wjct/model.pth" ]] || python scripts/train_encoder_wjct.py --seed "$SEED"
 [[ -f "outputs/seed${SEED}/sema/stream_model.pth" ]] || python scripts/train_sema.py --seed "$SEED"
 python scripts/evaluate_streaming.py --seed "$SEED"
done
python scripts/summarize_main_10seeds.py
