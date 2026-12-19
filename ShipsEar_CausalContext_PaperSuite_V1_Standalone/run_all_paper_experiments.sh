#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
export PYTHONUNBUFFERED=1
SEEDS=(42 43 44 45 46 47 48 49 50 51)
OLD_V11="${OLD_V11:-/root/autodl-tmp/SEMA_TMSR_SMHL_SOTA_ShipsEar_V11_Standalone}"
RUN_HEAVY="${RUN_HEAVY:-1}"
RUN_NOISE="${RUN_NOISE:-1}"
RUN_ABLATION="${RUN_ABLATION:-1}"

mkdir -p logs outputs reports paper_tables cache manifests figures
exec > >(tee -a logs/PaperSuite_all.log) 2>&1

echo "=== 0. CONTRACT / SOURCE / CACHE ==="
python scripts/audit_dependencies.py
python scripts/verify_source.py
python scripts/self_test.py
python scripts/profile_model.py
python scripts/build_profile_cache.py

echo "=== 1. OPTIONAL ONE-TIME IMPORT OF COMPLETED V11 42-51 ==="
if [[ -d "$OLD_V11" ]]; then
  python scripts/import_completed_v11.py --source "$OLD_V11" --overwrite || true
else
  echo "Old V11 not found: $OLD_V11 ; missing seeds will be rebuilt from raw ShipsEar."
fi

echo "=== 2. OFFICIAL FIXED RECORDING-DISJOINT MAIN 10 SEEDS ==="
for SEED in "${SEEDS[@]}"; do
  echo "----- MAIN seed=$SEED -----"
  python scripts/build_manifest.py --seed "$SEED"
  if [[ ! -f "outputs/seed${SEED}/encoder_wjct/model.pth" ]]; then
    python scripts/train_encoder_wjct.py --seed "$SEED" | tee "logs/main_seed${SEED}_encoder.log"
  else
    echo "REUSE encoder seed $SEED"
  fi
  if [[ ! -f "outputs/seed${SEED}/sema/stream_model.pth" ]]; then
    python scripts/train_sema.py --seed "$SEED" | tee "logs/main_seed${SEED}_sema.log"
  else
    echo "REUSE SEMA ablation seed $SEED"
  fi
  python scripts/evaluate_streaming.py --seed "$SEED" | tee "logs/main_seed${SEED}_eval.log"
done
python scripts/summarize_main_10seeds.py

echo "=== 3. INFERENCE-ONLY PAPER DIAGNOSTICS ==="
python scripts/evaluate_aggregation_ablation.py
python scripts/evaluate_class_recording_analysis.py
python scripts/evaluate_calibration.py
python scripts/evaluate_start_offset.py
python scripts/evaluate_early_exit.py
python scripts/bootstrap_recording_ci.py
python scripts/benchmark_latency.py

if [[ "$RUN_NOISE" == "1" ]]; then
  echo "=== 4. SYNTHETIC WAVEFORM-NOISE ROBUSTNESS ==="
  python scripts/build_noisy_test_caches.py
  python scripts/evaluate_noise_robustness.py
fi

if [[ "$RUN_ABLATION" == "1" ]]; then
  echo "=== 5. TRAINING / REPRESENTATION ABLATION (seed48) ==="
  python scripts/run_training_ablation.py | tee logs/training_ablation_seed48.log
fi

if [[ "$RUN_HEAVY" == "1" ]]; then
  echo "=== 6. SEGMENT-RANDOM DIAGNOSTIC 10 SEEDS ==="
  for SEED in "${SEEDS[@]}"; do
    python scripts/build_segment_random_manifest.py --seed "$SEED"
    python scripts/train_segment_random.py --seed "$SEED" | tee "logs/segment_random_seed${SEED}.log"
  done
  python scripts/summarize_segment_random.py

  echo "=== 7. STRICT RECORDING-DISJOINT 5-FOLD CV ==="
  python scripts/build_recording_cv_manifests.py
  for FOLD in 0 1 2 3 4; do
    python scripts/train_recording_cv5.py --fold "$FOLD" | tee "logs/recording_cv5_fold${FOLD}.log"
  done
  python scripts/summarize_recording_cv5.py
fi

echo "=== 8. PAPER TABLES / FIGURES / MASTER REPORT ==="
python scripts/generate_master_report.py
python scripts/plot_paper_figures.py
python scripts/audit_dependencies.py

echo "================================================================================"
echo "SHIPSEAR PAPER SUITE COMPLETE"
echo "Main report : $ROOT/MASTER_RESULTS.md"
echo "Tables      : $ROOT/paper_tables/"
echo "Figures     : $ROOT/figures/"
echo "JSON reports: $ROOT/reports/"
echo "================================================================================"
