#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)";cd "$ROOT"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"
SEEDS=(42 43 44 45 46 47 48 49 50 51)
RUN_NOISE="${RUN_NOISE:-1}";RUN_ABLATION="${RUN_ABLATION:-1}";RUN_SEGMENT_RANDOM="${RUN_SEGMENT_RANDOM:-1}";RUN_CONFIGURATION_CV="${RUN_CONFIGURATION_CV:-1}";RUN_RECORDING_CV="${RUN_RECORDING_CV:-1}"
mkdir -p logs outputs reports paper_tables cache manifests figures
exec > >(tee -a logs/Wolfset_PaperSuite_all.log) 2>&1
stage(){ echo;echo "================================================================================";echo "[$(date '+%F %T')] $*";echo "================================================================================"; }
stage "0/8 CONTRACT / SOURCE / CACHE"
python -u scripts/audit_dependencies.py
python -u scripts/verify_source.py
python -u scripts/self_test.py
python -u scripts/profile_model.py
python -u scripts/build_profile_cache.py
python -u scripts/validate_cache.py
stage "1/8 MAIN CONFIGURATION-DISJOINT 10 SEEDS"
for SEED in "${SEEDS[@]}";do
 echo "----- MAIN seed=$SEED -----"
 python -u scripts/build_manifest.py --seed "$SEED"
 [[ -f "outputs/seed${SEED}/encoder_wjct/model.pth" ]] || python -u scripts/train_encoder_wjct.py --seed "$SEED" | tee "logs/main_seed${SEED}_encoder.log"
 [[ -f "outputs/seed${SEED}/sema/stream_model.pth" ]] || python -u scripts/train_sema.py --seed "$SEED" | tee "logs/main_seed${SEED}_sema.log"
 python -u scripts/evaluate_streaming.py --seed "$SEED" | tee "logs/main_seed${SEED}_eval.log"
done
python -u scripts/summarize_main_10seeds.py
stage "2/8 INFERENCE-ONLY PAPER DIAGNOSTICS"
python -u scripts/evaluate_aggregation_ablation.py
python -u scripts/evaluate_class_recording_analysis.py
python -u scripts/evaluate_calibration.py
python -u scripts/evaluate_start_offset.py
python -u scripts/evaluate_early_exit.py
python -u scripts/bootstrap_recording_ci.py
python -u scripts/benchmark_latency.py
if [[ "$RUN_NOISE" == 1 ]];then stage "3/8 WAVEFORM-DOMAIN NOISE ROBUSTNESS";python -u scripts/evaluate_noise_robustness.py | tee logs/noise_robustness.log;else echo "SKIP noise";fi
if [[ "$RUN_ABLATION" == 1 ]];then stage "4/8 TRAINING / REPRESENTATION ABLATION seed48";python -u scripts/run_training_ablation.py | tee logs/training_ablation_seed48.log;else echo "SKIP ablation";fi
if [[ "$RUN_SEGMENT_RANDOM" == 1 ]];then
 stage "5/8 CLIP-RANDOM DIAGNOSTIC 10 SEEDS"
 for SEED in "${SEEDS[@]}";do python -u scripts/build_segment_random_manifest.py --seed "$SEED";[[ -f "outputs/segment_random/seed${SEED}/eval.json" ]] || python -u scripts/train_segment_random.py --seed "$SEED" | tee "logs/segment_random_seed${SEED}.log";done
 python -u scripts/summarize_segment_random.py
fi
if [[ "$RUN_CONFIGURATION_CV" == 1 ]];then
 stage "6/8 STRICT CONFIGURATION-DISJOINT 5-FOLD CV"
 python -u scripts/build_group_cv_manifests.py --kind configuration
 for FOLD in 0 1 2 3 4;do [[ -f "outputs/configuration_cv5/fold${FOLD}/eval.json" ]] || python -u scripts/train_group_cv5.py --kind configuration --fold "$FOLD" | tee "logs/configuration_cv5_fold${FOLD}.log";done
 python -u scripts/summarize_group_cv5.py --kind configuration
fi
if [[ "$RUN_RECORDING_CV" == 1 ]];then
 stage "7/8 STRICT RECORDING-DISJOINT 5-FOLD CV"
 python -u scripts/build_group_cv_manifests.py --kind recording
 for FOLD in 0 1 2 3 4;do [[ -f "outputs/recording_cv5/fold${FOLD}/eval.json" ]] || python -u scripts/train_group_cv5.py --kind recording --fold "$FOLD" | tee "logs/recording_cv5_fold${FOLD}.log";done
 python -u scripts/summarize_group_cv5.py --kind recording
fi
stage "8/8 TABLES / FIGURES / MASTER REPORT"
python -u scripts/generate_master_report.py
python -u scripts/plot_paper_figures.py
python -u scripts/audit_dependencies.py
echo "WOLFSET PAPER SUITE COMPLETE";echo "Report: $ROOT/MASTER_RESULTS.md";echo "Tables: $ROOT/paper_tables";echo "Figures: $ROOT/figures"
