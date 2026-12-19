# TMSR-WJCT: Ultra-lightweight online context learning for anytime underwater acoustic target recognition

This repository contains the model implementations, acoustic preprocessing, training and evaluation programs, reproducibility configurations, split manifests, and numerical tables for TMSR-WJCT. UATFSN and LHK-Net are architecture-guided reimplementations using the common 3-second front-end rather than the original authors' code.

## Layout

| Directory | Contents |
| --- | --- |
| `ShipsEar_CausalContext_PaperSuite_V1_Standalone` | ShipsEar original fixed-test suite and original data preparation |
| `DeepShip_CausalContext_PaperSuite_V2_Standalone` | DeepShip vessel-grouped training |
| `Wolfset_CausalContext_PaperSuite_V1_Standalone` | Wolfset-M4 configuration-grouped training |
| `ESWA_CausalContext_ExtraExperiments_V1` | generic baselines, CE and robustness comparisons |
| `ESWA_CausalContext_ReviewerPatch_V1` | original objective ablations |
| `ESWA_CausalContext_FinalReviewerExperiments_V1_Standalone` | UATFSN/LHK-Net, reference training, calibration and hardware profiling |
| `ShipsEar_NoiseRobustness_Comparison_V1` | waveform-noise evaluation |
| `ESWA_Revision_ExperimentSuite` | revised strict protocol, matched factorial, heads, GRU, deletion and calibration |
| `results` | archived numerical tables, strict split manifests, and latency measurements |

The primary revised ShipsEar protocol is recording-disjoint (56 training, 14 validation and the fixed 20 test recordings; ten seeds). The original clip-validation protocol remains available for reproducibility of the earlier ancillary analyses only. DeepShip and Wolfset retain their vessel-name and configuration groups, respectively.

## Environment and data

Use Python 3.10 or 3.11 with PyTorch and the corresponding torchvision/torchaudio builds. Install the CUDA builds appropriate to your own system before installing remaining dependencies with `pip install -r requirements.txt`. Training was performed with a CUDA GPU; CPU benchmarking can be run separately.

Obtain the three datasets from their official distributors under their respective terms. Keep raw data, generated feature caches, training checkpoints and logs locally (these are not distributed here). The expected directory names are `ShipsEar`, `DeepShip` and `Wolfset`.

From a fresh checkout, run:

```bash
python configure_paths.py --data-root /absolute/path/to/datasets
```

The helper updates the original AutoDL paths for this checkout. Run each project from its own directory. Review the dataset paths in its configuration file; all original model schedules and split settings remain unchanged.

## Original training and evaluation

```bash
cd ShipsEar_CausalContext_PaperSuite_V1_Standalone
bash run_all_paper_experiments.sh
cd ../DeepShip_CausalContext_PaperSuite_V2_Standalone
bash run_all_paper_experiments.sh
cd ../Wolfset_CausalContext_PaperSuite_V1_Standalone
bash run_all_paper_experiments.sh
cd ../ESWA_CausalContext_ExtraExperiments_V1
bash run_wjct_ce_only.sh
bash run_baseline_full_nomobilenet.sh
bash run_robustness_full.sh
cd ../ESWA_CausalContext_ReviewerPatch_V1
bash run_component_ablation_full.sh
cd ../ESWA_CausalContext_FinalReviewerExperiments_V1_Standalone
bash run_reproduction.sh
cd ../ShipsEar_NoiseRobustness_Comparison_V1
bash run_all.sh
cd ..
```

Some evaluation suites expect previously generated caches and checkpoints. Run the preceding training steps first, or restore matching checkpoints locally from the original experiment environment. The archived aggregate results are separate from executable run state and do not stand in for checkpoints.

## Revised experiments

```bash
cd ESWA_Revision_ExperimentSuite
bash self_test.sh
bash self_test_revision.sh
bash run_r1_m1.sh --phase inventory
bash run_all_revision.sh --inventory
bash run_r1_m1.sh --phase all --ce-cohort robustness
bash run_all_revision.sh --run-tag revision_v1
```

The revision suite uses strict ShipsEar partitions as the primary estimate. R1 trajectory reconstruction uses the robustness CE cohort on DeepShip and Wolfset, separately from original archived endpoint comparisons. Checkpoint-specific archived metrics and context identities are checked before aggregation. For a documented DeepShip seed-50 robustness-CE numerical replay difference, the runner accepts the exact recorded successful replay only when manifest and context hashes also match; the original reference remains unchanged. Outputs from a new run may differ from the supplied numerical tables because of hardware and numerical nondeterminism. Use a distinct run tag for subset/smoke runs.

To benchmark forward latency on a local CPU (Linux, macOS or Windows):

```bash
python -m modules.revision_all.hardware --out reports/revision_low_power --devices cpu --role local_CPU
```

The benchmark uses synthetic 3-second feature inputs, batch size one and the same model architecture; it does not measure the entire signal processing pipeline.

## Reported results

The `results/revision` directory contains the aggregate and seed-level numerical tables used in the revised manuscript and exact strict ShipsEar split manifests; the `results/original` directory contains the original study's aggregate tables. The laptop CSV contains actual CPU forward-pass measurements. The data-processing and training scripts regenerate the model checkpoints and intermediate predictions from the datasets.

The repository includes academic implementations. Dataset distribution and third-party components are governed by their respective original terms.
