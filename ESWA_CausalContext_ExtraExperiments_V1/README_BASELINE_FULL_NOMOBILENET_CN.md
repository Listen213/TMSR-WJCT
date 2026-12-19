# ESWA Baseline Full No-MobileNet 增量补丁

直接解压到：
`/root/autodl-tmp/ESWA_CausalContext_ExtraExperiments_V1/`

目的：把 ResNet18、EfficientNet-B0、CRNN 补齐到 10 seeds，并复用现有 TMSR-CE / TMSR-WJCT 10-seed 结果。不会删除或覆盖已有 MobileNetV3-Small 结果，只是在新的主表中排除它。

## 单独运行（默认 batch=256）
```bash
bash run_baseline_full_nomobilenet_background.sh
```

## 和 robustness full 同时运行（推荐 batch=128）
```bash
bash run_baseline_parallel_safe.sh
```

也可以显式指定：
```bash
ESWA_BATCH_SIZE=128 bash run_baseline_full_nomobilenet_background.sh
```

## 日志
```bash
tail -f logs/nohup_baseline_full_nomobilenet.log
```

## 最终文件
- `paper_tables/table_same_protocol_baseline_summary_nomobilenet.csv`
- `paper_tables/table_same_protocol_baseline_runs_nomobilenet.csv`
- `reports/BASELINE_FULL_NOMOBILENET_REPORT.md`

脚本会自动跳过已经存在的 seed 结果，所以 core 中已完成的 42/48/51 不会重新训练。
