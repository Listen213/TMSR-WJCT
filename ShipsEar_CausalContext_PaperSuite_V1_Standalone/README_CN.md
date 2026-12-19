# ShipsEar_CausalContext_PaperSuite_V1_Standalone

这是 ShipsEar 的**论文收口工程**。目标不是继续发明 V12/V13，而是把当前已经稳定的超轻量短块感知 + 因果长时证据累积主线，按论文可能需要的实验一次跑完整。

## 1. 独立性

正式运行数据依赖只有：

```text
/root/autodl-tmp/ShipsEar
```

旧 V11 工程仅允许通过 `import_completed_v11.sh` **一次性复制**已经完成的 42–51 checkpoint / manifest / log。复制后本工程没有 symlink，也不再依赖旧目录；旧目录可删除。

如果旧 V11 已删除，`run_all_paper_experiments.sh` 会从原始 ShipsEar 自动重训缺失结果。

## 2. 冻结的论文主方法

主方法固定为：

```text
3 s waveform
  -> waveform z-score
  -> 128-bin Mel power spectrogram
  -> log1p + per-clip z-score
  -> TMSR encoder (177,377 params)
  -> 5-class logits every 3 s
  -> causal cumulative-logit mean
  -> anytime decision at 3/6/9/.../30 s
```

**SEMA learned gate 不再作为论文主方法。** 它保留在工程里作为 learned aggregation ablation。

这样主部署只有 177,377 参数，不需要额外的 gate 参数；每来一个新 3 s 块只需要一次 TMSR forward 和常数级状态更新。

## 3. 主协议

### A. SMHL-compatible fixed recording-disjoint test

固定 20 条测试 recording：

- A: 28, 74, 75, 94
- B: 26, 29, 51, 70
- C: 8, 10, 12, 14, 54, 62
- D: 19, 23, 25
- E: 83, 89, 91

其余 70 条 recording 的 clip 按 15% clip-level validation 与训练集划分，以兼容既有 SMHL 代码协议。

主随机种子固定：

```text
42 43 44 45 46 47 48 49 50 51
```

### B. 5-fold strict recording-disjoint CV

额外提供 5 折 recording-level CV：train / val / test 的 recording 完全不重叠，用于验证固定 20-recording test 不是偶然。

### C. Segment-random diagnostic

全部 3 s clips 做 70/15/15 stratified random split，同一 recording 会进入 train/val/test。

**该结果只用于说明 segment-random 协议会造成何种性能膨胀，不允许与 recording-disjoint 主结果当作同条件比较。**

## 4. 一键执行的实验

`run_all_paper_experiments.sh` 默认执行：

1. 数据/依赖/参数 contract 自检；
2. 从 raw ShipsEar 重建 Mel power cache；
3. 自动导入旧 V11 42–51 已完成 checkpoint（若目录存在）；
4. 官方固定 recording-disjoint 主实验 42–51；
5. 3/6/9/.../30 s causal context curve；
6. aggregation ablation：current / cumulative logit mean / probability mean / median / majority vote / EMA / max-confidence / SEMA；
7. 类别级、confusion matrix、recording-level error；
8. calibration (ECE/Brier)；
9. 30 s 起始偏移鲁棒性；
10. anytime early-exit latency/accuracy；
11. recording-cluster bootstrap CI；
12. waveform-domain white / pink / impulsive noise robustness，SNR = 20/10/5/0 dB；
13. seed48 training ablation：CE / CBJS / TJCT / WJCT / WJCT without std evidence；
14. segment-random 42–51 十种子；
15. strict recording-disjoint 5-fold CV；
16. complexity / MAC / hardware latency；
17. 自动生成 paper tables、figures、MASTER_RESULTS.md。

## 5. AutoDL 直接运行

把 ZIP 放到 `/root/autodl-tmp/`：

```bash
cd /root/autodl-tmp
rm -rf ShipsEar_CausalContext_PaperSuite_V1_Standalone
unzip -o ShipsEar_CausalContext_PaperSuite_V1_Standalone.zip
cd ShipsEar_CausalContext_PaperSuite_V1_Standalone
chmod +x *.sh scripts/*.py
```

如果旧 V11 目录还在，建议先显式复制一次：

```bash
./import_completed_v11.sh /root/autodl-tmp/SEMA_TMSR_SMHL_SOTA_ShipsEar_V11_Standalone
```

然后完整运行：

```bash
./run_all_paper_experiments.sh | tee paper_suite_console.log
```

脚本本身还会写：

```text
logs/PaperSuite_all.log
```

如果只想先复核主 10 seeds：

```bash
./run_main_only.sh | tee main_only.log
```

## 6. 可选开关

完整脚本默认全部执行。若只想暂时跳过重训练较多的 segment-random + 5-fold CV：

```bash
RUN_HEAVY=0 ./run_all_paper_experiments.sh
```

跳过噪声：

```bash
RUN_NOISE=0 ./run_all_paper_experiments.sh
```

跳过训练机制消融：

```bash
RUN_ABLATION=0 ./run_all_paper_experiments.sh
```

后续再次运行会自动复用已经存在的 checkpoint。

## 7. 输出位置

最终重点看：

```text
MASTER_RESULTS.md
paper_tables/
figures/
reports/
```

主要表包括：

```text
table_main_10seed_runs.csv
table_context_curve_10seed.csv
table_aggregation_ablation_summary.csv
table_training_ablation_seed48.csv
table_noise_summary.csv
table_segment_random_runs.csv
table_recording_cv5.csv
table_per_class_summary.csv
table_per_recording_all_runs.csv
table_recording_bootstrap_ci.csv
table_start_offset_summary.csv
table_early_exit_summary.csv
```

## 8. 论文表述边界

必须坚持：

- SMHL published 70.31% 是 **3 s**；我们的 long-context 结果使用更长观察时间。
- 可以写“numerically exceeds / reaches the numerical level of SMHL with ~63× fewer parameters under longer causal observation”。
- 不可以写“30 s result beats SMHL under the same setting”。
- 主创新是 **ultra-light short-chunk perception + causal long-horizon evidence accumulation + anytime recognition**。
- segment-random 结果必须明确标记为 leakage-prone diagnostic protocol。
