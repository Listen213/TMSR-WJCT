# ShipsEar Noise Robustness Comparison V1 — Final Analysis Suite

本目录是 ShipsEar 论文抗噪实验的最终补充分析工程。它优先复用已有模型权重、噪声缓存和 10-seed 抗噪结果；**不重新训练任何模型**。只有在干净测试集参照结果不存在时，才从现有 checkpoint 做前向推理，并按主工程相同的前端重新构建一个本地干净特征缓存。

## 一次性运行

在服务器已有的工程目录中，将本压缩包解压覆盖/合并到同名目录，然后执行：

```bash
cd /root/autodl-tmp/ShipsEar_NoiseRobustness_Comparison_V1
bash run_all.sh
# 等价入口：bash run_final_analysis.sh
```

该脚本会依次完成：

1. 检查主工程、补充工程、10 个种子的 checkpoint 和 12 组噪声缓存。
2. 复用现有 TMSR-WJCT 噪声结果；若 TMSR-CE 结果已经齐全，则直接复用；若缺少结果，只对已有 CE checkpoint 做前向推理，不训练。
3. 用 seed 42 的 WJCT checkpoint 重算 12 个条件，与已保存的 WJCT 指标逐项对照，排除陈旧结果或评估协议漂移。
4. 使用抗噪实验所用的确切 checkpoint，在官方干净测试子集上计算 3 s 与 30 s 指标。
5. 审计 12 组噪声缓存的样本顺序、标签、录音 ID、片段索引、特征形状和完整连续上下文数量。
6. 生成准确率、Macro-F1 抗噪曲线。
7. 对 20 dB 与 0 dB 两种代表性噪声强度补做类别级错误诊断。
8. 输出配对统计检验、多重比较校正、噪声退化分析、干净基线损失、增益热力图和最终审计报告。
9. 检查所有表格、审计状态和 6 组图的 PDF/SVG/PNG 是否齐全；不完整时不允许最终打包。

全流程不会训练或更新模型参数。干净基线和类别级分析会进行少量额外前向推理。

## 依赖与环境

服务器现有运行环境如果已经可以运行原工程，不要为了本项目随意升级 `torch`/`torchaudio`，二者版本及 CUDA 构建必须匹配。缺少依赖时再按服务器现有环境补齐 `scipy`、`soundfile` 等包。

默认依赖路径：

| 用途 | 路径 |
|---|---|
| ShipsEar 主工程 | `/root/autodl-tmp/ShipsEar_CausalContext_PaperSuite_V1_Standalone` |
| WJCT checkpoint | `主工程/outputs/seed{42..51}/encoder_wjct/model.pth` |
| WJCT 抗噪结果 | `主工程/paper_tables/table_noise_all_runs.csv` |
| 噪声缓存 | `主工程/cache/noise/{white,pink,impulsive}_snr{20,10,5,0}.pt` |
| CE-only checkpoint | `/root/autodl-tmp/ESWA_CausalContext_ExtraExperiments_V1/outputs/robustness_models/ce/shipsear/seed{42..51}/model.pth` |
| 原始 ShipsEar | `/root/autodl-tmp/ShipsEar` |

路径不同时可在运行前设置 `SHIPSEAR_MAIN_ROOT`、`ESWA_EXTRA_ROOT`、`SHIPSEAR_RAW_ROOT` 环境变量。

## 关键新增脚本

| 脚本 | 功能 |
|---|---|
| `scripts/evaluate_clean_reference.py` | 使用抗噪对比中的确切 checkpoint，在相同官方测试集上评估干净 3 s / 30 s 性能；不训练。 |
| `scripts/verify_wjct_cached_results.py` | 重新推理 seed 42 的 12 个 WJCT 噪声条件，与缓存表逐项核对。若不一致会停止最终分析。 |
| `scripts/audit_noise_protocol.py` | 检查 12 组噪声缓存的样本/标签对齐，确认 70 个完整连续 30 s 上下文，并重建代表性波形核验 12 档目标 SNR。 |
| `scripts/evaluate_noise_classwise.py` | 在 20 dB 和 0 dB 下输出每类 precision/recall/F1，并生成 WJCT 相对 CE 的行归一化混淆差异图；不训练。 |
| `scripts/finalize_noise_analysis.py` | 计算种子配对差值、95% t 置信区间、配对 t 检验、Wilcoxon 检验、Holm 校正、bootstrap 置信区间、20→0 dB 退化、SNR-AUC 和干净基线损失。 |
| `run_final_analysis.sh` | 一次性执行以上所有步骤。 |
| `scripts/check_final_artifacts.py` | 检查 240 条噪声结果、20 条干净基线、所有审计状态及 18 个图文件是否完整。 |
| `package_project.sh` | 运行完成后，先检查所有最终产物，再将代码、结果表、报告和论文图打包；不打包可重建的 `.pt` 特征缓存。 |

## 主要输出

### 论文图（PDF / SVG / 600 dpi PNG）

- `figures/fig_noise_robustness_30s_accuracy.*`：30 s 准确率抗噪曲线，优先考虑作为主图。
- `figures/fig_noise_robustness_3s_accuracy.*`：3 s 短上下文抗噪曲线。
- `figures/fig_noise_robustness_30s_macro_f1.*`：30 s Macro-F1 曲线。
- `figures/fig_noise_delta_heatmap_30s_accuracy.*`：WJCT−CE 的准确率增益热力图。
- `figures/fig_noise_robustness_clean_reference_30s_accuracy.*`：带 Clean 参照的抗噪曲线；Clean 是独立类别，不代表数值 SNR。
- `figures/fig_noise_confusion_delta_30s.*`：20 dB 与 0 dB 下，WJCT−CE 的类别混淆概率差异图。

### 统计表和审计报告

- `paper_tables/table_noise_paired_statistics.csv`：逐条件和聚合层级的配对检验、95% CI、bootstrap CI、效应量及 Holm 校正 p 值。
- `paper_tables/table_noise_paired_differences_by_seed.csv`：每个种子的原始配对差值。
- `paper_tables/table_noise_degradation_by_seed.csv`、`table_noise_degradation_summary.csv`：20→0 dB 性能下降与归一化 SNR-AUC。
- `paper_tables/table_noise_retention_vs_clean_by_seed.csv`、`table_noise_retention_vs_clean_summary.csv`：相对干净基线的性能损失。
- `paper_tables/table_noise_classwise_metrics_by_seed.csv`、`table_noise_classwise_metrics_summary.csv`：类别级指标。
- `paper_tables/table_noise_confusion_delta.csv`：类别混淆差异矩阵的数值。
- `paper_tables/table_noise_protocol_audit.csv`：逐缓存协议检查结果。
- `paper_tables/table_waveform_snr_sanity_check.csv`：从原始波形重建的 12 项目标 SNR 核验。
- `reports/wjct_cached_result_consistency.json`：WJCT 缓存结果复核。
- `reports/final_noise_analysis_report.md`：自动汇总报告。
- `reports/final_noise_analysis_summary.json`：机器可读最终状态。
- `reports/final_artifact_check.json`：最终打包前的完整性核查。

## 完成后打包

在服务器运行：

```bash
bash package_project.sh
```

默认生成：

```text
/root/autodl-tmp/ShipsEar_NoiseRobustness_Comparison_V1_FINAL.zip
```

压缩包会保留源代码、CSV、论文图和报告；排除 `cache/*.pt` 特征缓存及 Python 字节码。模型 checkpoint 和原始 WAV 不会复制进该工程，仍由服务器上现有路径提供。

## 统计解释边界

- 配对检验以 10 个随机种子为配对单位，不把同一测试集中的片段当成独立训练重复。
- 12 个 noise/SNR 条件的 p 值按每个指标分别进行 Holm 校正；均值更高不等于显著性成立。
- 95% t 置信区间和种子级 bootstrap 区间都基于配对种子差值。
- 混淆差异图是类别诊断，不是独立显著性检验。
- 缓存审计验证样本与标签对齐；实际 waveform SNR 的定义仍以主工程 `scripts/build_noisy_test_caches.py` 中的噪声构造实现为准。
