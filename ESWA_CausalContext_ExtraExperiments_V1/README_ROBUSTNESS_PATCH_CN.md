# ESWA WJCT 鲁棒性补实验补丁 V1

## 用途
这是 `ESWA_CausalContext_ExtraExperiments_V1` 的增量补丁，不是新工程。
直接把压缩包放进原工程根目录并解压即可。不会删除原来的 CE、baseline、WJCT 或论文表格。

本补丁只补一件目前最值得补的实验：**WJCT 的机制对齐鲁棒性验证**。

### 3 s 内部时间证据缺失
- clean 3 s
- 删除 backbone 特征时间轴的 1/4（遍历 4 个位置）
- 删除 backbone 特征时间轴的 2/4（遍历 6 种组合）

这与 WJCT 的 leave-one-quarter-out 训练机制直接对应，属于主实验。

### 30 s 流式上下文缺块
在同一个 10×3 s context 中分别删除：
- 1 个 chunk（10 种组合）
- 2 个 chunk（45 种组合）
- 3 个 chunk（120 种组合）

该实验验证 causal cumulative-logit evidence accumulation 对缺块的容忍度，应与 WJCT 训练扰动区分表述。

## 数据与模型复用
- cache / manifest：直接复用三个原工程。
- WJCT：优先读取原工程 `outputs/seedXX/encoder_wjct/model.pth` 或 `best.pth`；若某个 checkpoint 缺失，会自动调用对应原工程 `scripts/train_encoder_wjct.py --seed XX` 重建。
- CE：之前补实验只保存了 eval.json，没有 checkpoint，因此本补丁会为所需 seed 重新训练一次 TMSR-CE，并将 checkpoint 保存在 `outputs/robustness_models/ce/...`，以后再次运行会直接复用。

## 推荐顺序
先只跑 3 seeds：42 / 48 / 51。

```bash
python scripts/verify_robustness_patch.py
bash run_robustness_core.sh 2>&1 | tee robustness_core.log
```

或后台：

```bash
bash run_robustness_background.sh core
tail -f logs/robustness_core.log
```

核心结果文件：
- `paper_tables/table_wjct_robustness_core_paired.csv`
- `paper_tables/table_wjct_robustness_core_degradation.csv`
- `reports/WJCT_ROBUSTNESS_CORE_REPORT.md`

如果 core 结果显示 WJCT 在 feature-drop 条件下明显“掉得更少”，再跑完整 10 seeds：

```bash
bash run_robustness_background.sh full
```

最终结果：
- `paper_tables/table_wjct_robustness_full_paired.csv`
- `paper_tables/table_wjct_robustness_full_degradation.csv`
- `reports/WJCT_ROBUSTNESS_FULL_REPORT.md`

## 最重要的论文指标
不要只看 corrupted accuracy。最关键是：

`robustness_advantage_pp = (WJCT_corrupt - WJCT_clean) - (CE_corrupt - CE_clean)`

正值表示：在扣除了各自 clean accuracy 差异后，WJCT **退化得更少**。这才是最能支持 WJCT 鲁棒训练动机的指标。
