# Wolfset_CausalContext_PaperSuite_V1_Standalone

这是第三数据集 Wolfset 的完全独立论文实验工程。运行时唯一外部数据依赖：

```text
/root/autodl-tmp/Wolfset
```

原始目录应至少包含：

```text
/root/autodl-tmp/Wolfset/
├── Wolfset_Index.csv
├── Wolfset_Index.xlsx
└── 168 个 WAV
```

## 主任务：Wolfset-M4

Wolfset 文件名遵循官方 `XxxxxxTttNnn[xNN].wav` 编码。本工程固定使用四类单目标推进声源：

- Motor1：4.5 HP
- Motor2：18 HP
- Motor3：8 HP
- Motor4：3.6 HP

主任务只保留 `A` 常规录音中 **Motor1–4 恰好一个处于活动状态且 Motor5=0** 的录音。排除：

- `E` 异常/事件录音；
- 纯噪声、纯瞬态；
- Motor5-only；
- 多电机同时运行。

这样标签是“活动电机身份”，速度、噪声和瞬态作为条件变化而不是新类别。

## 严格主协议

主协议为：

```text
configuration-disjoint repeated holdout
seeds = 42..51
```

重复后缀 `x01/x02/...` 不参与 group ID。同一 `AxxxxxTttNnn` 实验配置的所有重复录音始终绑定在同一 train/val/test split，防止近重复条件泄漏。

## 冻结方法

与 ShipsEar / DeepShip 保持一致：

```text
3 s waveform
→ 16 kHz
→ 128-bin Mel power (float32 cache)
→ log1p + per-clip z-score
→ TMSR
→ WJCT training
→ 每 3 s 输出 logits
→ causal CumMean: 3/6/9/.../30 s
```

SEMA 仅作为消融，不作为论文主聚合器。

## 上传并解压

```bash
cd /root/autodl-tmp
unzip -o Wolfset_CausalContext_PaperSuite_V1_Standalone.zip
cd Wolfset_CausalContext_PaperSuite_V1_Standalone
chmod +x *.sh scripts/*.py
```

## 第一步：源数据和工程自检

```bash
python -u scripts/audit_dependencies.py
python -u scripts/verify_source.py
python -u scripts/self_test.py
python -u scripts/profile_model.py
```

`verify_source.py` 会输出：原始 168 WAV、Wolfset-M4 实际选中的 recording 数、每类 configuration group 数、总时长、>=30s 数量、采样率和声道。

## 第二步：构建 float32 Mel cache

```bash
python -u scripts/build_profile_cache.py
python -u scripts/validate_cache.py
```

必须出现：

```text
CACHE FINITE CHECK PASS
CACHE VALIDATION PASS
```

## 第三步：先跑 seed48

```bash
python -u scripts/build_manifest.py --seed 48
python -u scripts/train_encoder_wjct.py --seed 48 2>&1 | tee seed48_encoder.log
python -u scripts/train_sema.py --seed 48 2>&1 | tee seed48_sema.log
python -u scripts/evaluate_streaming.py --seed 48 2>&1 | tee seed48_eval.log
```

重点看：

```text
FAIR SAME-SUBSET CONTEXT CURVE
3s ...
...
30s ...
```

主判断指标：`30s CumMean - 3s`，必须使用同一 full-30s 子集。

## 完整 PaperSuite

GPU 独占：

```bash
./run_background.sh solo
```

共享 GPU：

```bash
./run_background.sh shared
```

查看状态：

```bash
./status.sh
./tail_progress.sh
```

停止：

```bash
./stop_background.sh
```

完整实验包含：

1. configuration-disjoint 42–51 十种子主实验；
2. 3/6/9/.../30s fair context curve；
3. aggregation ablation；
4. per-class / per-recording / per-configuration；
5. calibration / start-offset / early-exit / bootstrap；
6. waveform noise robustness；
7. CE / CBJS / TJCT / WJCT / WJCT-mean training ablation；
8. clip-random leakage diagnostic；
9. configuration-disjoint 5-fold CV；
10. recording-disjoint 5-fold CV；
11. paper tables / figures / MASTER_RESULTS.md。

## 论文口径

Wolfset 是在消声水池中实测的水下推进声源数据，不是全尺寸海上商船类型数据。因此建议表述为：

> cross-domain underwater acoustic source-recognition validation

不要写成“第三个全尺寸船舶类型 benchmark”。
