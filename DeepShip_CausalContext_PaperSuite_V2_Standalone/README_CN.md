# DeepShip_CausalContext_PaperSuite_V2_Standalone

这是 DeepShip 的独立论文实验工程。运行时**只依赖原始数据目录**：

```bash
/root/autodl-tmp/DeepShip
```

不依赖任何 ShipsEar 工程、旧 checkpoint、缓存或中间产物。随机种子统一固定为：

```text
42 43 44 45 46 47 48 49 50 51
```

## 数据组织兼容

程序支持 DeepShip 常见的两种实际组织形式：

1. 类目录下直接是 `1.wav / 2.wav / ...`；
2. 类目录下是 `20160505-1/` 这类 recording/event 子目录，目录内再包含 WAV。

四类固定为：Cargo / Passengership / Tanker / Tug。程序会读取每类 `*-metafile`，利用 recording 编号、日期、元数据时长和实际 WAV 时长做匹配，并保存：

```text
cache/recording_table.csv
```

### 主协议：metadata vessel-name-disjoint

DeepShip 同一艘船可能有多次 recording。主协议按 metafile 的 vessel-name 字段规范化后分组，同一 vessel-name group 不允许跨 train/val/test。由于原始 metafile 并非可靠 MMSI/IMO 主键，论文中应写 **metadata vessel-name-disjoint**，不要夸大成完全可靠的物理 vessel-ID split。

同时工程还会跑：

- 10-seed vessel-name-disjoint repeated holdout；
- 严格 vessel-name-disjoint 5-fold CV；
- 严格 recording-disjoint 5-fold CV；
- clip-random 10-seed diagnostic，并显式统计 train/test recording 与 vessel-name overlap；
- 3/6/.../30 s causal context curve；
- aggregation ablation；
- CE / CBJS / TJCT / WJCT / WJCT-mean-only 训练消融；
- white / pink / impulsive waveform-domain noise，20/10/5/0 dB；
- per-class / per-recording / per-vessel 分析；
- calibration；
- start-offset robustness；
- anytime early-exit；
- vessel-cluster bootstrap CI；
- 参数量 / MAC / batch-1 latency；
- 自动论文表格和图。

## 前台完整运行

```bash
cd /root/autodl-tmp
unzip -o DeepShip_CausalContext_PaperSuite_V2_Standalone.zip
cd DeepShip_CausalContext_PaperSuite_V2_Standalone
chmod +x *.sh scripts/*.py
./run_all_paper_experiments.sh | tee manual_console.log
```

## 推荐：后台运行，SSH/网页断开不停止

如果 ShipsEar 也在同一张 RTX 4090 上运行：

```bash
./run_background.sh shared
```

如果 DeepShip 独占 GPU：

```bash
./run_background.sh solo
```

后台模式使用 `nohup`。关闭网页/SSH 后进程继续运行。

### 查看进度

```bash
./status.sh
```

或实时追踪：

```bash
./tail_progress.sh
```

或：

```bash
tail -f logs/DeepShip_PaperSuite_all.log
```

GPU：

```bash
watch -n 2 nvidia-smi
```

### 停止后台任务

```bash
./stop_background.sh
```

## 与 ShipsEar 并行

可以并行。模型只有约 0.177M 参数，单个训练进程显存压力不大；但同卡并行**不会让总吞吐线性翻倍**，如果两边同时处于高 GPU-util 阶段，会互相争用算力。

`shared` 模式默认：

```text
GPU_MEMORY_FRACTION=0.45
PAPER_SUITE_BATCH_SIZE=128
```

DeepShip 每个 Python 子进程最多使用约 45% CUDA allocator 预算，降低和 ShipsEar 同卡时的 OOM 风险。若 ShipsEar GPU-util 长时间已经接近 95–100%，建议让 DeepShip 后台继续，但接受两边都变慢；若追求最快 wall-clock，则顺序跑更快。

## 可恢复

`run_all_paper_experiments.sh` 对主要训练结果采用存在即跳过：

- main seed encoder / SEMA；
- segment-random；
- vessel CV；
- recording CV。

所以后台任务若因服务器重启而中断，重新执行同一条 `run_background.sh` 即可，已完成大阶段不会重新训练。

## 结果位置

```text
MASTER_RESULTS.md
paper_tables/
figures/
reports/
logs/
```

最重要：

```text
reports/main_10seed_summary.json
paper_tables/table_main_10seed_runs.csv
paper_tables/table_context_curve_10seed.csv
paper_tables/table_aggregation_ablation_summary.csv
paper_tables/table_noise_summary.csv
paper_tables/table_segment_random_runs.csv
paper_tables/table_vessel_cv5.csv
paper_tables/table_recording_cv5.csv
```

## 只先跑主 10-seed

```bash
./run_main_only.sh
```

## 临时跳过重实验

```bash
RUN_NOISE=0 RUN_SEGMENT_RANDOM=0 RUN_VESSEL_CV=0 RUN_RECORDING_CV=0 ./run_all_paper_experiments.sh
```

## 论文口径

主方法固定为：

```text
TMSR-WJCT 3s encoder
        +
parameter-free causal cumulative-logit mean
```

SEMA learned gate 只作为 aggregation ablation，不作为主创新。

最重要的效果量使用同一批完整 30 s 上下文的：

```text
first 3s -> cumulative 30s
```

即严格 paired context gain。不要用全部 3s clips 的准确率直接和只有完整 30s recording 子集的 30s 准确率做同样本比较。
