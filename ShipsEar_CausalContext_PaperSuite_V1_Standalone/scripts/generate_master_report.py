#!/usr/bin/env python3
from pathlib import Path
import json,csv
ROOT=Path(__file__).resolve().parents[1]
def load(name):
 p=ROOT/'reports'/name
 return json.loads(p.read_text()) if p.exists() else None
m=load('main_10seed_summary.json');seg=load('segment_random_summary.json');cv=load('recording_cv5_summary.json');noise=load('noise_robustness.json');agg=load('aggregation_ablation.json');lat=load('latency_profile.json')
lines=['# ShipsEar PaperSuite 自动汇总','']
if m:
 lines+=['## 主结果',f"- Official 3s all-clips: **{m['official_3s_allclips_accuracy_pct']['mean']:.2f} ± {m['official_3s_allclips_accuracy_pct']['std']:.2f}%**",f"- Full 30s same-subset CumMean: **{m['full30_same_subset_accuracy_pct']['mean']:.2f} ± {m['full30_same_subset_accuracy_pct']['std']:.2f}%**",f"- Fair same-subset gain: **{m['fair_same_subset_delta_30s_minus_3s_pp']['mean']:.2f} ± {m['fair_same_subset_delta_30s_minus_3s_pp']['std']:.2f} pp**",f"- Positive runs: **{m['fair_same_subset_positive_runs']}/{m['n']}**",'']
if seg:lines+=['## Random segment diagnostic',f"- Acc: {seg['accuracy_mean_pct']:.2f} ± {seg['accuracy_std_pct']:.2f}%",'- 注意：该协议存在 recording overlap，仅用于说明划分协议影响。','']
if cv:lines+=['## 5-fold recording-disjoint CV',f"- 3s: {cv['acc3_mean_pct']:.2f} ± {cv['acc3_std_pct']:.2f}%",f"- 30s: {cv['acc30_mean_pct']:.2f} ± {cv['acc30_std_pct']:.2f}%",f"- gain: {cv['gain_mean_pp']:.2f} ± {cv['gain_std_pp']:.2f} pp",'']
if lat:lines+=['## Complexity / latency',f"- params: {lat['params']:,}",f"- MACs per new 3s: {lat['macs_per_3s']/1e6:.3f}M",f"- batch1 latency on {lat['device']}: {lat['batch1_latency_ms_mean']:.3f} ms",'']
lines+=['## Claim guardrail','- 30s 与 SMHL 3s 只能作为跨上下文数值参考，不能写成同条件 SOTA。','- 论文主聚合器固定为 parameter-free cumulative-logit mean；SEMA gate 仅作为消融。']
(ROOT/'MASTER_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');print(ROOT/'MASTER_RESULTS.md')
