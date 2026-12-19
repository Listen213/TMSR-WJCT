#!/usr/bin/env python3
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
def load(name):
 p=ROOT/'reports'/name
 return json.loads(p.read_text()) if p.exists() else None
m=load('main_10seed_summary.json');seg=load('segment_random_summary.json');vcv=load('vessel_cv5_summary.json');rcv=load('recording_cv5_summary.json');lat=load('latency_profile.json')
lines=['# DeepShip PaperSuite 自动汇总','']
if m:
 a=m['test3_allclips_accuracy_pct'];b=m['fair_same_subset_30s_accuracy_pct'];g=m['paired_gain_pp'];lines+=['## 主结果：metadata vessel-name-disjoint repeated holdout',f"- 3s all-clips Acc: **{a['mean']:.2f} ± {a['std']:.2f}%**",f"- 严格同一 full-30s 子集上的 30s Acc: **{b['mean']:.2f} ± {b['std']:.2f}%**",f"- 配对 3s→30s 增益: **{g['mean']:.2f} ± {g['std']:.2f} pp**",f"- 正提升: **{g['positive_runs']}/{g['total_runs']}**",'']
if vcv and vcv.get('fair30_acc_pct'):
 x=vcv['fair30_acc_pct'];g=vcv['gain_pp'];lines+=['## 5-fold vessel-disjoint CV',f"- 30s Acc: **{x['mean']:.2f} ± {x['std']:.2f}%**",f"- 3s→30s gain: **{g['mean']:.2f} ± {g['std']:.2f} pp**",'']
if rcv and rcv.get('fair30_acc_pct'):
 x=rcv['fair30_acc_pct'];lines+=['## 5-fold recording-disjoint CV',f"- 30s Acc: **{x['mean']:.2f} ± {x['std']:.2f}%**",'']
if seg:
 lines+=['## Clip-random diagnostic',f"- Acc: **{seg['accuracy_mean_pct']:.2f} ± {seg['accuracy_std_pct']:.2f}%**",f"- 平均 train/test recording overlap: {seg['mean_train_test_recording_overlap']:.1f}",f"- 平均 train/test vessel-name overlap: {seg['mean_train_test_vessel_overlap']:.1f}",'- 该结果只用于展示随机片段划分带来的乐观偏差，不能和主协议当成同条件比较。','']
if lat:lines+=['## Complexity / latency',f"- params: {lat['params']:,}",f"- MACs per new 3s: {lat['macs_per_3s']/1e6:.3f}M",f"- batch1 latency on {lat['device']}: {lat['batch1_latency_ms_mean']:.3f} ms",'']
lines+=['## Claim guardrails','- 主协议名称必须写 metadata vessel-name-disjoint；不要把规范化船名分组误写成可靠 MMSI/IMO vessel ID。','- Clip-random 只做 protocol diagnostic。','- 论文主聚合器固定为 parameter-free causal cumulative-logit mean；SEMA gate 仅作为消融。','- 3s 与 30s 的绝对准确率不应写成同观察时长比较，主结论使用同一 full-30s 子集上的配对 3s→30s 增益。']
(ROOT/'MASTER_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');print(ROOT/'MASTER_RESULTS.md')
