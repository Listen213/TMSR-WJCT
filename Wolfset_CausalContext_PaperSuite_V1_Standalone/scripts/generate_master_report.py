#!/usr/bin/env python3
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
def load(name):
 p=ROOT/'reports'/name
 return json.loads(p.read_text()) if p.exists() else None
m=load('main_10seed_summary.json');seg=load('segment_random_summary.json');ccv=load('configuration_cv5_summary.json');rcv=load('recording_cv5_summary.json');lat=load('latency_profile.json')
lines=['# Wolfset-M4 PaperSuite 自动汇总','']
if m:
 a=m['test3_allclips_accuracy_pct'];b=m['fair_same_subset_30s_accuracy_pct'];g=m['paired_gain_pp'];proto=m.get('protocol');kind=m.get('group_kind','configuration')
 lines+=['## 主结果',f'- Protocol: **{proto}** (group kind: **{kind}**)',f"- 3s all-clips Acc: **{a['mean']:.2f} ± {a['std']:.2f}%**",f"- 严格同一 full-30s 子集上的 30s Acc: **{b['mean']:.2f} ± {b['std']:.2f}%**",f"- 配对 3s→30s 增益: **{g['mean']:.2f} ± {g['std']:.2f} pp**",f"- 正提升: **{g['positive_runs']}/{g['total_runs']}**",'']
if ccv and ccv.get('fair30_acc_pct'):
 x=ccv['fair30_acc_pct'];g=ccv['gain_pp'];lines+=['## 5-fold configuration-disjoint CV',f"- 30s Acc: **{x['mean']:.2f} ± {x['std']:.2f}%**",f"- 3s→30s gain: **{g['mean']:.2f} ± {g['std']:.2f} pp**",'']
if rcv and rcv.get('fair30_acc_pct'):
 x=rcv['fair30_acc_pct'];g=rcv['gain_pp'];lines+=['## 5-fold recording-disjoint CV',f"- 30s Acc: **{x['mean']:.2f} ± {x['std']:.2f}%**",f"- 3s→30s gain: **{g['mean']:.2f} ± {g['std']:.2f} pp**",'']
if seg:
 lines+=['## Clip-random diagnostic',f"- Acc: **{seg['accuracy_mean_pct']:.2f} ± {seg['accuracy_std_pct']:.2f}%**",f"- 平均 train/test recording overlap: {seg['mean_train_test_recording_overlap']:.1f}",'- 该结果只用于展示随机片段划分的乐观偏差，不能和 configuration-disjoint 主协议当成同条件比较。','']
if lat:lines+=['## Complexity / latency',f"- params: {lat['params']:,}",f"- MACs per new 3s: {lat['macs_per_3s']/1e6:.3f}M",f"- batch1 latency on {lat['device']}: {lat['batch1_latency_ms_mean']:.3f} ms",'']
lines+=['## Claim guardrails','- 主任务是 **Motor1–Motor4 单目标四分类**；不把纯噪声、纯瞬态、多电机混合或 Motor5-only 录音混成类别。','- 默认主协议是 **configuration-disjoint repeated holdout**；相同 `AxxxxxTttNnn` 条件的 `xNN` 重复录音不得跨 split。','- Clip-random 只做 protocol diagnostic。','- 论文主聚合器固定为 parameter-free causal cumulative-logit mean；SEMA gate 仅作为消融。','- 3s 与 30s 的核心结论必须使用同一 full-30s 子集上的配对增益。','- Wolfset 是消声水池中的实测推进声源数据，不应表述成第三个全尺寸海上船舶类型 benchmark；应写成 cross-domain underwater acoustic source-recognition validation。']
(ROOT/'MASTER_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');print(ROOT/'MASTER_RESULTS.md')
