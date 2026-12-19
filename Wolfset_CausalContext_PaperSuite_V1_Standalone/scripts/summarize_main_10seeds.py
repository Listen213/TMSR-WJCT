#!/usr/bin/env python3
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np
from scipy import stats
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,save_json
from paper_common import save_csv
cfg=load_cfg(ROOT);rows=[];curves=[];protocols=[]
for seed in cfg['benchmark']['seeds_10']:
 p=ROOT/'outputs'/f'seed{seed}'/'streaming_main.json'
 if not p.exists():continue
 o=json.loads(p.read_text());protocols.append(o['protocol']);m3=o['test_clips_3s'];f=o['full30_same_subset'];a=f['first3s'];b=f['cummean_30s']
 if a is None or b is None:raise RuntimeError(f'seed {seed}: no complete 30s contexts')
 rows.append({'seed':seed,'test3_acc_pct':100*m3['accuracy'],'test3_f1_pct':100*m3['macro_f1'],'fair3_acc_pct':100*a['accuracy'],'fair30_acc_pct':100*b['accuracy'],'fair30_f1_pct':100*b['macro_f1'],'gain_pp':100*(b['accuracy']-a['accuracy']),'test_groups':o.get('test_groups',o.get('test_vessels')),'group_kind':o.get('group_kind','recording'),'test_recordings':o['test_recordings'],'n_full30':f['n_contexts']})
 for sec,m in f['curve'].items():curves.append({'seed':seed,'seconds':int(sec),'accuracy_pct':100*m['accuracy'],'macro_f1_pct':100*m['macro_f1'],'recording_balanced_pct':100*m['recording_balanced_accuracy'],'group_balanced_pct':100*m.get('group_balanced_accuracy',m.get('vessel_balanced_accuracy')),'n':m['n']})
if not rows:raise SystemExit('no main results')
def ms(k):
 v=np.array([r[k] for r in rows],float);return float(v.mean()),float(v.std(ddof=1)) if len(v)>1 else 0.0
x=np.array([r['fair3_acc_pct'] for r in rows]);z=np.array([r['fair30_acc_pct'] for r in rows]);d=z-x;t=stats.ttest_rel(z,x) if len(rows)>1 else None
summary={'n':len(rows),'protocol':protocols[0] if len(set(protocols))==1 else sorted(set(protocols)),'group_kind':rows[0]['group_kind'],'test3_allclips_accuracy_pct':dict(zip(['mean','std'],ms('test3_acc_pct'))),'test3_allclips_macro_f1_pct':dict(zip(['mean','std'],ms('test3_f1_pct'))),'fair_same_subset_3s_accuracy_pct':dict(zip(['mean','std'],ms('fair3_acc_pct'))),'fair_same_subset_30s_accuracy_pct':dict(zip(['mean','std'],ms('fair30_acc_pct'))),'fair_same_subset_30s_macro_f1_pct':dict(zip(['mean','std'],ms('fair30_f1_pct'))),'paired_gain_pp':{'mean':float(d.mean()),'std':float(d.std(ddof=1)) if len(d)>1 else 0.0,'positive_runs':int((d>0).sum()),'total_runs':len(d),'paired_t_p_two_sided':float(t.pvalue) if t else None}}
curve_summary=[]
for sec in cfg['reporting']['horizons_seconds']:
 q=[r for r in curves if r['seconds']==sec]
 if not q:continue
 aa=np.array([r['accuracy_pct'] for r in q]);ff=np.array([r['macro_f1_pct'] for r in q]);gb=np.array([r['group_balanced_pct'] for r in q]);curve_summary.append({'seconds':sec,'acc_mean_pct':float(aa.mean()),'acc_std_pct':float(aa.std(ddof=1)) if len(aa)>1 else 0.0,'f1_mean_pct':float(ff.mean()),'f1_std_pct':float(ff.std(ddof=1)) if len(ff)>1 else 0.0,'group_balanced_mean_pct':float(gb.mean()),'runs':len(q)})
save_csv(ROOT/'paper_tables'/'table_main_10seed_runs.csv',rows);save_csv(ROOT/'paper_tables'/'table_context_curve_all_runs.csv',curves);save_csv(ROOT/'paper_tables'/'table_context_curve_10seed.csv',curve_summary);save_json(summary,ROOT/'reports'/'main_10seed_summary.json');print('WOLFSET MAIN 10-SEED SUMMARY');print(json.dumps(summary,indent=2));print('CONTEXT CURVE');[print(r) for r in curve_summary]
