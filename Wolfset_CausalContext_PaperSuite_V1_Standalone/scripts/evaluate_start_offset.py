#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,save_json
from training.metrics import classification_metrics
from paper_common import load_official_eval,aggregate_prefix,save_csv
cfg=load_cfg(ROOT);rows=[]
for seed in cfg['benchmark']['seeds_10']:
 d=load_official_eval(ROOT,seed);z=d['logits'];y=d['y'];r=d['recording_id'];c=d['clip_index']
 for off in range(10):
  groups=[]
  for rid in sorted(set(r.tolist())):
   idx=np.where(r==rid)[0];idx=idx[np.argsort(c[idx])];idx=idx[off:]
   for j in range(0,len(idx)-10+1,10):
    q=idx[j:j+10]
    if np.all(np.diff(c[q])==1):groups.append(q)
  if not groups:continue
  Z=np.stack([z[q] for q in groups]);Y=np.asarray([y[q[0]] for q in groups]);A=aggregate_prefix(Z,'cumlogit_mean');m=classification_metrics(Y,A[:,-1].argmax(1));rows.append({'seed':seed,'offset_chunks':off,'offset_seconds':off*3,'n':len(Y),'accuracy_pct':100*m['accuracy'],'macro_f1_pct':100*m['macro_f1']})
save_csv(ROOT/'paper_tables'/'table_start_offset_runs.csv',rows);summary=[]
for off in range(10):
 q=[x for x in rows if x['offset_chunks']==off]
 if q:summary.append({'offset_seconds':off*3,'acc_mean_pct':np.mean([x['accuracy_pct'] for x in q]),'acc_std_pct':np.std([x['accuracy_pct'] for x in q],ddof=1),'f1_mean_pct':np.mean([x['macro_f1_pct'] for x in q]),'n_runs':len(q)})
save_csv(ROOT/'paper_tables'/'table_start_offset_summary.csv',summary);save_json({'summary':summary},ROOT/'reports'/'start_offset.json');print('START OFFSET ROBUSTNESS DONE')
