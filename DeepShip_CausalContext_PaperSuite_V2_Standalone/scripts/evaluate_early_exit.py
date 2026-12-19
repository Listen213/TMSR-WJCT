#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,save_json
from paper_common import load_official_eval,full_contiguous_contexts,aggregate_prefix,softmax_np,save_csv
cfg=load_cfg(ROOT);thresholds=[0.60,0.70,0.80,0.90];rows=[]
for seed in cfg['benchmark']['seeds_10']:
 d=load_official_eval(ROOT,seed);z=d['logits'];y=d['y'];r=d['recording_id'];c=d['clip_index'];groups=full_contiguous_contexts(r,c,10,10);Z=np.stack([z[q] for q in groups]);Y=np.asarray([y[q[0]] for q in groups]);A=aggregate_prefix(Z,'cumlogit_mean');P=softmax_np(A);conf=P.max(2);pred=P.argmax(2)
 for th in thresholds:
  chosen=[];yp=[]
  for i in range(len(Y)):
   idx=np.where(conf[i]>=th)[0];t=int(idx[0]) if len(idx) else 9;chosen.append(t+1);yp.append(int(pred[i,t]))
  chosen=np.asarray(chosen);yp=np.asarray(yp);rows.append({'seed':seed,'threshold':th,'accuracy_pct':100*np.mean(yp==Y),'mean_latency_s':3*chosen.mean(),'median_latency_s':3*np.median(chosen),'pct_exit_by_9s':100*np.mean(chosen<=3),'pct_exit_by_15s':100*np.mean(chosen<=5),'n':len(Y)})
save_csv(ROOT/'paper_tables'/'table_early_exit_runs.csv',rows);summary=[]
for th in thresholds:
 q=[x for x in rows if x['threshold']==th];summary.append({'threshold':th,'acc_mean_pct':np.mean([x['accuracy_pct'] for x in q]),'acc_std_pct':np.std([x['accuracy_pct'] for x in q],ddof=1),'latency_mean_s':np.mean([x['mean_latency_s'] for x in q]),'exit_by_9s_mean_pct':np.mean([x['pct_exit_by_9s'] for x in q]),'exit_by_15s_mean_pct':np.mean([x['pct_exit_by_15s'] for x in q])})
save_csv(ROOT/'paper_tables'/'table_early_exit_summary.csv',summary);save_json({'summary':summary,'note':'Thresholds are fixed a priori and are supplementary latency/accuracy diagnostics, not tuned on official test.'},ROOT/'reports'/'early_exit.json');print('EARLY EXIT DONE')
