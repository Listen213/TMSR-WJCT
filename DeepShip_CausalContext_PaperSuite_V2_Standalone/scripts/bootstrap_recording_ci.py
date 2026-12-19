#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,save_json
from paper_common import load_official_eval,full_contiguous_contexts,aggregate_prefix,save_csv
cfg=load_cfg(ROOT);B=int(cfg['reporting']['bootstrap_group_replicates']);rng=np.random.default_rng(20261026);rows=[]
for seed in cfg['benchmark']['seeds_10']:
 d=load_official_eval(ROOT,seed);z=d['logits'];y=d['y'];r=d['recording_id'];v=d['vessel_id'];c=d['clip_index'];groups=full_contiguous_contexts(r,c,10,10);Z=np.stack([z[q] for q in groups]);Y=np.asarray([y[q[0]] for q in groups]);V=np.asarray([v[q[0]] for q in groups]);A=aggregate_prefix(Z,'cumlogit_mean');p3=A[:,0].argmax(1);p30=A[:,-1].argmax(1);gs=np.array(sorted(set(V.tolist())));vals=[]
 for _ in range(B):
  draw=rng.choice(gs,size=len(gs),replace=True);idx=np.concatenate([np.where(V==g)[0] for g in draw]);vals.append(np.mean(p30[idx]==Y[idx])-np.mean(p3[idx]==Y[idx]))
 lo,hi=np.quantile(vals,[.025,.975]);rows.append({'seed':seed,'delta_pp':100*(np.mean(p30==Y)-np.mean(p3==Y)),'ci95_lo_pp':100*lo,'ci95_hi_pp':100*hi,'n_vessels':len(gs),'bootstrap_reps':B})
save_csv(ROOT/'paper_tables'/'table_vessel_bootstrap_ci.csv',rows);save_json({'rows':rows,'cluster_unit':'vessel_name_group'},ROOT/'reports'/'vessel_bootstrap_ci.json');print('VESSEL-CLUSTER BOOTSTRAP DONE')
