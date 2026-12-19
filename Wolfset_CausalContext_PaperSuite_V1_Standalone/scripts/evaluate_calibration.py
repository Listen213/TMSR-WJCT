#!/usr/bin/env python3
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,save_json
from paper_common import load_official_eval,full_contiguous_contexts,aggregate_prefix,ece_from_logits,save_csv
cfg=load_cfg(ROOT);rows=[]
for seed in cfg['benchmark']['seeds_10']:
 d=load_official_eval(ROOT,seed);z=d['logits'];y=d['y'];r=d['recording_id'];c=d['clip_index'];q=ece_from_logits(y,z);rows.append({'seed':seed,'context':'3s',**q});groups=full_contiguous_contexts(r,c,10,10);Z=np.stack([z[g] for g in groups]);Y=np.asarray([y[g[0]] for g in groups]);A=aggregate_prefix(Z,'cumlogit_mean');q=ece_from_logits(Y,A[:,-1]);rows.append({'seed':seed,'context':'30s_full',**q})
s=[]
for ctx in ['3s','30s_full']:
 q=[x for x in rows if x['context']==ctx];s.append({'context':ctx,'ece_mean':np.mean([x['ece'] for x in q]),'ece_std':np.std([x['ece'] for x in q],ddof=1),'brier_mean':np.mean([x['brier'] for x in q]),'confidence_mean':np.mean([x['mean_confidence'] for x in q])})
save_csv(ROOT/'paper_tables'/'table_calibration_runs.csv',rows);save_csv(ROOT/'paper_tables'/'table_calibration_summary.csv',s);save_json({'summary':s},ROOT/'reports'/'calibration.json');print('CALIBRATION DONE')
