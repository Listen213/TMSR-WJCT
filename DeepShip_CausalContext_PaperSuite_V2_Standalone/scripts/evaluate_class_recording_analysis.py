#!/usr/bin/env python3
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,save_json
from training.metrics import classification_metrics,CLASS_NAMES
from paper_common import load_official_eval,full_contiguous_contexts,aggregate_prefix,save_csv
cfg=load_cfg(ROOT);rows_class=[];rows_rec=[];rows_vessel=[];cms3=[];cms30=[]
for seed in cfg['benchmark']['seeds_10']:
 d=load_official_eval(ROOT,seed);z=d['logits'];y=d['y'];r=d['recording_id'];v=d['vessel_id'];c=d['clip_index'];m3=classification_metrics(y,z.argmax(1));cms3.append(np.array(m3['confusion_matrix']));groups=full_contiguous_contexts(r,c,10,10);Z=np.stack([z[q] for q in groups]);Y=np.asarray([y[q[0]] for q in groups]);R=np.asarray([r[q[0]] for q in groups]);V=np.asarray([v[q[0]] for q in groups]);A=aggregate_prefix(Z,'cumlogit_mean');p30=A[:,-1].argmax(1);m30=classification_metrics(Y,p30);cms30.append(np.array(m30['confusion_matrix']))
 for cls in CLASS_NAMES:
  rows_class.append({'seed':seed,'context':'3s','class':cls,**{k:m3['per_class'][cls][k] for k in ['precision','recall','f1','support']}});rows_class.append({'seed':seed,'context':'30s_full','class':cls,**{k:m30['per_class'][cls][k] for k in ['precision','recall','f1','support']}})
 for rid in sorted(set(r.tolist())):
  q=np.where(r==rid)[0];rows_rec.append({'seed':seed,'recording_id':int(rid),'vessel_id':int(v[q[0]]),'context':'3s','n':len(q),'accuracy':float(np.mean(z[q].argmax(1)==y[q])),'class':CLASS_NAMES[int(y[q[0]])]})
 for rid in sorted(set(R.tolist())):
  q=np.where(R==rid)[0];rows_rec.append({'seed':seed,'recording_id':int(rid),'vessel_id':int(V[q[0]]),'context':'30s_full','n':len(q),'accuracy':float(np.mean(p30[q]==Y[q])),'class':CLASS_NAMES[int(Y[q[0]])]})
 for vid in sorted(set(v.tolist())):
  q=np.where(v==vid)[0];rows_vessel.append({'seed':seed,'vessel_id':int(vid),'context':'3s','n':len(q),'accuracy':float(np.mean(z[q].argmax(1)==y[q])),'class':CLASS_NAMES[int(y[q[0]])]})
 for vid in sorted(set(V.tolist())):
  q=np.where(V==vid)[0];rows_vessel.append({'seed':seed,'vessel_id':int(vid),'context':'30s_full','n':len(q),'accuracy':float(np.mean(p30[q]==Y[q])),'class':CLASS_NAMES[int(Y[q[0]])]})
save_csv(ROOT/'paper_tables'/'table_per_class_all_runs.csv',rows_class);save_csv(ROOT/'paper_tables'/'table_per_recording_all_runs.csv',rows_rec);save_csv(ROOT/'paper_tables'/'table_per_vessel_all_runs.csv',rows_vessel)
summary=[]
for ctx in ['3s','30s_full']:
 for cls in CLASS_NAMES:
  q=[x for x in rows_class if x['context']==ctx and x['class']==cls];summary.append({'context':ctx,'class':cls,'precision_mean':np.mean([x['precision'] for x in q]),'recall_mean':np.mean([x['recall'] for x in q]),'f1_mean':np.mean([x['f1'] for x in q]),'runs':len(q)})
save_csv(ROOT/'paper_tables'/'table_per_class_summary.csv',summary);save_json({'confusion_3s_sum':np.sum(cms3,axis=0).tolist(),'confusion_30s_sum':np.sum(cms30,axis=0).tolist(),'class_names':CLASS_NAMES},ROOT/'reports'/'confusion_summary.json');print('CLASS/RECORDING/VESSEL ANALYSIS DONE')
