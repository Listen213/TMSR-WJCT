#!/usr/bin/env python3
from __future__ import annotations
import sys,json
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,choose_device,save_json
from models.tmsr_net import build_sema,build_tmsr
from training.metrics import classification_metrics,recording_balanced_accuracy
from paper_common import load_official_eval,full_contiguous_contexts,aggregate_prefix,save_csv

def metric(y,p,r):
 m=classification_metrics(y,p);m['recording_balanced_accuracy']=recording_balanced_accuracy(y,p,r);return m

def main():
 cfg=load_cfg(ROOT);seeds=cfg['benchmark']['seeds_10'];methods=cfg['aggregation_ablation']['methods'];alpha=float(cfg['aggregation_ablation']['ema_alpha']);dev=choose_device(cfg['runtime']['device']);records=[]
 for seed in seeds:
  d=load_official_eval(ROOT,seed);z=d['logits'];h=d['embedding'];y=d['y'];r=d['recording_id'];c=d['clip_index'];groups=full_contiguous_contexts(r,c,10,10);Z=np.stack([z[q] for q in groups]);H=np.stack([h[q] for q in groups]);Y=np.asarray([y[q[0]] for q in groups]);R=np.asarray([r[q[0]] for q in groups])
  for method in methods:
   if method=='sema':
    ck=ROOT/'outputs'/f'seed{seed}'/'sema'/'stream_model.pth'
    if not ck.exists():continue
    sema=build_sema(cfg,build_tmsr(cfg));sem=torch.load(ck,map_location='cpu',weights_only=False);sema.load_state_dict(sem['state_dict']);sema=sema.to(dev).eval()
    with torch.no_grad():A,_,_=sema.forward_encoded(torch.from_numpy(H).float().to(dev),torch.from_numpy(Z).float().to(dev));A=A.cpu().numpy()
   else:A=aggregate_prefix(Z,method,alpha)
   for t,sec in enumerate(cfg['reporting']['horizons_seconds']):
    m=metric(Y,A[:,t].argmax(1),R);records.append({'seed':seed,'method':method,'seconds':sec,'accuracy_pct':100*m['accuracy'],'macro_f1_pct':100*m['macro_f1'],'rb_pct':100*m['recording_balanced_accuracy'],'n':len(Y)})
 save_csv(ROOT/'paper_tables'/'table_aggregation_ablation_all_runs.csv',records)
 summary=[]
 for method in methods:
  for sec in cfg['reporting']['horizons_seconds']:
   q=[r for r in records if r['method']==method and r['seconds']==sec]
   if not q:continue
   aa=np.array([x['accuracy_pct'] for x in q]);ff=np.array([x['macro_f1_pct'] for x in q]);summary.append({'method':method,'seconds':sec,'acc_mean_pct':aa.mean(),'acc_std_pct':aa.std(ddof=1),'f1_mean_pct':ff.mean(),'f1_std_pct':ff.std(ddof=1),'runs':len(q)})
 save_csv(ROOT/'paper_tables'/'table_aggregation_ablation_summary.csv',summary);save_json({'rows':summary},ROOT/'reports'/'aggregation_ablation.json')
 print('AGGREGATION ABLATION DONE');
 for x in summary:
  if x['seconds']==30:print('%-16s 30s Acc %.2f±%.2f F1 %.2f±%.2f'%(x['method'],x['acc_mean_pct'],x['acc_std_pct'],x['f1_mean_pct'],x['f1_std_pct']))
if __name__=='__main__':main()
