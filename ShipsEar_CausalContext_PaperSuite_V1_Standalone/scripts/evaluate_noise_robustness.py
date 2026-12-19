#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader,TensorDataset
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,choose_device,save_json
from data.cached_benchmark_dataset import log1p_z
from models.tmsr_net import build_tmsr
from training.metrics import classification_metrics,recording_balanced_accuracy
from paper_common import full_contiguous_contexts,aggregate_prefix,save_csv

def metric(y,p,r):m=classification_metrics(y,p);m['recording_balanced_accuracy']=recording_balanced_accuracy(y,p,r);return m

def main():
 cfg=load_cfg(ROOT);dev=choose_device(cfg['runtime']['device']);eps=float(cfg['frontend']['eps']);rows=[]
 for seed in cfg['noise']['eval_seeds']:
  model=build_tmsr(cfg);ck=torch.load(ROOT/'outputs'/f'seed{seed}'/'encoder_wjct'/'model.pth',map_location='cpu',weights_only=False);model.load_state_dict(ck['state_dict']);model=model.to(dev).eval()
  for kind in cfg['noise']['types']:
   for snr in cfg['noise']['snr_db']:
    o=torch.load(ROOT/'cache'/'noise'/f'{kind}_snr{snr}.pt',map_location='cpu',weights_only=False);X=log1p_z(o['x'],eps);y=o['y'].numpy();r=o['recording_id'].numpy();c=o['clip_index'].numpy();zz=[]
    with torch.no_grad():
     for j in range(0,len(X),256):zz.append(model(X[j:j+256].float().to(dev)).cpu())
    z=torch.cat(zz).numpy();m3=metric(y,z.argmax(1),r);groups=full_contiguous_contexts(r,c,10,10);Z=np.stack([z[q] for q in groups]);Y=np.asarray([y[q[0]] for q in groups]);R=np.asarray([r[q[0]] for q in groups]);A=aggregate_prefix(Z,'cumlogit_mean');m30=metric(Y,A[:,-1].argmax(1),R)
    rows.append({'seed':seed,'noise':kind,'snr_db':snr,'acc3_pct':100*m3['accuracy'],'f1_3_pct':100*m3['macro_f1'],'acc30_pct':100*m30['accuracy'],'f1_30_pct':100*m30['macro_f1'],'gain_pp':100*(m30['accuracy']-metric(Y,A[:,0].argmax(1),R)['accuracy']),'n_full30':len(groups)})
 save_csv(ROOT/'paper_tables'/'table_noise_all_runs.csv',rows);summary=[]
 for kind in cfg['noise']['types']:
  for snr in cfg['noise']['snr_db']:
   q=[x for x in rows if x['noise']==kind and x['snr_db']==snr];
   for key in ['acc3_pct','acc30_pct','f1_3_pct','f1_30_pct','gain_pp']:
    v=np.array([x[key] for x in q]);
    # append into one row below
   summary.append({'noise':kind,'snr_db':snr,'acc3_mean_pct':np.mean([x['acc3_pct'] for x in q]),'acc3_std_pct':np.std([x['acc3_pct'] for x in q],ddof=1),'acc30_mean_pct':np.mean([x['acc30_pct'] for x in q]),'acc30_std_pct':np.std([x['acc30_pct'] for x in q],ddof=1),'f1_30_mean_pct':np.mean([x['f1_30_pct'] for x in q]),'gain_mean_pp':np.mean([x['gain_pp'] for x in q])})
 save_csv(ROOT/'paper_tables'/'table_noise_summary.csv',summary);save_json({'summary':summary},ROOT/'reports'/'noise_robustness.json');print('NOISE ROBUSTNESS DONE',len(rows),'runs')
if __name__=='__main__':main()
