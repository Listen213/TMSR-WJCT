#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys,torch
from pathlib import Path
import numpy as np
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,seed_all,choose_device,save_json
from data.cached_benchmark_dataset import BenchmarkDataset
from models.tmsr_net import build_tmsr
from training.wjct_trainer import train_wjct
from training.metrics import classification_metrics,recording_balanced_accuracy
from paper_common import full_contiguous_contexts,aggregate_prefix,save_csv

def metric(y,p,r):m=classification_metrics(y,p);m['recording_balanced_accuracy']=recording_balanced_accuracy(y,p,r);return m

def evalm(model,ds,dev):
 l=DataLoader(ds,batch_size=256,shuffle=False,num_workers=0);zz=[];yy=[];rr=[];cc=[]
 with torch.no_grad():
  for x,y,r,c,g in l:zz.append(model(x.float().to(dev)).cpu());yy+=y.tolist();rr+=r.tolist();cc+=c.tolist()
 z=torch.cat(zz).numpy();y=np.asarray(yy);r=np.asarray(rr);c=np.asarray(cc);m3=metric(y,z.argmax(1),r);groups=full_contiguous_contexts(r,c,10,10);Z=np.stack([z[q] for q in groups]);Y=np.asarray([y[q[0]] for q in groups]);R=np.asarray([r[q[0]] for q in groups]);A=aggregate_prefix(Z,'cumlogit_mean');m30=metric(Y,A[:,-1].argmax(1),R);mfirst=metric(Y,A[:,0].argmax(1),R);return m3,mfirst,m30,len(groups)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--fold',type=int,required=True);a=ap.parse_args();cfg=load_cfg(ROOT);seed=4200+a.fold;seed_all(seed);dev=choose_device(cfg['runtime']['device']);mf=json.loads((ROOT/'manifests'/f'recording_cv5_fold{a.fold}.json').read_text());cache=ROOT/'cache'/'official_power_allclips.pt';eps=float(cfg['frontend']['eps']);tr=BenchmarkDataset(cache,mf['train_indices'],eps);va=BenchmarkDataset(cache,mf['val_indices'],eps);te=BenchmarkDataset(cache,mf['test_indices'],eps);out=ROOT/'outputs'/'recording_cv5'/f'fold{a.fold}';out.mkdir(parents=True,exist_ok=True);model=build_tmsr(cfg);ck=out/'model.pth'
 if ck.exists():model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict'])
 else:model,b=train_wjct(model,tr,va,dev,cfg['profile'],cfg['cbjs'],cfg['wjct'],seed,out,tag=f'cv5_fold{a.fold}');torch.save({'state_dict':model.state_dict(),'fold':a.fold,'seed':seed},ck)
 model=model.to(dev).eval();m3,mfirst,m30,n=evalm(model,te,dev);o={'fold':a.fold,'seed':seed,'m3':m3,'mfirst':mfirst,'m30':m30,'gain_pp':100*(m30['accuracy']-mfirst['accuracy']),'n_full30':n};save_json(o,out/'eval.json');print('CV5 fold=%d 3s=%.2f 30s=%.2f gain=%.2f'%(a.fold,100*m3['accuracy'],100*m30['accuracy'],o['gain_pp']))
if __name__=='__main__':main()
