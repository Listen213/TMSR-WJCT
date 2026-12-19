#!/usr/bin/env python3
from __future__ import annotations
import sys,json
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,seed_all,choose_device,save_json
from data.cached_benchmark_dataset import BenchmarkDataset,load_manifest
from models.tmsr_net import build_tmsr,count_params,neural_macs
from training.simple_trainers import train_ce,train_tjct
from training.cbjs_trainer import train_cbjs
from training.wjct_trainer import train_wjct
from training.metrics import classification_metrics,recording_balanced_accuracy
from paper_common import full_contiguous_contexts,aggregate_prefix,save_csv

def metric(y,p,r):
 m=classification_metrics(y,p);m['recording_balanced_accuracy']=recording_balanced_accuracy(y,p,r);return m
@torch.no_grad()
def evaluate(model,ds,device,k=10):
 loader=DataLoader(ds,batch_size=256,shuffle=False,num_workers=0);zz=[];yy=[];rr=[];cc=[]
 for x,y,r,c,g in loader:zz.append(model(x.float().to(device)).cpu());yy+=y.tolist();rr+=r.tolist();cc+=c.tolist()
 z=torch.cat(zz).numpy();y=np.asarray(yy);r=np.asarray(rr);c=np.asarray(cc);m3=metric(y,z.argmax(1),r);groups=full_contiguous_contexts(r,c,k,k)
 Z=np.stack([z[q] for q in groups]);Y=np.asarray([y[q[0]] for q in groups]);R=np.asarray([r[q[0]] for q in groups]);A=aggregate_prefix(Z,'cumlogit_mean');m30=metric(Y,A[:,-1].argmax(1),R);mfirst=metric(Y,A[:,0].argmax(1),R);return m3,mfirst,m30,len(groups)
def main():
 cfg=load_cfg(ROOT);seed=int(cfg['training_ablation']['seed']);seed_all(seed);dev=choose_device(cfg['runtime']['device']);cache=ROOT/cfg['paths']['cache_dir']/'official_power_allclips.pt';mf=load_manifest(ROOT/cfg['paths']['manifest_dir']/f'seed{seed}.json');eps=float(cfg['frontend']['eps']);tr=BenchmarkDataset(cache,mf['train_indices'],eps);va=BenchmarkDataset(cache,mf['val_indices'],eps);te=BenchmarkDataset(cache,mf['test_indices'],eps);variants=cfg['training_ablation']['variants'];rows=[]
 for v in variants:
  out=ROOT/'outputs'/'ablations_training'/v;out.mkdir(parents=True,exist_ok=True);ck=out/'model.pth';model=build_tmsr(cfg,'tmsr_mean' if v=='wjct_mean_only' else 'tmsr_meanstd')
  if ck.exists():model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict']);print('REUSE',v)
  elif v=='wjct' and (ROOT/'outputs'/f'seed{seed}'/'encoder_wjct'/'model.pth').exists():
   src=torch.load(ROOT/'outputs'/f'seed{seed}'/'encoder_wjct'/'model.pth',map_location='cpu',weights_only=False);model.load_state_dict(src['state_dict']);torch.save({'state_dict':model.state_dict(),'seed':seed,'tag':v,'reused_from_main':True},ck);print('REUSE main WJCT seed',seed)
  else:
   if v=='ce_only':model,b=train_ce(model,tr,va,dev,cfg['profile'],seed,out,v)
   elif v=='cbjs':model,b=train_cbjs(model,tr,va,dev,cfg['profile'],cfg['cbjs'],seed,out,v);torch.save({'state_dict':model.state_dict(),'seed':seed,'tag':v},ck)
   elif v=='tjct':model,b=train_tjct(model,tr,va,dev,cfg['profile'],cfg['cbjs'],seed,out,v)
   elif v in ('wjct','wjct_mean_only'):model,b=train_wjct(model,tr,va,dev,cfg['profile'],cfg['cbjs'],cfg['wjct'],seed,out,tag=v);torch.save({'state_dict':model.state_dict(),'seed':seed,'tag':v},ck)
   else:raise ValueError(v)
  model=model.to(dev).eval();m3,mfirst,m30,n=evaluate(model,te,dev,int(cfg['streaming']['full_context_chunks']))
  row={'variant':v,'params':count_params(model),'macs_m':neural_macs(model)/1e6,'official_3s_acc_pct':100*m3['accuracy'],'official_3s_f1_pct':100*m3['macro_f1'],'fair_subset_3s_acc_pct':100*mfirst['accuracy'],'fair_30s_acc_pct':100*m30['accuracy'],'fair_30s_f1_pct':100*m30['macro_f1'],'fair_gain_pp':100*(m30['accuracy']-mfirst['accuracy']),'n_full30':n};rows.append(row);save_json({'row':row,'m3':m3,'mfirst':mfirst,'m30':m30},out/'eval.json');print(row)
 save_csv(ROOT/'paper_tables'/'table_training_ablation_seed48.csv',rows);save_json({'seed':seed,'rows':rows},ROOT/'reports'/'training_ablation.json')
if __name__=='__main__':main()
