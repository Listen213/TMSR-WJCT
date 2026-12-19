#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys,torch,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,seed_all,choose_device,save_json
from data.cached_benchmark_dataset import BenchmarkDataset
from models.tmsr_net import build_tmsr
from training.wjct_trainer import train_wjct,evaluate_full
from training.cbjs_trainer import make_loader
from training.metrics import classification_metrics,recording_balanced_accuracy,vessel_balanced_accuracy
from paper_common import full_contiguous_contexts,aggregate_prefix

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['configuration','recording'],required=True);ap.add_argument('--fold',type=int,required=True);a=ap.parse_args();cfg=load_cfg(ROOT);seed=4300+(0 if a.kind=='configuration' else 100)+a.fold;seed_all(seed);dev=choose_device(cfg['runtime']['device']);mf=json.loads((ROOT/'manifests'/f'{a.kind}_cv5_fold{a.fold}.json').read_text());cache=ROOT/'cache'/'wolfset_power_allclips.pt';eps=float(cfg['frontend']['eps']);tr=BenchmarkDataset(cache,mf['train_indices'],eps);va=BenchmarkDataset(cache,mf['val_indices'],eps);te=BenchmarkDataset(cache,mf['test_indices'],eps);out=ROOT/'outputs'/f'{a.kind}_cv5'/f'fold{a.fold}';out.mkdir(parents=True,exist_ok=True);model=build_tmsr(cfg);ck=out/'model.pth'
 if ck.exists():model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=False)['state_dict'])
 else:model,b=train_wjct(model,tr,va,dev,cfg['profile'],cfg['cbjs'],cfg['wjct'],seed,out,tag=f'{a.kind}_cv5_fold{a.fold}');torch.save({'state_dict':model.state_dict(),'fold':a.fold,'kind':a.kind},ck)
 model=model.to(dev).eval();loader=make_loader(te,int(cfg['profile']['batch_size']),False,seed,0,dev);m3=evaluate_full(model,loader,dev);zs=[];ys=[];rs=[];cs=[]
 with torch.no_grad():
  for x,y,r,c,gi in loader:zs.append(model(x.float().to(dev)).cpu());ys+=y.tolist();rs+=r.tolist();cs+=c.tolist()
 z=torch.cat(zs).numpy();y=np.asarray(ys);r=np.asarray(rs);c=np.asarray(cs);v=te.vessel_id.numpy();groups=full_contiguous_contexts(r,c,10,10)
 if groups:
  Z=np.stack([z[g] for g in groups]);Y=np.asarray([y[g[0]] for g in groups]);R=np.asarray([r[g[0]] for g in groups]);V=np.asarray([v[g[0]] for g in groups]);A=aggregate_prefix(Z,'cumlogit_mean');p3=A[:,0].argmax(1);p30=A[:,-1].argmax(1);q3=classification_metrics(Y,p3);q30=classification_metrics(Y,p30);q3['recording_balanced_accuracy']=recording_balanced_accuracy(Y,p3,R);q30['recording_balanced_accuracy']=recording_balanced_accuracy(Y,p30,R);q3['vessel_balanced_accuracy']=vessel_balanced_accuracy(Y,p3,V);q30['vessel_balanced_accuracy']=vessel_balanced_accuracy(Y,p30,V)
 else:q3=q30=None
 res={'kind':a.kind,'fold':a.fold,'test3_allclips':m3,'fair3_full30_subset':q3,'fair30':q30,'n_full30':len(groups)};save_json(res,out/'eval.json');print(a.kind,'CV fold',a.fold,'3sAcc=%.2f'% (100*m3['accuracy']),'fair30='+(('%.2f'%(100*q30['accuracy'])) if q30 else 'NA'))
if __name__=='__main__':main()
