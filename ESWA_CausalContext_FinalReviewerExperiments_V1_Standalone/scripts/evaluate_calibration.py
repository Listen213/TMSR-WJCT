#!/usr/bin/env python3
"""Calibration diagnostic for the confidence-based anytime exit.

No retraining. Fits one scalar temperature on validation 3-s logits for each
seed/dataset, then reports raw and temperature-scaled ECE/NLL/Brier on matched
continuous test contexts at every 3-s horizon. This is supplementary evidence;
it does not change the main uncalibrated early-exit results.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg,load_dataset,choose_device,infer_logits,full_contexts
from models.tmsr import TMSRNet


def ckpt_path(dataset,seed):
    if dataset=='shipsear': return ROOT/'outputs'/'component_ablation'/f'seed{seed}'/'worst_jk_bag'/'model.pth'
    return ROOT/'outputs'/'reference_tmsr'/dataset/f'seed{seed}'/'model.pth'


def load_model(dataset,seed,device):
    nc=5 if dataset=='shipsear' else 4;m=TMSRNet(nc)
    p=ckpt_path(dataset,seed)
    if not p.exists(): raise FileNotFoundError(p)
    q=torch.load(p,map_location='cpu',weights_only=False);m.load_state_dict(q['state_dict'] if isinstance(q,dict) and 'state_dict' in q else q)
    return m.to(device).eval()


def fit_temperature(logits,y):
    z=torch.as_tensor(logits,dtype=torch.float32);targ=torch.as_tensor(y,dtype=torch.long);log_t=torch.tensor(0.0,requires_grad=True)
    opt=torch.optim.LBFGS([log_t],lr=.2,max_iter=80,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad();T=log_t.exp().clamp(.05,20.0);loss=F.cross_entropy(z/T,targ);loss.backward();return loss
    try:opt.step(closure)
    except Exception:pass
    return float(log_t.detach().exp().clamp(.05,20.0))


def softmax_np(z):
    z=np.asarray(z,float);z=z-z.max(1,keepdims=True);e=np.exp(z);return e/e.sum(1,keepdims=True)


def cal_metrics(logits,y,bins=15):
    p=softmax_np(logits);y=np.asarray(y,int);conf=p.max(1);pred=p.argmax(1);correct=(pred==y).astype(float);ece=0.0
    edges=np.linspace(0,1,bins+1)
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=(conf>lo)&(conf<=hi) if lo>0 else (conf>=lo)&(conf<=hi)
        if m.any():ece+=m.mean()*abs(correct[m].mean()-conf[m].mean())
    nll=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean());one=np.eye(p.shape[1])[y];brier=float(np.mean(np.sum((p-one)**2,axis=1)))
    return {'accuracy':float(correct.mean()),'ece':float(ece),'nll':nll,'brier':brier,'mean_confidence':float(conf.mean())}


def main():
    cfg=load_cfg();device=choose_device(cfg['runtime']['device']);bins=int(cfg['calibration']['bins']);rows=[]
    for dataset in cfg['calibration']['datasets']:
        for seed in cfg['seeds']:
            _,_,_,va,te=load_dataset(dataset,seed);m=load_model(dataset,seed,device);vz,vy,_,_=infer_logits(m,va,device,int(cfg['training']['eval_batch_size']),0);T=fit_temperature(vz,vy)
            tz,ty,tr,tc=infer_logits(m,te,device,int(cfg['training']['eval_batch_size']),0);groups=full_contexts(tr,tc,10,10)
            if not groups:continue
            Z=np.stack([tz[g] for g in groups]);Y=np.asarray([ty[g[0]] for g in groups])
            for k in range(1,11):
                z=Z[:,:k].mean(1)
                for mode,temp in [('raw',1.0),('temperature_scaled',T)]:
                    q=cal_metrics(z/temp,Y,bins);rows.append({'dataset':dataset,'seed':seed,'seconds':3*k,'mode':mode,'temperature':T,**q})
            print('CAL',dataset,seed,'T=',round(T,4),'contexts=',len(groups))
    df=pd.DataFrame(rows);(ROOT/'paper_tables').mkdir(exist_ok=True);df.to_csv(ROOT/'paper_tables'/'table_calibration_runs.csv',index=False)
    if not df.empty:
        sm=df.groupby(['dataset','seconds','mode']).agg(ece_mean=('ece','mean'),ece_std=('ece','std'),nll_mean=('nll','mean'),nll_std=('nll','std'),brier_mean=('brier','mean'),brier_std=('brier','std'),acc_mean=('accuracy','mean'),confidence_mean=('mean_confidence','mean'),n=('seed','count')).reset_index();sm.to_csv(ROOT/'paper_tables'/'table_calibration_summary.csv',index=False)
    print('Calibration diagnostic complete')
if __name__=='__main__':main()
