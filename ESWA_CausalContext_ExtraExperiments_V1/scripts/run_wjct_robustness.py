#!/usr/bin/env python3
from __future__ import annotations
import argparse, subprocess, sys, os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models import build_model
from scripts.common import load_cfg,load_source_bundle,seed_all,choose_device
from scripts.train_utils import train_ce
from scripts.robustness_common import load_robust_cfg,source_wjct_checkpoint,ce_checkpoint,checkpoint_state,eval_temporal_feature_missing,eval_stream_missing_chunks,save_json

DATASETS=('shipsear','deepship','wolfset')

def ensure_wjct_checkpoint(src,seed):
    p=source_wjct_checkpoint(src,seed)
    if p:return p
    script=Path(src)/'scripts'/'train_encoder_wjct.py'
    if not script.exists():raise FileNotFoundError(f'WJCT checkpoint missing and retraining script unavailable: {script}')
    print('WJCT CHECKPOINT MISSING -> retraining source project:',src,'seed',seed,flush=True)
    subprocess.run([sys.executable,'-u',str(script),'--seed',str(seed)],cwd=str(src),check=True)
    p=source_wjct_checkpoint(src,seed)
    if not p:raise FileNotFoundError(f'WJCT checkpoint still missing after retraining: {src} seed={seed}')
    return p

def ensure_ce_checkpoint(dataset,seed,spec,obj,mf,sc,tr,va,device,cfg):
    p=ce_checkpoint(dataset,seed)
    if p.exists():return p
    seed_all(seed);model=build_model('tmsr_ce',int(spec['num_classes']),False)
    ptrain={'batch_size':int(os.getenv('ESWA_BATCH_SIZE',cfg['training']['batch_size'])),'num_workers':int(cfg['training']['num_workers']),
            'epochs':int(sc['profile']['epochs']),'patience':int(sc['profile']['early_stop_patience']),'warmup_epochs':int(sc['profile']['warmup_epochs']),
            'lr':float(cfg['training']['lr']),'min_lr_ratio':float(sc['profile']['min_lr_ratio']),'weight_decay':float(cfg['training']['weight_decay']),
            'grad_clip_norm':float(cfg['training']['grad_clip_norm']),'num_classes':int(spec['num_classes'])}
    print(f'CE CHECKPOINT MISSING -> training dataset={dataset} seed={seed}',flush=True)
    model,best=train_ce(model,tr,va,device,ptrain,seed,tag=f'robust_{dataset}_ce_s{seed}')
    p.parent.mkdir(parents=True,exist_ok=True);torch.save({'state_dict':model.state_dict(),'seed':seed,'dataset':dataset,'best_epoch':best['epoch'],'val':best['val']},p)
    print('SAVED CE CHECKPOINT',p,flush=True);return p

def eval_one(dataset,seed,force=False):
    cfg=load_cfg();rc=load_robust_cfg();device=choose_device(cfg['runtime']['device']);_,spec,src,obj,mf,sc,tr,va,te=load_source_bundle(dataset,seed)
    outbase=ROOT/'outputs'/'wjct_robustness'/dataset/f'seed{seed}'
    ceout=outbase/'ce.json';wjout=outbase/'wjct.json'
    if ceout.exists() and wjout.exists() and not force:
        print('SKIP existing paired robustness',dataset,seed);return
    cp=ensure_ce_checkpoint(dataset,seed,spec,obj,mf,sc,tr,va,device,cfg);wp=ensure_wjct_checkpoint(src,seed)
    b=int(os.getenv('ESWA_BATCH_SIZE',rc['evaluation']['batch_size']));nw=int(rc['evaluation']['num_workers']);Q=int(rc['evaluation']['quarters']);K=int(rc['evaluation']['stream_context_chunks']);drops=tuple(rc['evaluation']['stream_drop_counts'])
    for label,path,out in [('ce',cp,ceout),('wjct',wp,wjout)]:
        if out.exists() and not force:print('SKIP',out);continue
        model=build_model('tmsr_ce',int(spec['num_classes']),False).to(device);model.load_state_dict(checkpoint_state(path),strict=True);model.eval()
        t=eval_temporal_feature_missing(model,te,obj,dataset,int(spec['num_classes']),device,b,nw,Q)
        s=eval_stream_missing_chunks(t['clean_logits'],t['y'],t['rid'],t['ci'],int(spec['num_classes']),K,drops)
        result={'dataset':dataset,'seed':int(seed),'training':label,'protocol':mf.get('protocol',spec['protocol_label']),
                'checkpoint':str(path),'feature_missing':{k:v for k,v in t.items() if k not in ('clean_logits','y','rid','ci','g')},'stream_missing':s,
                'claim_note':'Feature-drop conditions remove temporal quarters after the shared TMSR backbone, matching WJCT jackknife training. Stream-drop conditions remove entire 3-s chunks only at causal aggregation time.'}
        save_json(result,out);print('SAVED',out,flush=True);del model
        if torch.cuda.is_available():torch.cuda.empty_cache()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=DATASETS+('all',),default='all');ap.add_argument('--mode',choices=['core','full'],default='core');ap.add_argument('--seeds',nargs='*',type=int);ap.add_argument('--force',action='store_true');a=ap.parse_args()
    rc=load_robust_cfg();seeds=a.seeds or list(rc['seeds'][a.mode]);datasets=DATASETS if a.dataset=='all' else (a.dataset,)
    for ds in datasets:
        for seed in seeds: eval_one(ds,int(seed),a.force)
if __name__=='__main__':main()
