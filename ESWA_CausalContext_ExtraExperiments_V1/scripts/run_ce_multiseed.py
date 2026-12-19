#!/usr/bin/env python3
from __future__ import annotations
import argparse,os,sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models import build_model,count_params,approximate_macs
from scripts.common import load_cfg,load_source_bundle,seed_all,choose_device,evaluate_model,save_json
from scripts.train_utils import train_ce

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['shipsear','deepship','wolfset'],required=True);ap.add_argument('--seeds',nargs='*',type=int);ap.add_argument('--force',action='store_true');a=ap.parse_args()
    cfg=load_cfg();seeds=a.seeds or list(cfg['experiments']['wjct_vs_ce']['seeds']);device=choose_device(cfg['runtime']['device'])
    for seed in seeds:
        out=ROOT/'outputs'/'ce_multiseed'/a.dataset/f'seed{seed}'/'eval.json'
        if out.exists() and not a.force:print('SKIP existing',out);continue
        seed_all(seed);_,spec,src,obj,mf,sc,tr,va,te=load_source_bundle(a.dataset,seed)
        model=build_model('tmsr_ce',int(spec['num_classes']),False)
        p={'batch_size':int(os.getenv('ESWA_BATCH_SIZE',cfg['training']['batch_size'])),'num_workers':int(cfg['training']['num_workers']),
           'epochs':int(sc['profile']['epochs']),'patience':int(sc['profile']['early_stop_patience']),'warmup_epochs':int(sc['profile']['warmup_epochs']),
           'lr':float(cfg['training']['lr']),'min_lr_ratio':float(sc['profile']['min_lr_ratio']),'weight_decay':float(cfg['training']['weight_decay']),
           'grad_clip_norm':float(cfg['training']['grad_clip_norm']),'num_classes':int(spec['num_classes'])}
        print(f'\n=== CE MULTISEED dataset={a.dataset} seed={seed} train/val/test={len(tr)}/{len(va)}/{len(te)} device={device} ===')
        model,best=train_ce(model,tr,va,device,p,seed,tag=f'{a.dataset}_tmsr_ce_s{seed}')
        ev=evaluate_model(model,te,obj,a.dataset,int(spec['num_classes']),device,p['batch_size'],p['num_workers'],10)
        ev.update({'dataset':a.dataset,'seed':seed,'protocol':mf.get('protocol',spec['protocol_label']),'model':'tmsr_ce','training':'ce_only','best_epoch':best['epoch'],'val':best['val'],'params':count_params(model),'approx_macs_3s':approximate_macs(model.to(device))})
        save_json(ev,out);print('SAVED',out)
        del model,obj,tr,va,te
        if torch.cuda.is_available():torch.cuda.empty_cache()
if __name__=='__main__':main()
