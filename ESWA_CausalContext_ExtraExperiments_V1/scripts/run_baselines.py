#!/usr/bin/env python3
from __future__ import annotations
import argparse,os,sys,time,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models import build_model,count_params,approximate_macs
from scripts.common import load_cfg,load_source_bundle,seed_all,choose_device,evaluate_model,save_json
from scripts.train_utils import train_ce

def latency_ms(model,device,batch=1,repeats=50,warmup=10):
    x=torch.randn(batch,1,128,47,device=device);model.eval()
    with torch.no_grad():
        for _ in range(warmup):model(x)
        if device.type=='cuda':torch.cuda.synchronize()
        t=time.perf_counter()
        for _ in range(repeats):model(x)
        if device.type=='cuda':torch.cuda.synchronize()
    return 1000*(time.perf_counter()-t)/repeats

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',choices=['shipsear','deepship','wolfset'],required=True);ap.add_argument('--mode',choices=['core','full'],default='core');ap.add_argument('--models',nargs='*');ap.add_argument('--seeds',nargs='*',type=int);ap.add_argument('--force',action='store_true');a=ap.parse_args()
    cfg=load_cfg();ex=cfg['experiments']['same_protocol_baselines'];models=a.models or list(ex['models']);seeds=a.seeds or list(ex['core_seeds' if a.mode=='core' else 'full_seeds']);device=choose_device(cfg['runtime']['device'])
    for seed in seeds:
      _,spec,src,obj,mf,sc,tr,va,te=load_source_bundle(a.dataset,seed)
      for name in models:
        # TMSR-CE is produced by the dedicated 10-seed experiment; reuse it instead of retraining here.
        if name=='tmsr_ce':
            src_eval=ROOT/'outputs'/'ce_multiseed'/a.dataset/f'seed{seed}'/'eval.json';dst=ROOT/'outputs'/'baselines'/a.dataset/name/f'seed{seed}'/'eval.json'
            if src_eval.exists():
                dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(src_eval.read_bytes());print('REUSE',src_eval,'->',dst);continue
            print('WARN tmsr_ce missing; run scripts/run_ce_multiseed.py first');continue
        out=ROOT/'outputs'/'baselines'/a.dataset/name/f'seed{seed}'/'eval.json'
        if out.exists() and not a.force:print('SKIP existing',out);continue
        seed_all(seed);model=build_model(name,int(spec['num_classes']),bool(ex['pretrained']))
        p={'batch_size':int(os.getenv('ESWA_BATCH_SIZE',cfg['training']['batch_size'])),'num_workers':int(cfg['training']['num_workers']),
           'epochs':int(sc['profile']['epochs']),'patience':int(sc['profile']['early_stop_patience']),'warmup_epochs':int(sc['profile']['warmup_epochs']),
           'lr':float(cfg['training']['lr']),'min_lr_ratio':float(sc['profile']['min_lr_ratio']),'weight_decay':float(cfg['training']['weight_decay']),
           'grad_clip_norm':float(cfg['training']['grad_clip_norm']),'num_classes':int(spec['num_classes'])}
        print(f'\n=== BASELINE dataset={a.dataset} model={name} seed={seed} train/val/test={len(tr)}/{len(va)}/{len(te)} device={device} ===')
        model,best=train_ce(model,tr,va,device,p,seed,tag=f'{a.dataset}_{name}_s{seed}')
        ev=evaluate_model(model,te,obj,a.dataset,int(spec['num_classes']),device,p['batch_size'],p['num_workers'],int(ex['context_chunks']))
        ev.update({'dataset':a.dataset,'seed':seed,'protocol':mf.get('protocol',spec['protocol_label']),'model':name,'training':'ce_only','best_epoch':best['epoch'],'val':best['val'],'params':count_params(model),'approx_macs_3s':approximate_macs(model.to(device)),'latency_ms_batch1':latency_ms(model,device)})
        save_json(ev,out);print('SAVED',out)
        if bool(ex['save_checkpoints']):torch.save({'state_dict':model.state_dict(),'seed':seed,'model':name},out.parent/'best.pth')
        del model
        if torch.cuda.is_available():torch.cuda.empty_cache()
      del obj,tr,va,te
      if torch.cuda.is_available():torch.cuda.empty_cache()
if __name__=='__main__':main()
