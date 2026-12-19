#!/usr/bin/env python3
from __future__ import annotations
import argparse, copy, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg,load_dataset,seed_all,choose_device,lr_at,evaluate,metrics,save_json
from models import build_model
from models.lhknet_reimpl import lhk_loss

def validate(model,ds,device,batch_size,num_workers):
    model.eval();ys=[];ps=[];losses=[]
    loader=DataLoader(ds,batch_size=batch_size,shuffle=False,num_workers=num_workers,pin_memory=(device.type=='cuda'))
    with torch.inference_mode():
        for x,y,*_ in loader:
            x=x.float().to(device,non_blocking=True);y=y.to(device,non_blocking=True);z=model(x);losses.extend(F.cross_entropy(z,y,reduction='none').cpu().tolist());ys.extend(y.cpu().tolist());ps.extend(z.argmax(1).cpu().tolist())
    m=metrics(ys,ps);m['mean_ce']=float(np.mean(losses));return m

def set_lhk_phase(model,phase):
    # Paper-guided progressive schedule: branch-specialization phase freezes
    # the fusion/classification parameters while branch/stem/aux-head parameters
    # remain trainable. Joint phase unfreezes everything.
    for p in model.parameters():p.requires_grad_(True)
    if phase=='specialize':
        for module in [model.askf,model.classifier]:
            for p in module.parameters():p.requires_grad_(False)

def train_one(dataset,model_name,seed,force=False):
    cfg=load_cfg();num_classes=5 if dataset=='shipsear' else 4;out=ROOT/'outputs'/'modern_baselines'/dataset/model_name/f'seed{seed}';evp=out/'eval.json';ckp=out/'model.pth'
    if evp.exists() and ckp.exists() and not force:
        print('SKIP existing',evp);return
    _,_,tr,va,te=load_dataset(dataset,seed);seed_all(seed);device=choose_device(cfg['runtime']['device']);m=build_model(model_name,num_classes,cfg).to(device)
    tcfg=cfg['training'];epochs=int(tcfg['shipsear_epochs'] if dataset=='shipsear' else (tcfg['deepship_epochs'] if dataset=='deepship' else tcfg['wolfset_epochs']));pat=int(tcfg['shipsear_patience'] if dataset=='shipsear' else (tcfg['deepship_patience'] if dataset=='deepship' else tcfg['wolfset_patience']));bs=int(tcfg['batch_size']);nw=int(tcfg['num_workers'])
    loader=DataLoader(tr,batch_size=bs,shuffle=True,num_workers=nw,pin_memory=(device.type=='cuda'),generator=torch.Generator().manual_seed(seed))
    opt=torch.optim.AdamW(m.parameters(),lr=float(tcfg['lr']),weight_decay=float(tcfg['weight_decay'])); scaler=torch.cuda.amp.GradScaler(enabled=bool(tcfg.get('amp',True)) and device.type=='cuda')
    best=None;bad=0;t0=time.perf_counter();peak=0
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    for ep in range(1,epochs+1):
        lr=lr_at(ep,epochs,int(tcfg['warmup_epochs']),float(tcfg['lr']),float(tcfg['min_lr_ratio']))
        for g in opt.param_groups:g['lr']=lr
        m.train();run=0.0;n=0
        for x,y,*_ in loader:
            x=x.float().to(device,non_blocking=True);y=y.to(device,non_blocking=True);opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                if model_name=='lhknet_reimpl':
                    lcfg=cfg['modern_baselines']['lhknet'];phase='main' if ep<=int(lcfg['warmup_main_only_epochs']) else ('specialize' if ep<=int(lcfg['branch_specialization_until_epoch']) else 'joint')
                    set_lhk_phase(m,phase)
                    loss,_=lhk_loss(m,x,y,alpha=float(lcfg['aux_alpha']),beta=float(lcfg['diversity_beta']),phase='main' if phase=='main' else 'joint')
                else:loss=F.cross_entropy(m(x),y)
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),float(tcfg['grad_clip_norm']));scaler.step(opt);scaler.update();run+=float(loss.detach())*len(y);n+=len(y)
        vm=validate(m,va,device,int(tcfg['eval_batch_size']),nw);key=(-vm['accuracy'],-vm['macro_f1'],vm['mean_ce'])
        print(f'[{dataset} {model_name} seed={seed}] ep={ep:03d} loss={run/max(1,n):.4f} valAcc={100*vm["accuracy"]:.2f}% valF1={100*vm["macro_f1"]:.2f}%')
        if best is None or key<best['key']:
            best={'key':key,'epoch':ep,'state':copy.deepcopy(m.state_dict()),'val':vm};bad=0
        else:bad+=1
        if model_name=='lhknet_reimpl':
            specialize_until=int(cfg['modern_baselines']['lhknet']['branch_specialization_until_epoch'])
            if ep==specialize_until: bad=0
            if ep>specialize_until and bad>pat:break
        elif bad>pat:break
    train_seconds=time.perf_counter()-t0
    if device.type=='cuda':peak=torch.cuda.max_memory_allocated(device)/(1024**2)
    m.load_state_dict(best['state']);out.mkdir(parents=True,exist_ok=True);torch.save({'state_dict':best['state'],'seed':seed,'dataset':dataset,'model':model_name,'epoch':best['epoch'],'val':best['val']},ckp)
    ev=evaluate(m,te,device,int(tcfg['eval_batch_size']),nw)
    row={'dataset':dataset,'model':model_name,'seed':int(seed),'params':sum(p.numel() for p in m.parameters()),'best_epoch':int(best['epoch']),'train_seconds':float(train_seconds),'peak_train_gpu_mb':float(peak),'all3_acc_pct':100*ev['all_test_3s']['accuracy'],'all3_f1_pct':100*ev['all_test_3s']['macro_f1'],'paired3_acc_pct':100*ev['paired_subset_first3s']['accuracy'],'paired3_f1_pct':100*ev['paired_subset_first3s']['macro_f1'],'acc30_pct':100*ev['paired_subset_30s']['accuracy'],'f1_30_pct':100*ev['paired_subset_30s']['macro_f1'],'gain_pp':ev['context_gain_pp'],'n_full30':ev['n_full30']}
    save_json({'row':row,'eval':ev,'val':best['val']},evp);print('DONE',row)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--datasets',nargs='*',choices=['shipsear','deepship','wolfset']);ap.add_argument('--models',nargs='*');ap.add_argument('--seeds',nargs='*',type=int);ap.add_argument('--force',action='store_true');a=ap.parse_args();cfg=load_cfg()
    datasets=a.datasets or cfg['modern_baselines']['datasets'];models=a.models or cfg['modern_baselines']['models'];seeds=a.seeds or cfg['seeds']
    for d in datasets:
        for name in models:
            for seed in seeds:train_one(d,name,int(seed),a.force)
if __name__=='__main__':main()
