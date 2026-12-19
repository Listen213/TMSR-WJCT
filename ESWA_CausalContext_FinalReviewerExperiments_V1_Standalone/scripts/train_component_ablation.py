#!/usr/bin/env python3
from __future__ import annotations
import argparse,copy,sys,time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg,load_dataset,seed_all,choose_device,ContextSampler,fetch_groups,lr_at,evaluate,metrics,save_json
from models.tmsr import TMSRNet

def val_metrics(model,ds,device,batch=256):
    model.eval();ys=[];ps=[];loss=[]
    loader=DataLoader(ds,batch_size=batch,shuffle=False,num_workers=0)
    with torch.inference_mode():
        for x,y,*_ in loader:
            y=y.to(device);z=model(x.float().to(device));ys.extend(y.cpu().tolist());ps.extend(z.argmax(1).cpu().tolist());loss.extend(F.cross_entropy(z,y,reduction='none').cpu().tolist())
    m=metrics(ys,ps);m['mean_ce']=float(np.mean(loss));return m

def loss_for_variant(model,feat,labels,G,K,variant,Q=4):
    C=model.classifier.out_features;z=model.logits_from_features(feat).reshape(G,K,C);ycl=labels[:,None].expand(G,K).reshape(-1);full=F.cross_entropy(z.reshape(-1,C),ycl);bag=F.cross_entropy(z.mean(1),labels)
    if variant=='context_full':return full,{'full':float(full.detach()),'bag':None,'jack':None}
    if variant=='full_bag':return 0.5*(full+bag),{'full':float(full.detach()),'bag':float(bag.detach()),'jack':None}
    j=[]
    for q in range(Q):
        jz=model.logits_from_features(model.leave_quarter_out(feat,q,Q));j.append(F.cross_entropy(jz,ycl,reduction='none').reshape(G,K))
    J=torch.stack(j,dim=2);jack=J.mean() if variant=='mean_jk_bag' else J.max(dim=2).values.mean()
    return (full+jack+bag)/3.0,{'full':float(full.detach()),'bag':float(bag.detach()),'jack':float(jack.detach())}

def train_variant(seed,variant,outroot,force=False):
    cfg=load_cfg();out=outroot/f'seed{seed}'/variant;evp=out/'eval.json';ckp=out/'model.pth'
    if evp.exists() and ckp.exists() and not force:print('SKIP',evp);return
    _,_,tr,va,te=load_dataset('shipsear',seed);device=choose_device(cfg['runtime']['device']);seed_all(seed);model=TMSRNet(num_classes=5).to(device);t=cfg['training'];c=cfg['context_training']
    if ckp.exists() and not force:
        q=torch.load(ckp,map_location='cpu',weights_only=False);model.load_state_dict(q['state_dict'] if isinstance(q,dict) and 'state_dict' in q else q);model=model.to(device)
        ev=evaluate(model,te,device,int(t['eval_batch_size']),0);row={'seed':int(seed),'variant':variant,'params':sum(p.numel() for p in model.parameters()),'best_epoch':int(q.get('epoch',-1)) if isinstance(q,dict) else -1,'train_seconds':float('nan'),'peak_train_gpu_mb':float('nan'),'all3_acc_pct':100*ev['all_test_3s']['accuracy'],'all3_f1_pct':100*ev['all_test_3s']['macro_f1'],'paired3_acc_pct':100*ev['paired_subset_first3s']['accuracy'],'paired3_f1_pct':100*ev['paired_subset_first3s']['macro_f1'],'acc30_pct':100*ev['paired_subset_30s']['accuracy'],'f1_30_pct':100*ev['paired_subset_30s']['macro_f1'],'gain_pp':ev['context_gain_pp'],'n_full30':ev['n_full30']}
        save_json({'row':row,'eval':ev,'imported_checkpoint':str(ckp)},evp);print('EVALUATED imported checkpoint',row);return
    sam=ContextSampler(tr,int(c['clips_per_context']),int(c['shipsear_contexts_per_batch']),seed);opt=torch.optim.AdamW(model.parameters(),lr=float(t['lr']),weight_decay=float(t['weight_decay']));best=None;bad=0;t0=time.perf_counter()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    for ep in range(1,int(t['shipsear_epochs'])+1):
        lr=lr_at(ep,int(t['shipsear_epochs']),int(t['warmup_epochs']),float(t['lr']),float(t['min_lr_ratio']))
        for g in opt.param_groups:g['lr']=lr
        model.train();run=0.0
        for _ in range(int(c['shipsear_steps_per_epoch'])):
            x,y=fetch_groups(tr,sam.sample(),device);G,K=x.shape[:2];opt.zero_grad(set_to_none=True);feat=model.forward_features(x.reshape(G*K,*x.shape[2:]));loss,_=loss_for_variant(model,feat,y,G,K,variant,int(c['quarters']));loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float(t['grad_clip_norm']));opt.step();run+=float(loss.detach())
        vm=val_metrics(model,va,device,int(t['eval_batch_size']));key=(-vm['accuracy'],-vm['macro_f1'],vm['mean_ce'])
        print(f'[{variant} seed={seed}] ep={ep:03d} loss={run/int(c["shipsear_steps_per_epoch"]):.4f} valAcc={100*vm["accuracy"]:.2f}% F1={100*vm["macro_f1"]:.2f}%')
        if best is None or key<best['key']:best={'key':key,'epoch':ep,'state':copy.deepcopy(model.state_dict()),'val':vm};bad=0
        else:bad+=1
        if bad>int(t['shipsear_patience']):break
    seconds=time.perf_counter()-t0;peak=torch.cuda.max_memory_allocated(device)/(1024**2) if device.type=='cuda' else 0.0;model.load_state_dict(best['state']);out.mkdir(parents=True,exist_ok=True);torch.save({'state_dict':best['state'],'seed':seed,'variant':variant,'epoch':best['epoch'],'val':best['val']},ckp)
    ev=evaluate(model,te,device,int(t['eval_batch_size']),0);row={'seed':int(seed),'variant':variant,'params':sum(p.numel() for p in model.parameters()),'best_epoch':int(best['epoch']),'train_seconds':float(seconds),'peak_train_gpu_mb':float(peak),'all3_acc_pct':100*ev['all_test_3s']['accuracy'],'all3_f1_pct':100*ev['all_test_3s']['macro_f1'],'paired3_acc_pct':100*ev['paired_subset_first3s']['accuracy'],'paired3_f1_pct':100*ev['paired_subset_first3s']['macro_f1'],'acc30_pct':100*ev['paired_subset_30s']['accuracy'],'f1_30_pct':100*ev['paired_subset_30s']['macro_f1'],'gain_pp':ev['context_gain_pp'],'n_full30':ev['n_full30']}
    save_json({'row':row,'eval':ev,'val':best['val']},evp);print('DONE',row)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',nargs='*',type=int);ap.add_argument('--variants',nargs='*');ap.add_argument('--force',action='store_true');ap.add_argument('--audit-dir',default='');a=ap.parse_args();cfg=load_cfg();seeds=a.seeds or cfg['seeds'];variants=a.variants or cfg['context_training']['variants'];outroot=ROOT/('outputs/training_cost_audit' if a.audit_dir else 'outputs/component_ablation')
    for seed in seeds:
        for v in variants:train_variant(int(seed),v,outroot,a.force)
if __name__=='__main__':main()
