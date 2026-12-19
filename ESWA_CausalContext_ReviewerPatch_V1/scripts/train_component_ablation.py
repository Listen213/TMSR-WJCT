#!/usr/bin/env python3
from __future__ import annotations
import argparse,copy,sys,os
from pathlib import Path
import numpy as np,pandas as pd,torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.tmsr import build_tmsr
from scripts.common import load_cfg,load_shipsear,seed_all,choose_device,ContextSampler,fetch_groups,lr_at,evaluate,checkpoint_state,metrics,save_json

def val_metrics(model,ds,device,batch=256):
    model.eval();ys=[];ps=[];loss=[]
    loader=DataLoader(ds,batch_size=batch,shuffle=False,num_workers=0)
    with torch.no_grad():
        for x,y,*_ in loader:
            y=y.to(device);z=model(x.float().to(device));ys.extend(y.cpu().tolist());ps.extend(z.argmax(1).cpu().tolist());loss.extend(F.cross_entropy(z,y,reduction='none').cpu().tolist())
    m=metrics(ys,ps);m['mean_ce']=float(np.mean(loss));return m

def loss_for_variant(model,feat,labels,G,K,variant,Q=4):
    C=model.classifier.out_features;z=model.logits_from_features(feat).reshape(G,K,C);ycl=labels[:,None].expand(G,K).reshape(-1);full=F.cross_entropy(z.reshape(-1,C),ycl);bag=F.cross_entropy(z.mean(1),labels)
    if variant=='context_full': return full,{'full':float(full.detach()),'bag':None,'jack':None}
    if variant=='full_bag': return 0.5*(full+bag),{'full':float(full.detach()),'bag':float(bag.detach()),'jack':None}
    j=[]
    for q in range(Q):
        jz=model.logits_from_features(model.leave_quarter_out(feat,q,Q));j.append(F.cross_entropy(jz,ycl,reduction='none').reshape(G,K))
    J=torch.stack(j,dim=2)
    if variant=='mean_jk_bag': jack=J.mean()
    elif variant=='worst_jk_bag': jack=J.max(dim=2).values.mean()
    else: raise ValueError(variant)
    return (full+jack+bag)/3.0,{'full':float(full.detach()),'bag':float(bag.detach()),'jack':float(jack.detach())}

def train_variant(model,tr,va,device,cfg,seed,variant,outdir):
    t=cfg['training'];seed_all(seed);model=model.to(device);sam=ContextSampler(tr,t['clips_per_context'],t['contexts_per_batch'],seed);opt=torch.optim.AdamW(model.parameters(),lr=float(t['lr']),weight_decay=float(t['weight_decay']));best=None;bad=0
    for ep in range(1,int(t['epochs'])+1):
        lr=lr_at(ep,int(t['epochs']),int(t['warmup_epochs']),float(t['lr']),float(t['min_lr_ratio']))
        for g in opt.param_groups:g['lr']=lr
        model.train();sums={'loss':0.0,'full':0.0,'bag':0.0,'jack':0.0};n_bag=n_j=0
        for _ in range(int(t['steps_per_epoch'])):
            x,y=fetch_groups(tr,sam.sample(),device);G,K=x.shape[:2];opt.zero_grad(set_to_none=True);feat=model.forward_features(x.reshape(G*K,*x.shape[2:]));loss,st=loss_for_variant(model,feat,y,G,K,variant,int(t['quarters']));loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float(t['grad_clip_norm']));opt.step();sums['loss']+=float(loss.detach());sums['full']+=st['full']
            if st['bag'] is not None:sums['bag']+=st['bag'];n_bag+=1
            if st['jack'] is not None:sums['jack']+=st['jack'];n_j+=1
        vm=val_metrics(model,va,device,int(t['batch_size_eval']));key=(-vm['accuracy'],-vm['macro_f1'],vm['mean_ce'])
        print(f'[{variant} seed={seed}] ep={ep:03d} loss={sums["loss"]/t["steps_per_epoch"]:.4f} valAcc={100*vm["accuracy"]:.2f}% F1={100*vm["macro_f1"]:.2f}%')
        if best is None or key<best['key']:best={'key':key,'epoch':ep,'state':copy.deepcopy(model.state_dict()),'val':vm};bad=0
        else:bad+=1
        if bad>int(t['patience']):break
    model.load_state_dict(best['state']);outdir.mkdir(parents=True,exist_ok=True);torch.save({'state_dict':best['state'],'seed':seed,'variant':variant,'epoch':best['epoch'],'val':best['val']},outdir/'model.pth');return model,best

def reuse_checkpoint(cfg,ship_root,seed,variant):
    sp=cfg['shipsear_inputs']
    if variant=='worst_jk_bag':
        p=ship_root/sp['wjct_checkpoint_pattern_rel'].format(seed=seed)
        if p.exists(): return p
        alt=p.with_name('best.pth')
        return alt if alt.exists() else None
    if variant=='full_bag' and int(seed)==48:
        p=ship_root/sp['cbjs_seed48_checkpoint_rel']
        if p.exists(): return p
        alt=p.with_name('best.pth')
        return alt if alt.exists() else None
    return None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['core','full'],default='core');ap.add_argument('--seeds',nargs='*',type=int);ap.add_argument('--variants',nargs='*');ap.add_argument('--force',action='store_true');a=ap.parse_args()
    cfg=load_cfg();seeds=a.seeds or cfg['training']['core_seeds' if a.mode=='core' else 'full_seeds'];variants=a.variants or cfg['training']['variants'];device=choose_device(cfg['runtime']['device']);rows=[]
    for seed in seeds:
        ship_root,obj,mf,tr,va,te=load_shipsear(seed)
        for variant in variants:
            out=ROOT/'outputs'/'component_ablation'/f'seed{seed}'/variant;evp=out/'eval.json';own=out/'model.pth'
            if evp.exists() and not a.force:
                d=__import__('json').loads(evp.read_text());rows.append(d['row']);print('SKIP existing',evp);continue
            model=build_tmsr(cfg);src=None
            if own.exists() and not a.force:src=own
            else:src=reuse_checkpoint(cfg,ship_root,seed,variant)
            if src is not None:
                model.load_state_dict(checkpoint_state(src));print('REUSE checkpoint',src,'for',variant,'seed',seed)
            else:
                print('TRAIN missing variant',variant,'seed',seed)
                model,_=train_variant(model,tr,va,device,cfg,seed,variant,out)
            model=model.to(device).eval();ev=evaluate(model,te,device,int(cfg['training']['batch_size_eval']))
            row={'seed':int(seed),'variant':variant,'reused_from':str(src) if src is not None else '',
                 'all3_acc_pct':100*ev['all_test_3s']['accuracy'],'all3_f1_pct':100*ev['all_test_3s']['macro_f1'],
                 'paired3_acc_pct':100*ev['paired_subset_first3s']['accuracy'],'paired3_f1_pct':100*ev['paired_subset_first3s']['macro_f1'],
                 'acc30_pct':100*ev['paired_subset_30s']['accuracy'],'f1_30_pct':100*ev['paired_subset_30s']['macro_f1'],
                 'gain_pp':ev['context_gain_pp'],'n_full30':ev['n_full30']}
            save_json({'row':row,'eval':ev},evp);rows.append(row);print(row)
            del model
            if torch.cuda.is_available():torch.cuda.empty_cache()
        del obj,tr,va,te
    pd.DataFrame(rows).sort_values(['variant','seed']).to_csv(ROOT/'paper_tables'/'table_component_ablation_runs.csv',index=False)
    print('Saved',ROOT/'paper_tables'/'table_component_ablation_runs.csv')
if __name__=='__main__':main()
