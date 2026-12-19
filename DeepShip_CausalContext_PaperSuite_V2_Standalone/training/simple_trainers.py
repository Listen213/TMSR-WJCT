from __future__ import annotations
import copy,math
from pathlib import Path
import torch
import torch.nn.functional as F
from .cbjs_trainer import make_loader,WeightedContextWindowSampler,_fetch_group_batch,evaluate_logits,cbjs_losses


def _lr(ep,ne,warm,lr,minr):
    if warm>0 and ep<=warm:return lr*ep/warm
    t=(ep-warm)/max(1,ne-warm);return lr*(minr+(1-minr)*0.5*(1+math.cos(math.pi*t)))

def _update_best(model,vm,best,bad,ep):
    key=(-vm['accuracy'],-vm['macro_f1'],vm['mean_ce'])
    if best is None or key<best['key']:return {'key':key,'epoch':ep,'state':copy.deepcopy(model.state_dict()),'val':vm},0
    return best,bad+1

def train_ce(model,train_ds,val_ds,device,p,seed,outdir,tag='ce_only'):
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True);model=model.to(device);ne=int(p['epochs']);pat=int(p['early_stop_patience']);warm=int(p['warmup_epochs']);lr=float(p['lr']);minr=float(p['min_lr_ratio'])
    tr=make_loader(train_ds,int(p['batch_size']),True,seed,0,device);va=make_loader(val_ds,int(p['batch_size']),False,seed,0,device);opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=float(p['weight_decay']));best=None;bad=0
    for ep in range(1,ne+1):
        cur=_lr(ep,ne,warm,lr,minr)
        for g in opt.param_groups:g['lr']=cur
        model.train();losses=[]
        for x,y,*_ in tr:
            x=x.float().to(device);y=y.to(device);opt.zero_grad(set_to_none=True);z=model(x);loss=F.cross_entropy(z,y);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float(p['grad_clip_norm']));opt.step();losses.append(float(loss.detach()))
        vm=evaluate_logits(model,va,device);print(f'[{tag}] ep={ep:03d} lr={cur:.2e} loss={sum(losses)/len(losses):.4f} | valAcc={100*vm["accuracy"]:.2f}% F1={100*vm["macro_f1"]:.2f}%')
        best,bad=_update_best(model,vm,best,bad,ep)
        if bad>pat:break
    model.load_state_dict(best['state']);torch.save({'state_dict':best['state'],'epoch':best['epoch'],'val':best['val'],'seed':seed,'tag':tag},out/'model.pth');return model,best

def train_tjct(model,train_ds,val_ds,device,p,cbjs,seed,outdir,tag='tjct'):
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True);model=model.to(device);ne=int(p['epochs']);pat=int(p['early_stop_patience']);warm=int(p['warmup_epochs']);lr=float(p['lr']);minr=float(p['min_lr_ratio'])
    va=make_loader(val_ds,int(p['batch_size']),False,seed,0,device);opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=float(p['weight_decay']));sampler=WeightedContextWindowSampler(train_ds,cbjs['clips_per_context'],cbjs['contexts_per_batch'],seed);gen=torch.Generator().manual_seed(seed+731);best=None;bad=0
    for ep in range(1,ne+1):
        cur=_lr(ep,ne,warm,lr,minr)
        for g in opt.param_groups:g['lr']=cur
        model.train();sums=[0.,0.,0.,0.];steps=int(cbjs['steps_per_epoch'])
        for _ in range(steps):
            groups=sampler.sample_indices();x,y,_=_fetch_group_batch(train_ds,groups,device);G,K=x.shape[:2];opt.zero_grad(set_to_none=True);feat=model.forward_features(x.reshape(G*K,*x.shape[2:]));C=model.classifier.out_features
            z=model.logits_from_features(feat).reshape(G,K,C);yf=y[:,None].expand(G,K).reshape(-1);full=F.cross_entropy(z.reshape(-1,C),yf)
            q=int(torch.randint(0,4,(1,),generator=gen).item());jf=model.leave_quarter_out(feat,q,4);jz=model.logits_from_features(jf);jack=F.cross_entropy(jz,yf);bag=F.cross_entropy(z.mean(1),y);loss=(full+jack+bag)/3
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float(p['grad_clip_norm']));opt.step();sums[0]+=float(loss);sums[1]+=float(full);sums[2]+=float(jack);sums[3]+=float(bag)
        vm=evaluate_logits(model,va,device);print(f'[{tag}] ep={ep:03d} loss={sums[0]/steps:.4f} full={sums[1]/steps:.4f} jack={sums[2]/steps:.4f} bag={sums[3]/steps:.4f} | valAcc={100*vm["accuracy"]:.2f}% F1={100*vm["macro_f1"]:.2f}%')
        best,bad=_update_best(model,vm,best,bad,ep)
        if bad>pat:break
    model.load_state_dict(best['state']);torch.save({'state_dict':best['state'],'epoch':best['epoch'],'val':best['val'],'seed':seed,'tag':tag},out/'model.pth');return model,best
