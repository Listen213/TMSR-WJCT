from __future__ import annotations
import copy
from pathlib import Path
import torch
import torch.nn.functional as F
from .common import make_loader,classification_metrics,balanced_accuracy_by_group,lr_for_epoch

def train_ce(model,train_ds,val_ds,device,params,seed,tag='ce'):
    batch=int(params['batch_size']);workers=int(params['num_workers']);epochs=int(params['epochs']);pat=int(params['patience']);warm=int(params['warmup_epochs']);base=float(params['lr']);minr=float(params['min_lr_ratio'])
    tr=make_loader(train_ds,batch,True,seed,workers,device);va=make_loader(val_ds,batch,False,seed,workers,device)
    model=model.to(device);opt=torch.optim.AdamW(model.parameters(),lr=base,weight_decay=float(params['weight_decay']));best=None;bad=0
    for ep in range(1,epochs+1):
        lr=lr_for_epoch(ep,epochs,warm,base,minr)
        for g in opt.param_groups:g['lr']=lr
        model.train();losses=[]
        for x,y,*_ in tr:
            x=x.float().to(device,non_blocking=True);y=y.to(device,non_blocking=True);opt.zero_grad(set_to_none=True);z=model(x);loss=F.cross_entropy(z,y);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float(params['grad_clip_norm']));opt.step();losses.append(float(loss.detach()))
        model.eval();ys=[];ps=[];ces=[]
        with torch.no_grad():
            for x,y,*_ in va:
                x=x.float().to(device,non_blocking=True);y=y.to(device,non_blocking=True);z=model(x);ces.extend(F.cross_entropy(z,y,reduction='none').cpu().tolist());ys.extend(y.cpu().tolist());ps.extend(z.argmax(1).cpu().tolist())
        vm=classification_metrics(ys,ps,params['num_classes']);vm['mean_ce']=float(sum(ces)/max(1,len(ces)))
        print(f'[{tag}] ep={ep:03d} lr={lr:.2e} trainCE={sum(losses)/max(1,len(losses)):.4f} valAcc={100*vm["accuracy"]:.2f}% valF1={100*vm["macro_f1"]:.2f}%')
        key=(-vm['accuracy'],-vm['macro_f1'],vm['mean_ce'])
        if best is None or key<best['key']:
            best={'key':key,'epoch':ep,'state':copy.deepcopy(model.state_dict()),'val':vm};bad=0
        else:bad+=1
        if bad>pat:
            print(f'[{tag}] early stop: {bad} epochs without improvement');break
    model.load_state_dict(best['state']);return model,best
