from __future__ import annotations
import copy, math
from pathlib import Path
import torch
import torch.nn.functional as F
from .metrics import classification_metrics, recording_balanced_accuracy
from .cbjs_trainer import WeightedContextWindowSampler, _fetch_group_batch, make_loader

@torch.no_grad()
def evaluate_full(model,loader,device):
    model.eval(); ys=[]; ps=[]; rr=[]; losses=[]
    for x,y,rid,ci,gi in loader:
        x=x.float().to(device,non_blocking=True); y=y.to(device,non_blocking=True)
        z=model(x); loss=F.cross_entropy(z,y,reduction='none')
        ys.extend(y.cpu().tolist()); ps.extend(z.argmax(1).cpu().tolist()); rr.extend(rid.tolist()); losses.extend(loss.cpu().tolist())
    m=classification_metrics(ys,ps); m['recording_balanced_accuracy']=recording_balanced_accuracy(ys,ps,rr); m['mean_ce']=float(sum(losses)/max(1,len(losses)))
    return m

def wjct_losses(model,feat,labels,G,K,quarters=4):
    """Worst-case Jackknife Consistency Training.

    One backbone pass creates the feature map. The loss has exactly three equal terms:
      1) full 3-s clip CE;
      2) per-clip worst CE among all four leave-one-quarter-out temporal views;
      3) 30-s CBJS mean-logit bag CE from full-view clip logits.

    The worst quarter is selected separately for every clip. There is no teacher/KD,
    no extra audio, and no test-time jackknife ensemble.
    """
    C=int(model.classifier.out_features); Q=int(quarters)
    zfull=model.logits_from_features(feat).reshape(G,K,C)
    yclip=labels[:,None].expand(G,K).reshape(-1)
    full_ce=F.cross_entropy(zfull.reshape(G*K,C),yclip)

    # [G,K,Q,C], same backbone features, shared moment head/classifier.
    jviews=[]
    for q in range(Q):
        jf=model.leave_quarter_out(feat,q,Q)
        jviews.append(model.logits_from_features(jf).reshape(G,K,C))
    zj=torch.stack(jviews,dim=2)
    targets=labels[:,None,None].expand(G,K,Q).reshape(-1)
    ce_all=F.cross_entropy(zj.reshape(G*K*Q,C),targets,reduction='none').reshape(G,K,Q)
    worst_vals,worst_q=ce_all.max(dim=2)
    worst_ce=worst_vals.mean()

    bag_logits=zfull.mean(dim=1)
    bag_ce=F.cross_entropy(bag_logits,labels)
    loss=(full_ce+worst_ce+bag_ce)/3.0

    with torch.no_grad():
        pred_all=zj.argmax(dim=3) # [G,K,Q]
        worst_pred=pred_all.gather(2,worst_q.unsqueeze(-1)).squeeze(-1)
        hist=torch.bincount(worst_q.reshape(-1),minlength=Q).float(); hist=hist/hist.sum().clamp_min(1)
        st={
            'full_ce':float(full_ce.detach()),
            'worst_ce':float(worst_ce.detach()),
            'bag_ce':float(bag_ce.detach()),
            'full_acc':float((zfull.argmax(2)==labels[:,None]).float().mean()),
            'all_jack_acc':float((pred_all==labels[:,None,None]).float().mean()),
            'worst_acc':float((worst_pred==labels[:,None]).float().mean()),
            'bag_acc':float((bag_logits.argmax(1)==labels).float().mean()),
            'worst_hist':[float(x) for x in hist.cpu()],
        }
    return loss,st

def train_wjct(model,train_ds,val_ds,device,p,cbjs,wjct,seed,outdir,tag='wjct_tmsr'):
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    ne=int(p['epochs']); pat=int(p['early_stop_patience']); warm=max(0,int(p['warmup_epochs'])); lr=float(p['lr']); minr=float(p['min_lr_ratio'])
    model=model.to(device); va=make_loader(val_ds,int(p['batch_size']),False,seed,0,device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=float(p['weight_decay']))
    sampler=WeightedContextWindowSampler(train_ds,cbjs['clips_per_context'],cbjs['contexts_per_batch'],seed)
    quarters=int(wjct['quarters']); best=None; bad=0
    for ep in range(1,ne+1):
        if warm>0 and ep<=warm: cur=lr*ep/warm
        else:
            t=(ep-warm)/max(1,ne-warm); cur=lr*(minr+(1-minr)*0.5*(1+math.cos(math.pi*t)))
        for g in opt.param_groups:g['lr']=cur
        model.train(); steps=int(cbjs['steps_per_epoch'])
        sums={k:0.0 for k in ['loss','full','worst','bag','fullacc','alljackacc','worstacc','bagacc']}; hist=torch.zeros(quarters)
        for _ in range(steps):
            groups=sampler.sample_indices(); x,y,_=_fetch_group_batch(train_ds,groups,device); G,K=x.shape[:2]
            opt.zero_grad(set_to_none=True)
            feat=model.forward_features(x.reshape(G*K,*x.shape[2:]))
            loss,st=wjct_losses(model,feat,y,G,K,quarters)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),float(p['grad_clip_norm'])); opt.step()
            sums['loss']+=float(loss.detach()); sums['full']+=st['full_ce']; sums['worst']+=st['worst_ce']; sums['bag']+=st['bag_ce']
            sums['fullacc']+=st['full_acc']; sums['alljackacc']+=st['all_jack_acc']; sums['worstacc']+=st['worst_acc']; sums['bagacc']+=st['bag_acc']; hist+=torch.tensor(st['worst_hist'])
        # Selection matches actual deployment: one ordinary full 3-s forward pass.
        vm=evaluate_full(model,va,device)
        hh=(hist/hist.sum().clamp_min(1)).tolist(); hs='/'.join(f'{100*x:.0f}' for x in hh)
        print(f'[{tag}] ep={ep:03d} lr={cur:.2e} loss={sums["loss"]/steps:.4f} fullCE={sums["full"]/steps:.4f} worstCE={sums["worst"]/steps:.4f} bagCE={sums["bag"]/steps:.4f} fullAcc={100*sums["fullacc"]/steps:.1f}% allJKAcc={100*sums["alljackacc"]/steps:.1f}% worstAcc={100*sums["worstacc"]/steps:.1f}% bagAcc={100*sums["bagacc"]/steps:.1f}% worstQ%={hs} | valFullAcc={100*vm["accuracy"]:.2f}% F1={100*vm["macro_f1"]:.2f}%')
        key=(-vm['accuracy'],-vm['macro_f1'],vm['mean_ce'])
        if best is None or key<best['key']:
            best={'key':key,'epoch':ep,'state':copy.deepcopy(model.state_dict()),'val':vm}; bad=0
        else: bad+=1
        if bad>pat:
            print(f'[{tag}] early stop after {bad} epochs without full-view validation-accuracy improvement'); break
    model.load_state_dict(best['state']); torch.save({'state_dict':best['state'],'epoch':best['epoch'],'val':best['val'],'seed':seed,'tag':tag},out/'best.pth')
    return model,best
