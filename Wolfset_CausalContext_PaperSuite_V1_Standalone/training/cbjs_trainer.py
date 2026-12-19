from __future__ import annotations
import copy, math, random
from pathlib import Path
from collections import defaultdict
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from .metrics import classification_metrics, recording_balanced_accuracy


def make_loader(ds,batch_size,shuffle,seed,num_workers=0,device=None):
    gen=torch.Generator().manual_seed(int(seed)) if shuffle else None
    return DataLoader(ds,batch_size=int(batch_size),shuffle=shuffle,generator=gen,num_workers=int(num_workers),pin_memory=(device is not None and device.type=='cuda'))

@torch.no_grad()
def evaluate_logits(model,loader,device):
    model.eval(); ys=[]; ps=[]; rr=[]; losses=[]
    for x,y,rid,ci,gi in loader:
        x=x.float().to(device,non_blocking=True); y=y.to(device,non_blocking=True)
        z=model(x); loss=F.cross_entropy(z,y,reduction='none')
        ys.extend(y.cpu().tolist()); ps.extend(z.argmax(1).cpu().tolist()); rr.extend(rid.tolist()); losses.extend(loss.cpu().tolist())
    m=classification_metrics(ys,ps); m['recording_balanced_accuracy']=recording_balanced_accuracy(ys,ps,rr); m['mean_ce']=float(sum(losses)/max(1,len(losses)))
    return m

class WeightedContextWindowSampler:
    """Samples contiguous same-recording K-clip windows.

    Recordings are sampled proportional to the number of possible K-clip windows,
    rather than uniformly by recording. This keeps the training distribution closer
    to ordinary clip-level sampling and isolates the context-supervision variable.
    """
    def __init__(self, ds, clips_per_context=10, contexts_per_batch=12, seed=0):
        self.ds=ds; self.k=int(clips_per_context); self.g=int(contexts_per_batch); self.rng=random.Random(int(seed))
        by=defaultdict(list)
        for local_i,(rid,ci) in enumerate(zip(ds.recording_id.tolist(),ds.clip_index.tolist())):
            by[int(rid)].append((int(ci),local_i))
        self.by={r:sorted(v) for r,v in by.items() if len(v)>=2}
        self.recordings=sorted(self.by)
        if not self.recordings: raise RuntimeError('no recordings for context sampler')
        self.weights=[]
        for r in self.recordings:
            n=len(self.by[r]); self.weights.append(max(1,n-min(self.k,n)+1))
    def sample_indices(self):
        chosen=self.rng.choices(self.recordings,weights=self.weights,k=self.g)
        groups=[]
        for r in chosen:
            arr=self.by[r]; n=len(arr); k=min(self.k,n)
            if n<=k: sel=[x[1] for x in arr]
            else:
                start=self.rng.randint(0,n-k); sel=[arr[j][1] for j in range(start,start+k)]
            if len(sel)<self.k:
                base=list(sel)
                while len(sel)<self.k: sel.append(base[len(sel)%len(base)])
            groups.append(sel[:self.k])
        return groups


def _fetch_group_batch(ds, groups, device):
    xs=[]; ys=[]; rids=[]
    for g in groups:
        gx=[]; gy=[]; gr=[]
        for i in g:
            x,y,rid,ci,gi=ds[i]; gx.append(x); gy.append(int(y)); gr.append(int(rid))
        if len(set(gy))!=1 or len(set(gr))!=1: raise RuntimeError('same-recording group contract failed')
        xs.append(torch.stack(gx)); ys.append(gy[0]); rids.append(gr[0])
    return torch.stack(xs).float().to(device), torch.tensor(ys,dtype=torch.long,device=device), rids


def cbjs_losses(logits, labels):
    """Clip-Bag Joint Supervision.

    logits: [G,K,C], labels: [G]
    1) every 3-s clip is supervised by the true class;
    2) the mean-logit K-clip bag is supervised by the same class;
    3) no peer imitation / KD / teacher target is used.

    Equal averaging keeps the loss scale close to ordinary CE and introduces no
    tunable loss weight.
    """
    G,K,C=logits.shape
    y=labels[:,None].expand(G,K).reshape(-1)
    clip_ce=F.cross_entropy(logits.reshape(G*K,C),y)
    bag_logits=logits.mean(dim=1)
    bag_ce=F.cross_entropy(bag_logits,labels)
    total=0.5*(clip_ce+bag_ce)
    with torch.no_grad():
        bag_acc=float((bag_logits.argmax(1)==labels).float().mean().item())
        clip_acc=float((logits.argmax(2)==labels[:,None]).float().mean().item())
        disagreement=float((logits.argmax(2)!=bag_logits.argmax(1)[:,None]).float().mean().item())
    return total,{'clip_ce':float(clip_ce.detach()),'bag_ce':float(bag_ce.detach()),'bag_acc':bag_acc,'clip_acc':clip_acc,'clip_bag_disagreement':disagreement}


def train_cbjs(model,train_ds,val_ds,device,p,cbjs,seed,outdir,tag='cbjs_tmsr'):
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    ne=int(p['epochs']); pat=int(p['early_stop_patience']); warm=max(0,int(p['warmup_epochs'])); lr=float(p['lr']); minr=float(p['min_lr_ratio'])
    model=model.to(device); va=make_loader(val_ds,int(p['batch_size']),False,seed,0,device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=float(p['weight_decay']))
    sampler=WeightedContextWindowSampler(train_ds,cbjs['clips_per_context'],cbjs['contexts_per_batch'],seed)
    best=None; bad=0
    for ep in range(1,ne+1):
        if warm>0 and ep<=warm: cur=lr*ep/warm
        else:
            t=(ep-warm)/max(1,ne-warm); cur=lr*(minr+(1-minr)*0.5*(1+math.cos(math.pi*t)))
        for g in opt.param_groups:g['lr']=cur
        model.train(); sums={'loss':0.0,'clip':0.0,'bag':0.0,'bagacc':0.0,'clipacc':0.0,'dis':0.0}; steps=int(cbjs['steps_per_epoch'])
        for _ in range(steps):
            groups=sampler.sample_indices(); x,y,_=_fetch_group_batch(train_ds,groups,device); G,K=x.shape[:2]
            opt.zero_grad(set_to_none=True); z=model(x.reshape(G*K,*x.shape[2:])).reshape(G,K,-1)
            loss,st=cbjs_losses(z,y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),float(p['grad_clip_norm'])); opt.step()
            sums['loss']+=float(loss.detach()); sums['clip']+=st['clip_ce']; sums['bag']+=st['bag_ce']; sums['bagacc']+=st['bag_acc']; sums['clipacc']+=st['clip_acc']; sums['dis']+=st['clip_bag_disagreement']
        vm=evaluate_logits(model,va,device)
        print(f'[{tag}] ep={ep:03d} lr={cur:.2e} trainLoss={sums["loss"]/steps:.4f} clipCE={sums["clip"]/steps:.4f} bagCE={sums["bag"]/steps:.4f} bagAcc={100*sums["bagacc"]/steps:.1f}% clipAcc={100*sums["clipacc"]/steps:.1f}% disagree={100*sums["dis"]/steps:.1f}% | valAcc={100*vm["accuracy"]:.2f}% F1={100*vm["macro_f1"]:.2f}%')
        key=(-vm['accuracy'],-vm['macro_f1'],vm['mean_ce'])
        if best is None or key<best['key']:
            best={'key':key,'epoch':ep,'state':copy.deepcopy(model.state_dict()),'val':vm}; bad=0
        else: bad+=1
        if bad>pat:
            print(f'[{tag}] early stop after {bad} epochs without validation-accuracy improvement'); break
    model.load_state_dict(best['state']); torch.save({'state_dict':best['state'],'epoch':best['epoch'],'val':best['val'],'seed':seed,'tag':tag},out/'best.pth')
    return model,best
