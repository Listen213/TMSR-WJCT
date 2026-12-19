"""Read-only adapters to the user's existing AutoDL projects."""
from __future__ import annotations
import copy
import hashlib
import math
import random
import time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from models.tmsr import TMSRNet
from .core import ROOT, manifest_sha, split_audit, metric, read_json, evaluate_logits, array_sha

CACHE = {"shipsear":"official_power_allclips.pt", "deepship":"deepship_power_allclips.pt","wolfset":"wolfset_power_allclips.pt"}
NCLASSES = {"shipsear":5,"deepship":4,"wolfset":4}


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def torch_load(path):
    # These are the user's own trusted locally produced data caches / weights.
    return torch.load(path,map_location="cpu",weights_only=False)


def new_model(dataset):
    m=TMSRNet(NCLASSES[dataset])
    expected=177377 if dataset=="shipsear" else 177296
    if sum(p.numel() for p in m.parameters())!=expected:raise RuntimeError("Architecture parameter count mismatch")
    return m


class Subset(Dataset):
    def __init__(self,obj,indices,eps):
        self.obj=obj;self.indices=np.asarray(indices,dtype=np.int64);self.eps=float(eps)
        self.y=obj["y"][self.indices].cpu().numpy()
        self.rid=obj["recording_id"][self.indices].cpu().numpy()
        self.ci=obj["clip_index"][self.indices].cpu().numpy()
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        gi=int(self.indices[i])
        q=torch.log1p(torch.clamp(self.obj["x"][gi].float(),min=0.))
        q=(q-q.mean(dim=(-2,-1),keepdim=True))/(q.std(dim=(-2,-1),unbiased=False,keepdim=True)+self.eps)
        return q,self.obj["y"][gi].long()
    def get(self,loc):
        # Vectorized gather per matched context batch.
        gi=self.indices[np.asarray(loc)]
        q=torch.log1p(torch.clamp(self.obj["x"][gi].float(),min=0.))
        q=(q-q.mean(dim=(-2,-1),keepdim=True))/(q.std(dim=(-2,-1),unbiased=False,keepdim=True)+self.eps)
        return q,self.obj["y"][gi].long()


class DatasetBundle:
    def __init__(self,root,dataset,spec):
        self.root=Path(root);self.dataset=dataset;self.spec=spec;self.cache=self.root/"cache"/CACHE[dataset]
        if not self.cache.is_file():raise FileNotFoundError(f"Original feature cache required: {self.cache}. Restore existing cache; this project never rebuilds it automatically.")
        self.obj=torch_load(self.cache)
        if tuple(self.obj["x"].shape[1:])!=(1,128,47):raise RuntimeError(f"Unexpected cache tensor: {self.obj['x'].shape}")
        self.y=self.obj["y"].long().cpu().numpy();self.rid=self.obj["recording_id"].long().cpu().numpy();self.ci=self.obj["clip_index"].long().cpu().numpy()
        if min(self.y)<0 or max(self.y)>=NCLASSES[dataset]:raise RuntimeError("Unexpected label IDs")
        key={"deepship":"vessel_id","wolfset":"group_id"}.get(dataset)
        self.group=self.obj[key].long().cpu().numpy() if key else None
    def split(self,seed):
        path=self.root/"manifests"/f"seed{seed}.json"
        man=read_json(path); ref=self.spec["seeds"][str(seed)]
        if manifest_sha(man)!=ref["manifest_sha256"]:
            raise RuntimeError(f"Manifest indices/order differ from uploaded frozen source: {path}. Use original manifest, not a new split.")
        audit=split_audit(man,self.y,self.rid,self.ci,self.dataset,self.group)
        tr,va,te=(Subset(self.obj,man[k+"_indices"],self.spec["eps"]) for k in ("train","val","test"))
        return tr,va,te,audit,ref["manifest_sha256"]


def load_model(path,dataset,seed,device):
    obj=torch_load(path)
    if isinstance(obj,dict) and "seed" in obj and int(obj["seed"])!=seed:
        raise RuntimeError(f"Checkpoint seed mismatch: {path}")
    if isinstance(obj,dict) and "dataset" in obj and str(obj["dataset"]).lower()!=dataset:
        raise RuntimeError(f"Checkpoint dataset mismatch: {path}")
    m=new_model(dataset);m.load_state_dict(obj.get("state_dict",obj),strict=True)
    return m.to(device)


def loader(ds,batch,shuffle,seed,device,workers=0):
    gen=torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(ds,batch_size=batch,shuffle=shuffle,generator=gen,num_workers=workers,
                      pin_memory=device.type=="cuda")


@torch.inference_mode()
def infer(model,ds,device,batch,workers=0):
    model.eval();zs=[]
    for x,_ in loader(ds,batch,False,0,device,workers):
        zs.append(model(x.to(device,non_blocking=True)).cpu().numpy())
    return np.concatenate(zs)


def from_npz(path,ds,nc):
    """Reuse cached logits only with exact clip IDs, labels and coordinates."""
    with np.load(path,allow_pickle=False) as q:
        for name in ("logits","y","recording_id","clip_index","global_index"):
            if name not in q:raise RuntimeError(f"{path} missing {name}")
        gi=np.asarray(q["global_index"],dtype=np.int64)
        if len(gi)!=len(ds) or len(set(gi.tolist()))!=len(gi):raise RuntimeError("Invalid logit cache IDs")
        order={int(g):i for i,g in enumerate(gi)}
        if set(order)!=set(ds.indices.tolist()):raise RuntimeError("Different test clip IDs")
        ii=np.asarray([order[int(g)] for g in ds.indices])
        for name,arr in [("y",ds.y),("recording_id",ds.rid),("clip_index",ds.ci)]:
            if not np.array_equal(q[name][ii],arr):raise RuntimeError(f"Cached {name} does not match source cache")
        z=np.asarray(q["logits"][ii])
        if z.shape!=(len(ds),nc) or not np.isfinite(z).all():raise RuntimeError("Invalid cached scores")
        return z


class HistoricalSampler:
    """Exact legacy sampler; preserve gap/padding behavior for matched optimization.
    New strict contiguous *training* protocol belongs to reviewer 1 comment 3."""
    def __init__(self,ds,k,g,seed):
        self.k,self.g,self.rng=k,g,random.Random(seed)
        by=defaultdict(list)
        for i,(r,c) in enumerate(zip(ds.rid.tolist(),ds.ci.tolist())):by[int(r)].append((int(c),i))
        self.by={r:sorted(v) for r,v in by.items() if len(v)>=2}
        self.rs=sorted(self.by)
        self.weights=[max(1,len(self.by[r])-min(k,len(self.by[r]))+1) for r in self.rs]
        if not self.rs:raise RuntimeError("No eligible training recording")
        self.ds=ds;self.total=0;self.gapped=0;self.padded=0
    def sample(self):
        groups=[]
        for r in self.rng.choices(self.rs,weights=self.weights,k=self.g):
            arr=self.by[r];n=len(arr);k=min(self.k,n)
            if n<=k:sel=[x[1] for x in arr]
            else:
                s=self.rng.randint(0,n-k);sel=[arr[j][1] for j in range(s,s+k)]
            if len(sel)<self.k:
                base=list(sel)
                while len(sel)<self.k:sel.append(base[len(sel)%len(base)])
            groups.append(sel[:self.k])
        loc=np.asarray(groups,dtype=np.int64)
        self.total+=len(loc)
        self.gapped+=int(np.any(np.diff(self.ds.ci[loc],axis=1)!=1,axis=1).sum())
        self.padded+=sum(len(set(row.tolist()))<self.k for row in loc)
        if not (self.ds.rid[loc]==self.ds.rid[loc][:,:1]).all() or not (self.ds.y[loc]==self.ds.y[loc][:,:1]).all():
            raise RuntimeError("Training context crosses recording or class")
        return loc
    def audit(self):
        return {"sampled_groups":self.total,"nonconsecutive_groups_including_padding":self.gapped,"groups_with_repeated_clips":self.padded,
                "all_members_from_train_split":True}


def objective(model,feat,labels,G,K,variant):
    """Equal-weight objectives as in prior component study; no extra deployment modules."""
    C=model.classifier.out_features
    z=model.logits_from_features(feat).reshape(G,K,C)
    y=labels[:,None].expand(G,K).reshape(-1)
    full=F.cross_entropy(z.reshape(-1,C),y)
    if variant=="context_full":return full
    bag=F.cross_entropy(z.mean(1),labels)
    if variant=="full_bag":return (full+bag)/2
    if variant not in ("full_worst","mean_jk_bag","worst_jk_bag"):raise ValueError(variant)
    # Same per-clip max over four leave-one-quarter-out CEs as WJCT.
    losses=[F.cross_entropy(model.logits_from_features(model.leave_quarter_out(feat,q,4)),
                            y,reduction="none").reshape(G,K) for q in range(4)]
    J=torch.stack(losses,dim=2)
    jack=J.mean() if variant=="mean_jk_bag" else J.max(dim=2).values.mean()
    if variant=="full_worst":return (full+jack)/2
    return (full+jack+bag)/3


@torch.inference_mode()
def validate(model,ds,device,batch,nc):
    model.eval();ys=[];ps=[];loss=[]
    for x,y in loader(ds,batch,False,0,device):
        y=y.to(device);z=model(x.to(device));ys.extend(y.cpu().tolist());ps.extend(z.argmax(1).cpu().tolist())
        loss.extend(F.cross_entropy(z,y,reduction="none").cpu().tolist())
    r=metric(ys,ps,nc);r["mean_ce"]=float(np.mean(loss));return r


def lr_at(ep,epochs,warmup,base,min_ratio):
    if ep<=warmup:return base*ep/warmup
    t=(ep-warmup)/max(1,epochs-warmup)
    return base*(min_ratio+(1-min_ratio)*.5*(1+math.cos(math.pi*t)))


def train(dataset,seed,variant,tr,va,spec,device,path,manifest_hash):
    """Train from scratch only when needed. Atomic validation-selected checkpoint."""
    pr=spec["profile"]; cb=spec["cbjs"]; nc=NCLASSES[dataset]
    signature={"dataset":dataset,"seed":seed,"variant":variant,"manifest_sha256":manifest_hash,
               "profile":pr,"context":cb,"recipe":"r1_m1_legacy_matched_v1"}
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        existing=torch_load(path)
        if existing.get("signature")!=signature:raise RuntimeError(f"Stale checkpoint/signature mismatch: {path}. Move it out before rerunning.")
        print("REUSE new-suite checkpoint:",path,flush=True)
        return load_model(path,dataset,seed,device),existing["training_audit"]
    seed_all(seed);model=new_model(dataset).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=float(pr["lr"]),weight_decay=float(pr["weight_decay"]))
    epochs=int(pr["epochs"]);pat=int(pr["early_stop_patience"]);batch=int(pr["batch_size"])
    sam=None if variant=="ce_only" else HistoricalSampler(tr,int(cb["clips_per_context"]),int(cb["contexts_per_batch"]),seed)
    train_loader=loader(tr,batch,True,seed,device) if sam is None else None
    steps=len(train_loader) if sam is None else int(cb["steps_per_epoch"])
    best=None;bad=0;start=time.monotonic();num_updates=0
    for ep in range(1,epochs+1):
        cur=lr_at(ep,epochs,int(pr["warmup_epochs"]),float(pr["lr"]),float(pr["min_lr_ratio"]))
        for pg in opt.param_groups:pg["lr"]=cur
        model.train();run=0.
        if sam is None:
            for x,y in train_loader:
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(model(x.to(device)),y.to(device));loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),float(pr["grad_clip_norm"]));opt.step();run+=float(loss.detach());num_updates+=1
        else:
            for _ in range(steps):
                loc=sam.sample();G,K=loc.shape
                x,y=tr.get(loc.reshape(-1));x=x.to(device);y=y.reshape(G,K)[:,0].to(device)
                opt.zero_grad(set_to_none=True)
                loss=objective(model,model.forward_features(x),y,G,K,variant)
                if not torch.isfinite(loss):raise RuntimeError("Non-finite training loss")
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float(pr["grad_clip_norm"]));opt.step();run+=float(loss.detach());num_updates+=1
        vm=validate(model,va,device,batch,nc);key=(-vm["accuracy"],-vm["macro_f1"],vm["mean_ce"])
        print(f"[{dataset}/{variant}/seed{seed}] ep={ep:03d}/{epochs} updates={num_updates} loss={run/steps:.5f} valAcc={100*vm['accuracy']:.2f} valF1={100*vm['macro_f1']:.2f}",flush=True)
        if best is None or key<best["key"]:
            best={"key":key,"epoch":ep,"state":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},"val":vm};bad=0
        else:bad+=1
        if bad>pat:break
    audit={"epochs_completed":ep,"best_epoch":best["epoch"],"max_epochs":epochs,
           "steps_per_epoch":steps,"actual_optimizer_steps":num_updates,"max_optimizer_steps":steps*epochs,
           "train_seconds":time.monotonic()-start,"early_stop_patience":pat,"sampler":sam.audit() if sam else None,
           "selection":"full-view validation accuracy, then macro-F1, then mean CE"}
    tmp=path.with_suffix(".tmp")
    torch.save({"state_dict":best["state"],"seed":seed,"dataset":dataset,"variant":variant,"epoch":best["epoch"],"validation":best["val"],"training_audit":audit,"signature":signature},tmp)
    tmp.replace(path);model.load_state_dict(best["state"],strict=True)
    return model,audit
