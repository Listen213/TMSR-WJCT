from __future__ import annotations
import hashlib, time, os, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from modules.r1_m1.runtime import Subset, seed_all, objective, validate, lr_at, infer, torch_load
from modules.r1_m1.core import evaluate_logits, save_json, array_sha, manifest_sha, metric
from .protocol import VERSION, sliding_windows, check_windows, prefix, save_csv
from .models import build,nparams

# One common sampling/optimizer budget across the four factorial cells and head controls.
# Ordinary CE uses equally many individually sampled clips rather than context windows.
CELLS={
 "ce":("tmsr","ce"), "context_full":("tmsr","context_full"),
 "full_worst":("tmsr","full_worst"), "full_bag":("tmsr","full_bag"),
 "wjct":("tmsr","worst_jk_bag"),"mean_jk_bag":("tmsr","mean_jk_bag"),
 "head_mean":("mean","worst_jk_bag"),"head_stats":("stats","worst_jk_bag"),
 "uatfsn_ce":("uatfsn","ce"),"uatfsn_context_full":("uatfsn","context_full"),
 "uatfsn_full_bag":("uatfsn","full_bag"),
 "crnn_ce":("crnn","ce"),"crnn_context_full":("crnn","context_full"),"crnn_full_bag":("crnn","full_bag"),
 "lhk":("lhk","lhk"),"resnet18":("resnet18","ce"),"efficientnet_b0":("efficientnet_b0","ce")
}
FACTOR=["context_full","full_worst","full_bag","wjct"]

def state_sha(m):
    hh=hashlib.sha256()
    for k,v in m.state_dict().items():
        hh.update(k.encode());hh.update(v.detach().cpu().numpy().tobytes())
    return hh.hexdigest()

def atomic_torch(obj,path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(".tmp")
    torch.save(obj,q);os.replace(q,p)

def atomic_npz(path,**data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(".tmp.npz")
    np.savez_compressed(q,**data);os.replace(q,p)

def cpu_state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}

def partitions(bundle,m):
    return tuple(Subset(bundle.obj,m[k+"_indices"],bundle.spec["eps"]) for k in ("train","val","test"))

def clip_ids(rng,n,batch):return rng.choice(n,size=batch,replace=n<batch)

def training_loss(m,x,y,arch,loss,ep):
    if loss=="lhk":
        from .lhknet_reimpl import lhk_loss
        phase="main" if ep<=5 else "specialize" if ep<=35 else "joint"
        for p in m.parameters():p.requires_grad_(True)
        if phase=="specialize":
            for mod in (m.askf,m.classifier):
                for p in mod.parameters():p.requires_grad_(False)
        return lhk_loss(m,x,y,alpha=1.,beta=.1,phase="main" if phase=="main" else "joint")[0]
    if loss=="ce":return F.cross_entropy(m(x),y)
    G,K=y.shape;labels=y[:,0]
    if arch in ("tmsr","mean","stats"):
        return objective(m,m.forward_features(x),labels,G,K,loss)
    z=m(x).reshape(G,K,-1);full=F.cross_entropy(z.flatten(0,1),y.flatten())
    return full if loss=="context_full" else (full+F.cross_entropy(z.mean(1),labels))/2

def train_cell(bundle,m,seed,cell,device,folder,epochs,batch_contexts=12,steps=24,eval_batch=128):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    arch,loss=CELLS[cell];nc=5; tr,va,te=partitions(bundle,m)
    mh=manifest_sha(m);sig={"version":VERSION,"manifest_sha256":mh,"seed":int(seed),"cell":cell,"epochs":epochs,"steps":steps,"batch_contexts":batch_contexts,"optimizer":"AdamW 3e-4 wd1e-4 warmup5 cosine minratio.05 clip5","validation":"full-view accuracy/F1/CE"}
    cp=folder/"model.pth"; ev=folder/"eval.json"
    if cp.exists():
        q=torch_load(cp)
        if q["signature"]!=sig:raise RuntimeError(f"Stale cell {folder}; change run tag")
        model=build(arch,nc).to(device);model.load_state_dict(q["state_dict"],strict=True)
        audit=q["audit"]
        print("REUSE completed strict checkpoint",folder,flush=True)
    else:
        seed_all(seed);model=build(arch,nc).to(device);initial=state_sha(model)
        opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
        context=loss not in ("ce","lhk")
        windows=sliding_windows(tr.rid,tr.ci) if context else None
        if context:check_windows(tr,windows)
        h=hashlib.sha256();best=None;hist=[];start=time.monotonic()
        # Cell-level resume: interrupted cell restarts from its original seed.
        # Fixed update count, no early stopping; best validation checkpoint retained.
        for ep in range(1,epochs+1):
            rng=np.random.default_rng(np.random.SeedSequence([int(seed),ep,31415]))
            rate=lr_at(ep,epochs,min(5,epochs),3e-4,.05)
            for pg in opt.param_groups:pg["lr"]=rate
            model.train();total=0.
            for _ in range(steps):
                if context:
                    ids=windows[rng.integers(len(windows),size=batch_contexts)];loc=ids.ravel()
                else:loc=clip_ids(rng,len(tr),batch_contexts*10);ids=loc
                h.update(np.ascontiguousarray(tr.indices[loc],dtype=np.int64).tobytes())
                x,y=tr.get(loc);x=x.to(device);y=y.to(device)
                if context:y=y.reshape(batch_contexts,10)
                opt.zero_grad(set_to_none=True)
                ll=training_loss(model,x,y,arch,loss,ep)
                if not torch.isfinite(ll):raise RuntimeError("Nonfinite loss")
                ll.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
                total+=float(ll.detach())
            vm=validate(model,va,device,eval_batch,nc)
            key=(-vm["accuracy"],-vm["macro_f1"],vm["mean_ce"])
            hist.append({"epoch":ep,"updates":ep*steps,"lr":rate,"train_loss":total/steps,**vm})
            if best is None or key<best["key"]:best={"key":key,"epoch":ep,"state":cpu_state(model),"val":vm}
            print(f"[STRICT {cell} seed{seed}] {ep}/{epochs} loss={total/steps:.5f} valAcc={vm['accuracy']*100:.2f} best={best['epoch']}",flush=True)
        save_csv(folder/"history.csv",hist)
        # Evaluate final checkpoint as fixed-optimization-step sensitivity, not select using test.
        zfinal=infer(model,te,device,eval_batch,0)
        final_res,final_pred=evaluate_logits(zfinal,te.y,te.rid,te.ci,te.indices,nc)
        atomic_npz(folder/"final_predictions.npz",**final_pred)
        audit={"params":nparams(model),"initial_state_sha256":initial,"sample_schedule_sha256":h.hexdigest(),
          "max_optimizer_steps":epochs*steps,"actual_optimizer_steps":epochs*steps,"best_epoch":best["epoch"],
          "training_seconds":time.monotonic()-start,"training_contexts":len(windows) if context else 0,
          "all_members_in_train":True,"all_contexts_contiguous":True if context else None,
          "final_fixed_step_metrics":final_res,"validation":best["val"],"signature":sig}
        atomic_torch({"state_dict":best["state"],"signature":sig,"audit":audit},cp)
        model.load_state_dict(best["state"],strict=True)
    z=infer(model,te,device,eval_batch,0)
    res,preds=evaluate_logits(z,te.y,te.rid,te.ci,te.indices,nc)
    atomic_npz(folder/"predictions.npz",**preds)
    atomic_npz(folder/"test_logits.npz",logits=z,y=te.y,recording_id=te.rid,clip_index=te.ci,global_index=te.indices)
    save_json(ev,{"cell":cell,"seed":int(seed),"protocol":m["protocol"],"manifest_sha256":mh,"result":res,"audit":audit})
    del model
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return json.loads(ev.read_text())

def load_strict(path,device):
    cp=torch_load(path);cell=cp["signature"]["cell"];model=build(CELLS[cell][0],5).to(device)
    model.load_state_dict(cp["state_dict"],strict=True);return model.eval(),cp
