from __future__ import annotations
import json, math, os, random, subprocess, platform
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT=Path(__file__).resolve().parents[1]

def load_cfg():
    with open(ROOT/'config.yaml','r',encoding='utf-8') as f:return yaml.safe_load(f)

def save_json(obj,path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def load_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def seed_all(seed):
    random.seed(int(seed)); np.random.seed(int(seed)); torch.manual_seed(int(seed))
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(int(seed))

def choose_device(req='cuda'):
    return torch.device('cuda:0') if str(req).startswith('cuda') and torch.cuda.is_available() else torch.device('cpu')

def log1p_z(x,eps=1e-6):
    q=torch.log1p(torch.clamp(x.float(),min=0.0)); mu=q.mean(dim=(-2,-1),keepdim=True); sd=q.std(dim=(-2,-1),keepdim=True,unbiased=False)
    return (q-mu)/(sd+float(eps))

class CachedSubset(Dataset):
    def __init__(self,obj,indices,eps=1e-6):
        self.obj=obj; self.indices=np.asarray(indices,dtype=np.int64); self.eps=float(eps)
        ii=torch.as_tensor(self.indices)
        self.recording_id=obj['recording_id'][ii].cpu().numpy(); self.clip_index=obj['clip_index'][ii].cpu().numpy()
        self.vessel_id=obj.get('vessel_id',torch.full((len(obj['y']),),-1,dtype=torch.long))[ii].cpu().numpy()
    def __len__(self): return len(self.indices)
    def __getitem__(self,i):
        gi=int(self.indices[i]); x=log1p_z(self.obj['x'][gi].unsqueeze(0),self.eps).squeeze(0)
        return x,self.obj['y'][gi].long(),self.obj['recording_id'][gi].long(),self.obj['clip_index'][gi].long(),torch.tensor(gi,dtype=torch.long)

def load_dataset(dataset,seed):
    cfg=load_cfg(); eps=float(cfg['frontend']['eps'])
    if dataset=='shipsear': cache=ROOT/'cache'/'shipsear_power_allclips.pt'
    elif dataset=='deepship': cache=ROOT/'cache'/'deepship_power_allclips.pt'
    elif dataset=='wolfset': cache=ROOT/'cache'/'wolfset_power_allclips.pt'
    else: raise ValueError(dataset)
    mf=ROOT/'manifests'/dataset/f'seed{int(seed)}.json'
    if not cache.exists(): raise FileNotFoundError(f'{cache} missing; run cache build first')
    if not mf.exists(): raise FileNotFoundError(f'{mf} missing; run manifest build first')
    obj=torch.load(cache,map_location='cpu',weights_only=False); man=load_json(mf)
    return obj,man,CachedSubset(obj,man['train_indices'],eps),CachedSubset(obj,man['val_indices'],eps),CachedSubset(obj,man['test_indices'],eps)

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p)
    return {
      'accuracy':float(accuracy_score(y,p)),
      'macro_f1':float(f1_score(y,p,average='macro',zero_division=0)),
      'macro_precision':float(precision_score(y,p,average='macro',zero_division=0)),
      'macro_recall':float(recall_score(y,p,average='macro',zero_division=0)),
      'n':int(len(y))}

def full_contexts(rid,ci,k=10,stride=10):
    rid=np.asarray(rid);ci=np.asarray(ci);out=[]
    for r in sorted(set(map(int,rid.tolist()))):
        idx=np.where(rid==r)[0];idx=idx[np.argsort(ci[idx])];run=[]
        def flush(a):
            if len(a)>=k:
                for j in range(0,len(a)-k+1,stride):out.append(np.asarray(a[j:j+k],dtype=int))
        for ii in idx:
            ii=int(ii)
            if not run or int(ci[ii])==int(ci[run[-1]])+1:run.append(ii)
            else:flush(run);run=[ii]
        flush(run)
    return out

def infer_logits(model,ds,device,batch_size=256,num_workers=0):
    model.eval(); zz=[];yy=[];rr=[];cc=[]
    loader=DataLoader(ds,batch_size=int(batch_size),shuffle=False,num_workers=int(num_workers),pin_memory=(device.type=='cuda'))
    with torch.inference_mode():
        for x,y,r,c,_ in loader:
            z=model(x.float().to(device,non_blocking=True)); zz.append(z.detach().cpu()); yy.extend(y.tolist());rr.extend(r.tolist());cc.extend(c.tolist())
    return torch.cat(zz).numpy(),np.asarray(yy),np.asarray(rr),np.asarray(cc)

def evaluate(model,ds,device,batch_size=256,num_workers=0):
    z,y,r,c=infer_logits(model,ds,device,batch_size,num_workers); all3=metrics(y,z.argmax(1)); groups=full_contexts(r,c,10,10)
    if not groups:
        return {'all_test_3s':all3,'paired_subset_first3s':None,'paired_subset_30s':None,'context_gain_pp':None,'n_full30':0,'trajectory':[]}
    Z=np.stack([z[q] for q in groups]); Y=np.asarray([y[q[0]] for q in groups]); trajectory=[]
    for k in range(1,11):
        pred=Z[:,:k].mean(1).argmax(1); m=metrics(Y,pred); trajectory.append({'seconds':3*k,'accuracy':m['accuracy'],'macro_f1':m['macro_f1']})
    first=metrics(Y,Z[:,0].argmax(1)); final=metrics(Y,Z.mean(1).argmax(1))
    return {'all_test_3s':all3,'paired_subset_first3s':first,'paired_subset_30s':final,'context_gain_pp':100*(final['accuracy']-first['accuracy']),'n_full30':len(groups),'trajectory':trajectory}

def lr_at(ep,epochs,warmup,base,min_ratio):
    if warmup>0 and ep<=warmup:return base*ep/warmup
    t=(ep-warmup)/max(1,epochs-warmup);return base*(min_ratio+(1-min_ratio)*0.5*(1+math.cos(math.pi*t)))

class ContextSampler:
    def __init__(self,ds,k=10,g=12,seed=0):
        self.ds=ds;self.k=int(k);self.g=int(g);self.rng=random.Random(int(seed));by=defaultdict(list)
        for li,(rid,ci) in enumerate(zip(ds.recording_id.tolist(),ds.clip_index.tolist())):by[int(rid)].append((int(ci),li))
        self.by={r:sorted(v) for r,v in by.items() if len(v)>=2};self.rs=sorted(self.by);self.weights=[max(1,len(self.by[r])-min(self.k,len(self.by[r]))+1) for r in self.rs]
        if not self.rs:raise RuntimeError('no context-capable recording')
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
        return groups

def fetch_groups(ds,groups,device):
    xs=[];ys=[]
    for g in groups:
        gx=[];gy=[];gr=[]
        for i in g:
            x,y,r,_,_=ds[i];gx.append(x);gy.append(int(y));gr.append(int(r))
        if len(set(gy))!=1 or len(set(gr))!=1:raise RuntimeError('context group contract failed')
        xs.append(torch.stack(gx));ys.append(gy[0])
    return torch.stack(xs).float().to(device),torch.tensor(ys,dtype=torch.long,device=device)

def state_dict_mb(model):
    return sum(p.numel()*p.element_size() for p in model.state_dict().values())/(1024**2)

def host_info():
    cpu=''
    try:
        for ln in Path('/proc/cpuinfo').read_text(errors='ignore').splitlines():
            if ln.lower().startswith('model name'):
                cpu=ln.split(':',1)[1].strip();break
    except Exception: pass
    if not cpu:cpu=platform.processor() or 'unknown'
    gpu='none'
    if torch.cuda.is_available():
        try:gpu=torch.cuda.get_device_name(0)
        except Exception:gpu='cuda'
    return {'cpu_model':cpu,'machine':platform.machine(),'platform':platform.platform(),'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,'gpu_model':gpu}
