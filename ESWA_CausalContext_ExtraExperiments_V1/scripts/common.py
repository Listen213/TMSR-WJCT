from __future__ import annotations
import json, math, os, random
from pathlib import Path
import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

PROJECT_ROOT=Path(__file__).resolve().parents[1]

def load_yaml(path):
    with open(path,'r',encoding='utf-8') as f:return yaml.safe_load(f)

def load_cfg(): return load_yaml(PROJECT_ROOT/'config.yaml')

def source_cfg(root): return load_yaml(Path(root)/'config.yaml')

def seed_all(seed):
    random.seed(int(seed));np.random.seed(int(seed));torch.manual_seed(int(seed))
    if torch.cuda.is_available():torch.cuda.manual_seed_all(int(seed))

def choose_device(req='cuda'):
    if str(req).startswith('cuda') and torch.cuda.is_available():return torch.device('cuda:0')
    return torch.device('cpu')

def save_json(obj,path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')

def load_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def save_csv(rows,path):
    import pandas as pd
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(p,index=False)

def log1p_z(x,eps=1e-6):
    q=torch.log1p(torch.clamp(x.float(),min=0.0));mu=q.mean(dim=(-2,-1),keepdim=True);sd=q.std(dim=(-2,-1),keepdim=True,unbiased=False);return (q-mu)/(sd+float(eps))

class CachedSubset(Dataset):
    """One shared cache object + index view, avoiding 3 copies of large DeepShip cache."""
    def __init__(self,obj,indices,eps=1e-6):
        self.obj=obj;self.indices=np.asarray(indices,dtype=np.int64);self.eps=float(eps)
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        gi=int(self.indices[i]);x=log1p_z(self.obj['x'][gi].unsqueeze(0),self.eps).squeeze(0)
        return x,self.obj['y'][gi].long(),self.obj['recording_id'][gi].long(),self.obj['clip_index'][gi].long(),torch.tensor(gi,dtype=torch.long)

def load_source_bundle(dataset,seed):
    cfg=load_cfg();spec=cfg['source_projects'][dataset];root=Path(spec['root'])
    if not root.exists():raise FileNotFoundError(f'source project missing: {root}')
    cache_path=root/spec['cache'];manifest_path=root/spec['manifest_pattern'].format(seed=seed)
    if not cache_path.exists():raise FileNotFoundError(f'cache missing: {cache_path}')
    if not manifest_path.exists():raise FileNotFoundError(f'manifest missing: {manifest_path}')
    obj=torch.load(cache_path,map_location='cpu',weights_only=False);mf=load_json(manifest_path);sc=source_cfg(root)
    eps=float(sc.get('frontend',{}).get('eps',1e-6))
    tr=CachedSubset(obj,mf['train_indices'],eps);va=CachedSubset(obj,mf['val_indices'],eps);te=CachedSubset(obj,mf['test_indices'],eps)
    return cfg,spec,root,obj,mf,sc,tr,va,te

def make_loader(ds,batch_size,shuffle,seed,num_workers,device):
    gen=torch.Generator().manual_seed(int(seed)) if shuffle else None
    return DataLoader(ds,batch_size=int(batch_size),shuffle=shuffle,generator=gen,num_workers=int(num_workers),pin_memory=(device.type=='cuda'))

def classification_metrics(y,p,num_classes):
    y=np.asarray(y,int);p=np.asarray(p,int);labels=list(range(int(num_classes)))
    acc=float(accuracy_score(y,p));pr,rc,f1,_=precision_recall_fscore_support(y,p,labels=labels,average='macro',zero_division=0)
    cm=confusion_matrix(y,p,labels=labels)
    return {'n':int(len(y)),'accuracy':acc,'macro_precision':float(pr),'macro_recall':float(rc),'macro_f1':float(f1),'average4':float((acc+pr+rc+f1)/4),'confusion_matrix':cm.tolist()}

def balanced_accuracy_by_group(y,p,g):
    y=np.asarray(y);p=np.asarray(p);g=np.asarray(g);vals=[]
    for k in np.unique(g):
        q=np.where(g==k)[0]
        if len(q):vals.append(float(np.mean(y[q]==p[q])))
    return float(np.mean(vals)) if vals else float('nan')

def full_contiguous_contexts(rid,ci,k=10,stride=None):
    stride=k if stride is None else int(stride);rid=np.asarray(rid);ci=np.asarray(ci);out=[]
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

def get_group_array(obj,global_indices,dataset):
    idx=torch.as_tensor(global_indices,dtype=torch.long)
    if dataset=='deepship' and 'vessel_id' in obj:return obj['vessel_id'][idx].cpu().numpy()
    if dataset=='wolfset':
        key='group_id' if 'group_id' in obj else ('vessel_id' if 'vessel_id' in obj else 'recording_id')
        return obj[key][idx].cpu().numpy()
    return obj['recording_id'][idx].cpu().numpy()

def evaluate_model(model,ds,obj,dataset,num_classes,device,batch_size,num_workers,context_k=10):
    model.eval();loader=make_loader(ds,batch_size,False,0,num_workers,device);ys=[];zs=[];rids=[];cis=[];gis=[]
    with torch.no_grad():
        for x,y,r,ci,gi in loader:
            z=model(x.float().to(device));zs.append(z.cpu());ys.extend(y.tolist());rids.extend(r.tolist());cis.extend(ci.tolist());gis.extend(gi.tolist())
    z=torch.cat(zs).numpy();y=np.asarray(ys,int);rid=np.asarray(rids,int);ci=np.asarray(cis,int);gi=np.asarray(gis,int);pred=z.argmax(1)
    g=get_group_array(obj,gi,dataset)
    m3=classification_metrics(y,pred,num_classes);m3['recording_balanced_accuracy']=balanced_accuracy_by_group(y,pred,rid);m3['protocol_group_balanced_accuracy']=balanced_accuracy_by_group(y,pred,g)
    contexts=full_contiguous_contexts(rid,ci,k=context_k,stride=context_k)
    if contexts:
        Z=np.stack([z[q] for q in contexts]);Y=np.asarray([y[q[0]] for q in contexts]);R=np.asarray([rid[q[0]] for q in contexts]);G=np.asarray([g[q[0]] for q in contexts])
        first=classification_metrics(Y,Z[:,0].argmax(1),num_classes);final=classification_metrics(Y,Z.mean(1).argmax(1),num_classes)
        first['recording_balanced_accuracy']=balanced_accuracy_by_group(Y,Z[:,0].argmax(1),R);first['protocol_group_balanced_accuracy']=balanced_accuracy_by_group(Y,Z[:,0].argmax(1),G)
        final['recording_balanced_accuracy']=balanced_accuracy_by_group(Y,Z.mean(1).argmax(1),R);final['protocol_group_balanced_accuracy']=balanced_accuracy_by_group(Y,Z.mean(1).argmax(1),G)
    else:first=final=None
    return {'all_test_3s':m3,'full30_same_subset':{'n_contexts':len(contexts),'first3s':first,'cummean_30s':final}}

def lr_for_epoch(ep,epochs,warmup,base,min_ratio):
    if warmup>0 and ep<=warmup:return base*ep/warmup
    t=(ep-warmup)/max(1,epochs-warmup);return base*(min_ratio+(1-min_ratio)*0.5*(1+math.cos(math.pi*t)))
