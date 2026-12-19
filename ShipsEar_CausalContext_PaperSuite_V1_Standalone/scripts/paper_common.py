from __future__ import annotations
from collections import defaultdict, Counter
from pathlib import Path
import json, math
import numpy as np
import torch
from sklearn.metrics import confusion_matrix


def full_contiguous_contexts(rid, ci, k=10, stride=None):
    """Return local-index arrays for contiguous same-recording contexts."""
    stride = k if stride is None else int(stride)
    out=[]
    for r in sorted(set(map(int,rid.tolist()))):
        idx=np.where(rid==r)[0]
        idx=idx[np.argsort(ci[idx])]
        run=[]
        def flush(run):
            if len(run)>=k:
                for j in range(0,len(run)-k+1,stride): out.append(np.asarray(run[j:j+k],dtype=int))
        for ii in idx:
            ii=int(ii)
            if not run or int(ci[ii])==int(ci[run[-1]])+1: run.append(ii)
            else: flush(run);run=[ii]
        flush(run)
    return out


def max_available_recording_groups(rid, ci, max_k=10):
    out=[]
    for r in sorted(set(map(int,rid.tolist()))):
        idx=np.where(rid==r)[0]
        idx=idx[np.argsort(ci[idx])]
        if len(idx)>max_k: idx=idx[:max_k]
        out.append(np.asarray(idx,dtype=int))
    return out


def softmax_np(z,axis=-1):
    q=z-z.max(axis=axis,keepdims=True);e=np.exp(q);return e/e.sum(axis=axis,keepdims=True)


def aggregate_prefix(logits, method, alpha=.5):
    """logits [N,K,C] -> predictions/logits-like scores [N,K,C]."""
    z=np.asarray(logits,float);N,K,C=z.shape
    if method=='current': return z.copy()
    if method=='cumlogit_mean':
        den=np.arange(1,K+1)[None,:,None];return np.cumsum(z,axis=1)/den
    if method=='cumprob_mean':
        p=softmax_np(z);den=np.arange(1,K+1)[None,:,None];return np.cumsum(p,axis=1)/den
    if method=='median_logit':
        out=np.empty_like(z)
        for t in range(K):out[:,t]=np.median(z[:,:t+1],axis=1)
        return out
    if method=='ema_logit':
        out=np.empty_like(z);out[:,0]=z[:,0]
        for t in range(1,K):out[:,t]=float(alpha)*z[:,t]+(1-float(alpha))*out[:,t-1]
        return out
    if method=='max_confidence':
        p=softmax_np(z);conf=p.max(axis=2);out=np.empty_like(z)
        for t in range(K):
            pick=np.argmax(conf[:,:t+1],axis=1);out[:,t]=z[np.arange(N),pick]
        return out
    if method=='majority_vote':
        pred=z.argmax(2);out=np.zeros_like(z)
        for n in range(N):
            cnt=np.zeros(C,float)
            for t in range(K):
                cnt[pred[n,t]]+=1;out[n,t]=cnt
        return out
    raise ValueError(method)


def ece_from_logits(y, z, bins=15):
    y=np.asarray(y,int);p=softmax_np(np.asarray(z,float));conf=p.max(1);pred=p.argmax(1)
    edges=np.linspace(0,1,bins+1);ece=0.0
    for a,b in zip(edges[:-1],edges[1:]):
        m=(conf>=a)&(conf<(b if b<1 else b+1e-9))
        if m.any(): ece += m.mean()*abs((pred[m]==y[m]).mean()-conf[m].mean())
    brier=np.mean(np.sum((p-np.eye(p.shape[1])[y])**2,axis=1))
    return {'ece':float(ece),'brier':float(brier),'mean_confidence':float(conf.mean())}


def save_csv(path, rows, fieldnames=None):
    import csv
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    if fieldnames is None:fieldnames=list(rows[0].keys())
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fieldnames,extrasaction='ignore');w.writeheader();w.writerows(rows)


def load_official_eval(root,seed):
    p=Path(root)/'outputs'/f'seed{seed}'/'official_eval_cache.npz'
    if not p.exists():raise FileNotFoundError(f'{p} missing; run evaluate_streaming.py --seed {seed}')
    return np.load(p,allow_pickle=False)
