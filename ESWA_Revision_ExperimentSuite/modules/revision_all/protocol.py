"""Pure protocol utilities. These never use test outcomes for selection."""
from __future__ import annotations
import hashlib, json, csv, os, re
from pathlib import Path
import numpy as np
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize_scalar
from sklearn.model_selection import train_test_split
from modules.r1_m1.core import contexts, metric, paired, holm, array_sha, manifest_sha, save_json

VERSION="revision_all_v1"
FIXED={28,74,75,94,26,29,51,70,8,10,12,14,54,62,19,23,25,83,89,91}

def save_csv(path, rows):
    rows=list(rows); path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: raise ValueError(f"No rows: {path}")
    keys=list(dict.fromkeys(k for r in rows for k in r))
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
    os.replace(tmp,path)

def strict_manifest(rid,y,seed,old_test):
    rid=np.asarray(rid);y=np.asarray(y); old_test=np.asarray(old_test,int)
    test_rec=set(rid[old_test].tolist())
    if test_rec!=FIXED or len(old_test)!=767 or not np.array_equal(np.sort(old_test),np.flatnonzero(np.isin(rid,list(FIXED)))):
        raise ValueError("Original fixed ShipsEar test does not match 20 recordings/767 clips")
    rec=np.array(sorted(set(rid.tolist())-test_rec))
    if len(rec)!=70:raise ValueError("Expected 70 non-test recordings")
    labels=[]
    for r in rec:
        u=np.unique(y[rid==r])
        if len(u)!=1:raise ValueError("Recording crosses labels")
        labels.append(int(u[0]))
    # 56/14 recording-disjoint development partition; fixed untouched test.
    tr,va=train_test_split(rec,test_size=14,random_state=int(seed),stratify=labels,shuffle=True)
    m={"train_indices":np.flatnonzero(np.isin(rid,tr)).tolist(),"val_indices":np.flatnonzero(np.isin(rid,va)).tolist(),"test_indices":old_test.tolist(),
       "train_recordings":sorted(map(int,tr)),"val_recordings":sorted(map(int,va)),"test_recordings":sorted(map(int,test_rec)),"protocol":"fixed20_recording_disjoint_56_14","seed":int(seed)}
    assert_partition(m,rid,y)
    return m

def assert_partition(m,rid,y):
    arr=[np.asarray(m[k+"_indices"],int) for k in ("train","val","test")]
    all_ids=np.concatenate(arr)
    if not np.array_equal(np.sort(all_ids),np.arange(len(rid))):raise ValueError("Missing/overlapping clip IDs")
    rs=[set(np.asarray(rid)[a].tolist()) for a in arr]
    if any(rs[i]&rs[j] for i,j in ((0,1),(0,2),(1,2))):raise ValueError("Recording overlap")
    expected=set(np.asarray(y).tolist())
    if any(set(np.asarray(y)[a].tolist())!=expected for a in arr):raise ValueError("Class missing")
    return {"train_recordings":len(rs[0]),"val_recordings":len(rs[1]),"test_recordings":len(rs[2]),
            "train_clips":len(arr[0]),"val_clips":len(arr[1]),"test_clips":len(arr[2]),"recording_overlap":0}

def sliding_windows(rid,ci,k=10):
    rid=np.asarray(rid);ci=np.asarray(ci);out=[]
    for r in sorted(set(rid.tolist())):
        ids=np.flatnonzero(rid==r);ids=ids[np.argsort(ci[ids])]
        for run in np.split(ids,np.flatnonzero(np.diff(ci[ids])!=1)+1):
            out.extend(run[j:j+k] for j in range(len(run)-k+1))
    if not out:raise ValueError("No contiguous training windows")
    return np.asarray(out,np.int64)

def check_windows(ds,ids):
    ids=np.asarray(ids)
    if ids.ndim!=2 or ids.shape[1]!=10 or ids.min()<0 or ids.max()>=len(ds):raise ValueError("Invalid windows")
    if not np.all(ds.rid[ids]==ds.rid[ids][:,:1]) or not np.all(ds.y[ids]==ds.y[ids][:,:1]) or not np.all(np.diff(ds.ci[ids],axis=1)==1):
        raise ValueError("Non-contiguous/mixed-recording windows")

def prefix(z):
    z=np.asarray(z,dtype=np.float64)
    return np.cumsum(z,axis=1)/np.arange(1,z.shape[1]+1)[None,:,None]

def fit_temperature(z,y):
    z=np.asarray(z,float); y=np.asarray(y,int)
    flat=z.reshape(-1,z.shape[-1]); target=np.repeat(y,z.shape[1]) if z.ndim==3 else y
    def loss(logt):
        q=flat/np.exp(logt)
        return float((logsumexp(q,axis=1)-q[np.arange(len(q)),target]).mean())
    res=minimize_scalar(loss,bounds=(np.log(.05),np.log(20)),method="bounded")
    if not res.success or not np.isfinite(res.fun):raise RuntimeError("Temperature optimization failed")
    return float(np.exp(res.x))

def calibration(z,y,bins=15):
    z=np.asarray(z,float); y=np.asarray(y,int);p=softmax(z,axis=-1);pred=p.argmax(1);conf=p.max(1);correct=pred==y
    idx=np.minimum((conf*bins).astype(int),bins-1)
    ece=sum((idx==i).mean()*abs(correct[idx==i].mean()-conf[idx==i].mean()) for i in range(bins) if np.any(idx==i))
    return {"ece":float(ece),"nll":float((logsumexp(z,axis=1)-z[np.arange(len(y)),y]).mean()),
            "brier":float(np.sum((p-np.eye(z.shape[1])[y])**2,axis=1).mean()),"accuracy":float(correct.mean())}

def stop_indices(z,rule,threshold):
    p=softmax(np.asarray(z,float),axis=-1);pred=p.argmax(2);n,k=pred.shape
    if rule=="confidence":eligible=p.max(2)>=float(threshold)
    elif rule=="stability":
        span=int(threshold)
        if span<2 or span>k:raise ValueError(span)
        eligible=np.zeros((n,k),bool)
        for j in range(span-1,k):eligible[:,j]=np.all(pred[:,j-span+1:j+1]==pred[:,j,None],axis=1)
    else:raise ValueError(rule)
    # Final horizon always emitted, as fallback, even below threshold.
    eligible[:,-1]=True
    return eligible.argmax(1)

def stop_metrics(z,y,nc,rule,v):
    idx=stop_indices(z,rule,v);p=z[np.arange(len(y)),idx].argmax(1)
    return {**metric(y,p,nc),"mean_seconds":float((3*(idx+1)).mean()),"early_fraction":float((idx<len(z[0])-1).mean()),
            **{f"exit_{3*(j+1)}s":int((idx==j).sum()) for j in range(z.shape[1])}}

def choose_rule(z,y,nc,rule,values,max_drop=.01):
    base=metric(y,z[:,-1].argmax(1),nc)["accuracy"]
    rows=[{"threshold":v,**stop_metrics(z,y,nc,rule,v)} for v in values]
    ok=[r for r in rows if r["accuracy"]>=base-max_drop-1e-12]
    if not ok:return None
    return min(ok,key=lambda r:(r["mean_seconds"],-r["accuracy"],-float(r["threshold"])))["threshold"]

def mmsi_from_row(row):
    vals=[]
    for k,v in row.items():
        if re.sub(r"[^a-z]","",k.lower()) in ("mmsi","maritimemobileserviceidentity"):
            if re.fullmatch(r"\d{9}",str(v).strip()): vals.append(str(v).strip())
    # DeepShip parser explicitly strips space-separated trailing MMSI; do not
    # guess MMSI from dates, recording filenames or arbitrary 9-digit strings.
    m=re.search(r"\s+(\d{9})\s*$",str(row.get("vessel_name_raw","")))
    if m:vals.append(m.group(1))
    unique=sorted(set(vals))
    return unique[0] if len(unique)==1 else None, len(unique)>1
