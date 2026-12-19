"""Pure data contracts, context grouping, metrics and paired inference. No torch required."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "references/frozen_results.json"
HORIZONS = list(range(3, 31, 3))
METRICS = ("accuracy", "macro_f1")
VARIANTS = ("context_full", "full_worst", "full_bag", "worst_jk_bag", "mean_jk_bag")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def manifest_sha(manifest):
    subset = {k: manifest[k] for k in ("train_indices", "val_indices", "test_indices")}
    return hashlib.sha256(json.dumps(subset, separators=(",", ":")).encode()).hexdigest()


def array_sha(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        a = np.ascontiguousarray(a, dtype=np.int64)
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def split_audit(m, y, rid, clip, dataset, group=None):
    a = [np.asarray(m[k+"_indices"], dtype=np.int64) for k in ("train", "val", "test")]
    total = len(y)
    for x in a:
        if not len(x) or x.min() < 0 or x.max() >= total or len(np.unique(x)) != len(x):
            raise ValueError("Invalid or duplicate split indices")
    tr, va, te = a
    if len(np.unique(np.concatenate(a))) != sum(map(len, a)) or sum(map(len, a)) != total:
        raise ValueError("Clip split overlap or missing clips")
    def overlap(arr, i, j):
        return len(set(arr[a[i]].tolist()) & set(arr[a[j]].tolist()))
    rec = [overlap(rid, i, j) for i, j in [(0,1),(0,2),(1,2)]]
    if rec[1] or rec[2] or (dataset != "shipsear" and rec[0]):
        raise ValueError(f"Recording split violation {dataset}: {rec}")
    if dataset != "shipsear":
        if group is None or any(overlap(group, i, j) for i,j in [(0,1),(0,2),(1,2)]):
            raise ValueError("Vessel-name/configuration group overlap")
    else:
        expected = {28,74,75,94,26,29,51,70,8,10,12,14,54,62,19,23,25,83,89,91}
        if set(map(int, rid[te])) != expected or len(te) != 767:
            raise ValueError("ShipsEar fixed test IDs/count do not match manuscript")
    if len(set(zip(rid.tolist(), clip.tolist()))) != total:
        raise ValueError("Duplicate (recording, clip index) keys")
    return {"n_train":len(tr), "n_val":len(va), "n_test":len(te),
            "recording_overlap_train_val":rec[0], "recording_overlap_train_test":rec[1],
            "recording_overlap_val_test":rec[2]}


def contexts(rid, ci, k=10):
    """Identical to source full_contiguous_contexts: split at gaps, stride K."""
    rid, ci = np.asarray(rid), np.asarray(ci)
    out = []
    for r in sorted(set(rid.tolist())):
        ids = np.where(rid == r)[0]
        ids = ids[np.argsort(ci[ids])]
        for run in np.split(ids, np.where(np.diff(ci[ids]) != 1)[0] + 1):
            out.extend(run[j:j+k] for j in range(0, len(run)-k+1, k))
    if not out:
        raise ValueError("No complete contiguous 30-second test contexts")
    return np.stack(out).astype(np.int64)


def metric(y, p, nc):
    return {"n": int(len(y)), "accuracy":float(accuracy_score(y,p)),
            "macro_f1":float(f1_score(y,p,labels=list(range(nc)),average="macro",zero_division=0))}


def evaluate_logits(logits, y, rid, ci, gi, nc):
    logits = np.asarray(logits)
    y, rid, ci, gi = map(np.asarray,(y,rid,ci,gi))
    if logits.shape != (len(y), nc) or not np.isfinite(logits).all():
        raise ValueError("Unexpected logits shape/non-finite values")
    if not (len(y)==len(rid)==len(ci)==len(gi)) or len(set(gi.tolist()))!=len(gi):
        raise ValueError("Misaligned/duplicate test clip indices")
    ids = contexts(rid,ci)
    if not (y[ids]==y[ids][:,:1]).all():
        raise ValueError("Context spans multiple labels")
    z=logits[ids].astype(np.float64)
    scores=np.cumsum(z,axis=1)/np.arange(1,11)[None,:,None]
    pred=scores.argmax(2)
    truth=y[ids[:,0]]
    trajectory={str(t):metric(truth,pred[:,j],nc) for j,t in enumerate(HORIZONS)}
    result={"n_contexts":int(len(ids)), "context_id_sha256":array_sha(gi[ids],truth,rid[ids],ci[ids]),
            "all3":metric(y,logits.argmax(1),nc),"first":trajectory["3"],"last":trajectory["30"],
            "trajectory":trajectory}
    samples={"context_global_indices":gi[ids],"target":truth,"predictions":pred,
             "recording_id":rid[ids[:,0]],"clip_indices":ci[ids]}
    return result,samples


def matches(actual, expected, keys=("all3","first","last"), atol=1e-8):
    if actual["n_contexts"]!=expected["n_contexts"]:
        return False
    return all(abs(actual[k][m]-expected[k][m])<=atol
               for k in keys if k in expected for m in METRICS)


def check_ref(actual, expected, keys, name):
    if not matches(actual,expected,keys):
        raise RuntimeError(f"{name} does not match frozen reference; refusing to overwrite/mix results. "
                           f"Actual={ {k:actual[k] for k in keys} }; expected={ {k:expected.get(k) for k in keys} }")


def summary(values):
    x=np.asarray(values,float)
    if len(x)<1 or not np.isfinite(x).all():
        raise ValueError("Empty or non-finite statistic")
    return {"n":len(x),"mean":float(x.mean()),"std":float(x.std(ddof=1)) if len(x)>1 else None}


def paired(values):
    """Seed-level paired differences in percentage points; two-sided tests."""
    x=np.asarray(values,float); r=summary(x); n=len(x)
    mean=r["mean"]; std=r["std"]
    r.update({"wins":int((x>1e-9).sum()),"ties":int((abs(x)<=1e-9).sum()),"losses":int((x< -1e-9).sum())})
    if n<2:
        r.update(ci_low=None,ci_high=None,paired_t_p=None,wilcoxon_p=None,cohen_dz=None)
        return r
    if std<1e-12:
        lo=hi=mean; tp=1.0 if abs(mean)<1e-12 else None; dz=None
    else:
        margin=float(stats.t.ppf(.975,n-1))*std/np.sqrt(n)
        lo,hi=mean-margin,mean+margin
        tp=float(stats.ttest_1samp(x,0).pvalue); dz=mean/std
    wp=1.0 if np.all(abs(x)<1e-12) else float(stats.wilcoxon(np.round(x,10),alternative="two-sided").pvalue)
    r.update(ci_low=float(lo),ci_high=float(hi),paired_t_p=tp,wilcoxon_p=wp,cohen_dz=dz)
    return r


def holm(rows, p_key="paired_t_p"):
    valid=sorted([(i,r[p_key]) for i,r in enumerate(rows) if r.get(p_key) is not None],key=lambda t:t[1])
    for r in rows:r[p_key+"_holm"]=None
    # Family includes the prespecified endpoints even if a test is degenerate.
    n=len(rows);prev=0.
    for j,(i,p) in enumerate(valid):
        prev=max(prev,min(1.,(n-j)*p))
        rows[i][p_key+"_holm"]=prev
    return rows
