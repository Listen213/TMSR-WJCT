from __future__ import annotations
import csv, json, os
from pathlib import Path
import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]

def safe_exists(path):
    try:
        return Path(path).exists()
    except OSError:
        return False

def load_cfg():
    with (ROOT / "config.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def resolved_paths(cfg):
    p = cfg["paths"].copy()
    p["shipsear_project"] = os.getenv("SHIPSEAR_MAIN_ROOT", p["shipsear_project"])
    p["extra_project"] = os.getenv("ESWA_EXTRA_ROOT", p["extra_project"])
    p["raw_shipsear"] = os.getenv("SHIPSEAR_RAW_ROOT", p["raw_shipsear"])
    return {k: Path(v) if k in ("shipsear_project", "extra_project", "raw_shipsear") else ROOT / v
            for k, v in p.items()}

def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def log1p_z(x, eps=1e-6):
    q = torch.log1p(torch.clamp(x.float(), min=0.0))
    mu = q.mean(dim=(-2, -1), keepdim=True)
    sd = q.std(dim=(-2, -1), keepdim=True, unbiased=False)
    return (q - mu) / (sd + float(eps))

def full_contiguous_contexts(rid, ci, k=10, stride=None):
    """Same contiguous same-recording grouping rule as the source paper suite."""
    rid = np.asarray(rid, dtype=int)
    ci = np.asarray(ci, dtype=int)
    stride = int(k if stride is None else stride)
    out = []
    for r in sorted(set(rid.tolist())):
        idx = np.where(rid == r)[0]
        idx = idx[np.argsort(ci[idx])]
        run = []
        def flush(a):
            if len(a) >= k:
                for j in range(0, len(a) - k + 1, stride):
                    out.append(np.asarray(a[j:j+k], dtype=int))
        for ii in idx:
            ii = int(ii)
            if not run or int(ci[ii]) == int(ci[run[-1]]) + 1:
                run.append(ii)
            else:
                flush(run)
                run = [ii]
        flush(run)
    return out

def metrics(y, pred):
    labels = list(range(5))
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
    }

def expected_conditions(cfg):
    exp = cfg["experiment"]
    return {(n, int(s)) for n in exp["noise_types"] for s in exp["snr_db"]}

def seed_is_complete(rows, seed, cfg):
    want = expected_conditions(cfg)
    got = {(str(r["noise"]), int(float(r["snr_db"]))) for r in rows
           if int(float(r["seed"])) == int(seed)}
    return want.issubset(got)

def rows_complete(rows, cfg):
    return all(seed_is_complete(rows, s, cfg) for s in cfg["experiment"]["seeds"])
