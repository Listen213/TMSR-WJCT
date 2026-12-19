#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np, torch
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from utils import load_cfg,save_json

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--seed',type=int,required=True); args=ap.parse_args(); cfg=load_cfg(ROOT)
    o=torch.load(ROOT/cfg['paths']['cache_dir']/'official_power_allclips.pt',map_location='cpu',weights_only=False); y=o['y'].numpy(); rid=o['recording_id'].numpy()
    tids=set(sum([list(v) for v in cfg['benchmark']['fixed_test_ids'].values()],[])); all_idx=np.arange(len(y)); te=all_idx[np.isin(rid,list(tids))]; pool=all_idx[~np.isin(rid,list(tids))]
    tr,va=train_test_split(pool,test_size=float(cfg['benchmark']['validation_fraction_of_non_test_clips']),random_state=int(args.seed),shuffle=True,stratify=y[pool])
    if len(te)!=int(cfg['benchmark']['expected_test_clips']) or len(pool)!=int(cfg['benchmark']['expected_non_test_clips']): raise RuntimeError('split count')
    if args.seed==48:
        e=cfg['benchmark']['expected_seed48_split']; assert (len(tr),len(va),len(te))==(int(e['train']),int(e['val']),int(e['test']))
    payload={'seed':args.seed,'train_indices':tr.tolist(),'val_indices':va.tolist(),'test_indices':te.tolist(),'test_recording_ids':sorted(set(rid[te].tolist()))}
    fp=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:16]; payload['fingerprint']=fp
    out=ROOT/cfg['paths']['manifest_dir']/f'seed{args.seed}.json'; save_json(payload,out)
    print(f'MANIFEST READY seed={args.seed} train/val/test={len(tr)}/{len(va)}/{len(te)} fingerprint={fp}')
    for c in range(5): print(f'class {chr(65+c)} train/val/test={(y[tr]==c).sum()}/{(y[va]==c).sum()}/{(y[te]==c).sum()}')
    print('TEST IDS:',payload['test_recording_ids'])
if __name__=='__main__': main()
