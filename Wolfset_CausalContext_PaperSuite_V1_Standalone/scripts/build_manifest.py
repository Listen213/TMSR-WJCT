#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg,save_json

def classwise_group_split(y,group,train_frac,val_frac,seed):
    rng=np.random.default_rng(int(seed)); train_g=[];val_g=[];test_g=[]
    for cls in sorted(set(y.tolist())):
        gs=np.array(sorted(set(group[y==cls].tolist())),dtype=int);rng.shuffle(gs);n=len(gs)
        if n<3: raise RuntimeError(f'class {cls} has only {n} groups; need >=3')
        nte=max(1,int(round(n*(1-train_frac-val_frac))));nva=max(1,int(round(n*val_frac)))
        if nte+nva>=n:nva=max(1,n-nte-1)
        test_g.extend(gs[:nte].tolist());val_g.extend(gs[nte:nte+nva].tolist());train_g.extend(gs[nte+nva:].tolist())
    return set(train_g),set(val_g),set(test_g)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();cfg=load_cfg(ROOT)
    o=torch.load(ROOT/cfg['paths']['cache_dir']/'wolfset_power_allclips.pt',map_location='cpu',weights_only=False)
    y=o['y'].numpy();rid=o['recording_id'].numpy();gid=o.get('group_id',o['vessel_id']).numpy();idx=np.arange(len(y));group_kind=str(o.get('group_kind',cfg['benchmark'].get('main_group','recording')))
    trf=float(cfg['benchmark']['train_fraction_groups']);vaf=float(cfg['benchmark']['val_fraction_groups']);tg,vg,eg=classwise_group_split(y,gid,trf,vaf,a.seed)
    tr=idx[np.isin(gid,list(tg))];va=idx[np.isin(gid,list(vg))];te=idx[np.isin(gid,list(eg))]
    if set(gid[tr])&set(gid[va]) or set(gid[tr])&set(gid[te]) or set(gid[va])&set(gid[te]):raise RuntimeError('GROUP LEAKAGE')
    if set(rid[tr])&set(rid[va]) or set(rid[tr])&set(rid[te]) or set(rid[va])&set(rid[te]):raise RuntimeError('RECORDING LEAKAGE')
    protocol=f'{group_kind}_disjoint_repeated_holdout'
    payload={'seed':a.seed,'protocol':protocol,'group_kind':group_kind,'train_indices':tr.tolist(),'val_indices':va.tolist(),'test_indices':te.tolist(),'train_group_ids':sorted(tg),'val_group_ids':sorted(vg),'test_group_ids':sorted(eg),'train_recording_ids':sorted(set(rid[tr].tolist())),'val_recording_ids':sorted(set(rid[va].tolist())),'test_recording_ids':sorted(set(rid[te].tolist()))}
    payload['fingerprint']=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:16];save_json(payload,ROOT/cfg['paths']['manifest_dir']/f'seed{a.seed}.json')
    print(f'{group_kind.upper()}-DISJOINT MANIFEST seed={a.seed} clips train/val/test={len(tr)}/{len(va)}/{len(te)} groups={len(tg)}/{len(vg)}/{len(eg)} recordings={len(set(rid[tr]))}/{len(set(rid[va]))}/{len(set(rid[te]))} fp={payload["fingerprint"]}')
    for c,name in enumerate(cfg['benchmark']['class_names']):
        print(f'{name:14s} clips {(y[tr]==c).sum():5d}/{(y[va]==c).sum():5d}/{(y[te]==c).sum():5d} groups {len(set(gid[tr][y[tr]==c]))}/{len(set(gid[va][y[va]==c]))}/{len(set(gid[te][y[te]==c]))}')
if __name__=='__main__':main()
