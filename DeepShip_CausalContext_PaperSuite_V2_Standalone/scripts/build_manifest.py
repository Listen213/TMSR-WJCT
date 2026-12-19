#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg,save_json

def classwise_group_split(y,group,train_frac,val_frac,seed):
    rng=np.random.default_rng(int(seed)); train_g=[];val_g=[];test_g=[]
    for cls in sorted(set(y.tolist())):
        gs=np.array(sorted(set(group[y==cls].tolist())),dtype=int);rng.shuffle(gs);n=len(gs)
        nte=max(1,int(round(n*(1-train_frac-val_frac))));nva=max(1,int(round(n*val_frac)))
        if nte+nva>=n:nva=max(1,n-nte-1)
        test_g.extend(gs[:nte].tolist());val_g.extend(gs[nte:nte+nva].tolist());train_g.extend(gs[nte+nva:].tolist())
    return set(train_g),set(val_g),set(test_g)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();cfg=load_cfg(ROOT)
    o=torch.load(ROOT/cfg['paths']['cache_dir']/'deepship_power_allclips.pt',map_location='cpu',weights_only=False);y=o['y'].numpy();rid=o['recording_id'].numpy();vid=o['vessel_id'].numpy();idx=np.arange(len(y))
    trf=float(cfg['benchmark']['train_fraction_vessels']);vaf=float(cfg['benchmark']['val_fraction_vessels']);tg,vg,eg=classwise_group_split(y,vid,trf,vaf,a.seed)
    tr=idx[np.isin(vid,list(tg))];va=idx[np.isin(vid,list(vg))];te=idx[np.isin(vid,list(eg))]
    if set(vid[tr])&set(vid[va]) or set(vid[tr])&set(vid[te]) or set(vid[va])&set(vid[te]):raise RuntimeError('VESSEL LEAKAGE')
    if set(rid[tr])&set(rid[va]) or set(rid[tr])&set(rid[te]) or set(rid[va])&set(rid[te]):raise RuntimeError('RECORDING LEAKAGE')
    payload={'seed':a.seed,'protocol':'vessel_name_disjoint_repeated_holdout','train_indices':tr.tolist(),'val_indices':va.tolist(),'test_indices':te.tolist(),'train_vessel_ids':sorted(tg),'val_vessel_ids':sorted(vg),'test_vessel_ids':sorted(eg),'train_recording_ids':sorted(set(rid[tr].tolist())),'val_recording_ids':sorted(set(rid[va].tolist())),'test_recording_ids':sorted(set(rid[te].tolist()))}
    payload['fingerprint']=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:16];save_json(payload,ROOT/cfg['paths']['manifest_dir']/f'seed{a.seed}.json')
    print(f'VESSEL-DISJOINT MANIFEST seed={a.seed} clips train/val/test={len(tr)}/{len(va)}/{len(te)} vessels={len(tg)}/{len(vg)}/{len(eg)} recordings={len(set(rid[tr]))}/{len(set(rid[va]))}/{len(set(rid[te]))} fp={payload["fingerprint"]}')
    for c,name in enumerate(cfg['benchmark']['class_names']):print(f'{name:14s} clips {(y[tr]==c).sum():5d}/{(y[va]==c).sum():5d}/{(y[te]==c).sum():5d} vessels {len(set(vid[tr][y[tr]==c]))}/{len(set(vid[va][y[va]==c]))}/{len(set(vid[te][y[te]==c]))}')
if __name__=='__main__':main()
