#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np,torch
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg,save_json

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();cfg=load_cfg(ROOT);o=torch.load(ROOT/cfg['paths']['cache_dir']/'deepship_power_allclips.pt',map_location='cpu',weights_only=False);y=o['y'].numpy();rid=o['recording_id'].numpy();vid=o['vessel_id'].numpy();idx=np.arange(len(y));trf=float(cfg['segment_random']['train_fraction']);vaf=float(cfg['segment_random']['val_fraction']);tef=float(cfg['segment_random']['test_fraction']);assert abs(trf+vaf+tef-1)<1e-8
 tr,tmp=train_test_split(idx,test_size=1-trf,random_state=a.seed,stratify=y);rel=tef/(vaf+tef);va,te=train_test_split(tmp,test_size=rel,random_state=a.seed+1000,stratify=y[tmp])
 rv=len(set(rid[tr])&set(rid[te]));vv=len(set(vid[tr])&set(vid[te]));payload={'seed':a.seed,'protocol':'clip_segment_random_diagnostic','train_indices':tr.tolist(),'val_indices':va.tolist(),'test_indices':te.tolist(),'train_test_recording_overlap_count':rv,'train_test_vessel_overlap_count':vv};payload['fingerprint']=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:16];save_json(payload,ROOT/'manifests'/f'segment_random_seed{a.seed}.json');print(f'SEGMENT-RANDOM seed={a.seed} train/val/test={len(tr)}/{len(va)}/{len(te)} train-test recording overlap={rv} vessel overlap={vv}')
if __name__=='__main__':main()
