#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np,torch
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg,save_json

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();cfg=load_cfg(ROOT);o=torch.load(ROOT/cfg['paths']['cache_dir']/'official_power_allclips.pt',map_location='cpu',weights_only=False);y=o['y'].numpy();rid=o['recording_id'].numpy();idx=np.arange(len(y));trf=float(cfg['segment_random']['train_fraction']);vaf=float(cfg['segment_random']['val_fraction']);tef=float(cfg['segment_random']['test_fraction']);assert abs(trf+vaf+tef-1)<1e-8
 tr,tmp=train_test_split(idx,test_size=vaf+tef,random_state=a.seed,shuffle=True,stratify=y);va,te=train_test_split(tmp,test_size=tef/(vaf+tef),random_state=a.seed+1000,shuffle=True,stratify=y[tmp]);payload={'protocol':'segment_random','seed':a.seed,'train_indices':tr.tolist(),'val_indices':va.tolist(),'test_indices':te.tolist(),'recording_overlap':{'train_val':len(set(rid[tr])&set(rid[va])),'train_test':len(set(rid[tr])&set(rid[te])),'val_test':len(set(rid[va])&set(rid[te]))}};payload['fingerprint']=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:16];save_json(payload,ROOT/'manifests'/f'segment_random_seed{a.seed}.json');print(f'SEGMENT RANDOM seed={a.seed} train/val/test={len(tr)}/{len(va)}/{len(te)} overlap={payload["recording_overlap"]}')
if __name__=='__main__':main()
