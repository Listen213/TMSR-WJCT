#!/usr/bin/env python3
from __future__ import annotations
import sys,json
from pathlib import Path
import numpy as np,torch
from sklearn.model_selection import StratifiedKFold,train_test_split
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg,save_json
from data.shipsear_meta import load_recording_table

def main():
 cfg=load_cfg(ROOT);tab=load_recording_table(cfg['paths']['raw_shipsear']);rec=tab.recording_id.to_numpy();lab=tab.label.to_numpy();sk=StratifiedKFold(n_splits=5,shuffle=True,random_state=2026);cache=torch.load(ROOT/'cache'/'official_power_allclips.pt',map_location='cpu',weights_only=False);rid=cache['recording_id'].numpy();y=cache['y'].numpy()
 for fold,(trr,ter) in enumerate(sk.split(rec,lab)):
  pool_rec=rec[trr];pool_lab=lab[trr];train_rec,val_rec=train_test_split(pool_rec,test_size=.16,random_state=3000+fold,stratify=pool_lab,shuffle=True);test_rec=rec[ter];idx=np.arange(len(rid));tr=idx[np.isin(rid,train_rec)];va=idx[np.isin(rid,val_rec)];te=idx[np.isin(rid,test_rec)];payload={'protocol':'recording_cv5','fold':fold,'train_recordings':sorted(map(int,train_rec)),'val_recordings':sorted(map(int,val_rec)),'test_recordings':sorted(map(int,test_rec)),'train_indices':tr.tolist(),'val_indices':va.tolist(),'test_indices':te.tolist()};save_json(payload,ROOT/'manifests'/f'recording_cv5_fold{fold}.json');print('CV fold',fold,'rec',len(train_rec),len(val_rec),len(test_rec),'clips',len(tr),len(va),len(te))
if __name__=='__main__':main()
