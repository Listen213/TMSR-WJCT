#!/usr/bin/env python3
"""Leakage/count audit for every seed and dataset manifest."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg,load_json


def one(dataset,seed):
    cfg=load_cfg();cache=ROOT/'cache'/f'{dataset}_power_allclips.pt';mf=ROOT/'manifests'/dataset/f'seed{seed}.json';o=torch.load(cache,map_location='cpu',weights_only=False);m=load_json(mf);y=o['y'].numpy();rid=o['recording_id'].numpy();tr=np.asarray(m['train_indices']);va=np.asarray(m['val_indices']);te=np.asarray(m['test_indices'])
    row={'dataset':dataset,'seed':seed,'n_total':len(y),'n_train':len(tr),'n_val':len(va),'n_test':len(te),'recording_overlap_train_val':len(set(rid[tr])&set(rid[va])),'recording_overlap_train_test':len(set(rid[tr])&set(rid[te])),'recording_overlap_val_test':len(set(rid[va])&set(rid[te]))}
    if dataset=='shipsear':
        row['group_kind']='fixed_test_recording';row['group_overlap_train_test']=row['recording_overlap_train_test'];row['group_overlap_val_test']=row['recording_overlap_val_test'];row['test_recordings']=len(set(rid[te]));row['contract_ok']=int(len(te)==int(cfg['shipsear']['expected_test_clips']) and row['recording_overlap_train_test']==0 and row['recording_overlap_val_test']==0)
    else:
        key='vessel_id' if dataset=='deepship' else 'group_id';g=o[key].numpy();row['group_kind']='normalized_vessel_name' if dataset=='deepship' else 'configuration';row['group_overlap_train_val']=len(set(g[tr])&set(g[va]));row['group_overlap_train_test']=len(set(g[tr])&set(g[te]));row['group_overlap_val_test']=len(set(g[va])&set(g[te]));row['test_groups']=len(set(g[te]));row['test_recordings']=len(set(rid[te]));row['contract_ok']=int(row['group_overlap_train_val']==0 and row['group_overlap_train_test']==0 and row['group_overlap_val_test']==0 and row['recording_overlap_train_val']==0 and row['recording_overlap_train_test']==0 and row['recording_overlap_val_test']==0)
    for c in sorted(set(y.tolist())):
        row[f'class{c}_train']=int((y[tr]==c).sum());row[f'class{c}_val']=int((y[va]==c).sum());row[f'class{c}_test']=int((y[te]==c).sum())
    return row


def main():
    cfg=load_cfg();rows=[]
    for d in ['shipsear','deepship','wolfset']:
        for s in cfg['seeds']:rows.append(one(d,int(s)))
    df=pd.DataFrame(rows);df.to_csv(ROOT/'paper_tables'/'table_protocol_audit.csv',index=False)
    bad=df[df.contract_ok!=1]
    if len(bad):raise RuntimeError('Protocol audit failed:\n'+bad.to_string(index=False))
    print('PROTOCOL AUDIT PASS: 30/30 seed-dataset manifests satisfy their leakage contracts')
if __name__=='__main__':main()
