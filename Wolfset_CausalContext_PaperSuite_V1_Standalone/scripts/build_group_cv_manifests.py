#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg,save_json

def fold_assign(y,groups,nfold,seed):
 rng=np.random.default_rng(seed);fmap={}
 for c in sorted(set(y.tolist())):
  gs=np.array(sorted(set(groups[y==c].tolist())),int)
  if len(gs)<nfold:raise RuntimeError(f'class {c} has only {len(gs)} unique groups; need >= {nfold} for 5-fold CV')
  rng.shuffle(gs);offset=int(c)%nfold
  for i,g in enumerate(gs):fmap[int(g)]=(i+offset)%nfold
 return fmap

def build(kind):
 cfg=load_cfg(ROOT);o=torch.load(ROOT/'cache'/'wolfset_power_allclips.pt',map_location='cpu',weights_only=False);y=o['y'].numpy();rid=o['recording_id'].numpy();gid=o.get('group_id',o['vessel_id']).numpy();gkind=str(o.get('group_kind','configuration'))
 if kind=='configuration':
  if gkind!='configuration':raise RuntimeError(f'configuration CV requested but cache group_kind={gkind}')
  groups=gid
 else:groups=rid
 seed=int(cfg[f'{kind}_cv5']['seed']);fmap=fold_assign(y,groups,5,seed);idx=np.arange(len(y))
 for fold in range(5):
  te_g={g for g,f in fmap.items() if f==fold};va_g={g for g,f in fmap.items() if f==(fold+1)%5};tr_g=set(fmap)-te_g-va_g
  tr=idx[np.isin(groups,list(tr_g))];va=idx[np.isin(groups,list(va_g))];te=idx[np.isin(groups,list(te_g))]
  if set(rid[tr])&set(rid[te]) or set(rid[va])&set(rid[te]) or set(rid[tr])&set(rid[va]):raise RuntimeError('recording leakage in CV')
  if kind=='configuration' and (set(gid[tr])&set(gid[te]) or set(gid[va])&set(gid[te]) or set(gid[tr])&set(gid[va])):raise RuntimeError('configuration leakage in CV')
  p={'fold':fold,'protocol':f'{kind}_disjoint_cv5','group_kind':kind,'train_indices':tr.tolist(),'val_indices':va.tolist(),'test_indices':te.tolist(),'train_groups':sorted(tr_g),'val_groups':sorted(va_g),'test_groups':sorted(te_g)}
  save_json(p,ROOT/'manifests'/f'{kind}_cv5_fold{fold}.json');print(kind,'fold',fold,'clips',len(tr),len(va),len(te),'groups',len(tr_g),len(va_g),len(te_g))
if __name__=='__main__':
 import argparse;ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['configuration','recording'],required=True);a=ap.parse_args();build(a.kind)
