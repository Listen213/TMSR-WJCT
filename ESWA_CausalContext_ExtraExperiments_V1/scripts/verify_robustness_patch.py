#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from models import build_model
from scripts.common import load_cfg
from scripts.robustness_common import load_robust_cfg,source_wjct_checkpoint

def main():
    cfg=load_cfg();rc=load_robust_cfg();assert rc['evaluation']['quarters']==4
    for nc in (4,5):
        m=build_model('tmsr_ce',nc,False);x=torch.randn(2,1,128,47);f=m.forward_features(x);assert m.logits_from_features(f).shape==(2,nc)
        for q in range(4):assert m.logits_from_features(m.leave_quarter_out(f,q,4)).shape==(2,nc)
        assert m.logits_from_features(m.leave_quarters_out(f,[0,2],4)).shape==(2,nc)
    missing=[]
    for ds,spec in cfg['source_projects'].items():
        root=Path(spec['root']);print(f'[{ds}] source={root} exists={root.exists()}')
        for seed in rc['seeds']['core']:
            p=source_wjct_checkpoint(root,seed);print('  seed',seed,'WJCT checkpoint',p if p else 'MISSING -> will auto-retrain');
            if p is None:missing.append((ds,seed))
    print('ROBUSTNESS PATCH SELF TEST PASS')
    if missing:print('NOTE: missing WJCT checkpoints will be regenerated automatically:',missing)
if __name__=='__main__':main()
