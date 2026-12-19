#!/usr/bin/env python3
from pathlib import Path
import sys,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg
from models.tmsr import build_tmsr
from scripts.train_component_ablation import loss_for_variant

def main():
    cfg=load_cfg();m=build_tmsr(cfg);x=torch.randn(4,1,128,47);feat=m.forward_features(x);assert feat.shape==(4,80,8,12),feat.shape
    y=torch.tensor([0,1]);G,K=2,2
    for v in ['context_full','full_bag','mean_jk_bag','worst_jk_bag']:
        loss,_=loss_for_variant(m,feat,y,G,K,v,4);assert torch.isfinite(loss);loss.backward(retain_graph=True);m.zero_grad(set_to_none=True)
    print('SELF TEST PASS: TMSR shape and all four ablation objectives are valid.')
if __name__=='__main__':main()
