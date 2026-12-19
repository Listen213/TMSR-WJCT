#!/usr/bin/env python3
from __future__ import annotations
import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg
from models import build_model
from models.tmsr import TMSRNet
from models.lhknet_reimpl import lhk_loss

def params(m):return sum(p.numel() for p in m.parameters())

def main():
    cfg=load_cfg();x=torch.randn(2,1,128,47);y=torch.tensor([0,1])
    expected={'tmsr':177377,'uatfsn_reimpl':50190,'lhknet_reimpl':818564,'crnn':292325,'efficientnet_b0':4013377,'resnet18':11172805}
    for name in ['tmsr','uatfsn_reimpl','lhknet_reimpl','crnn','efficientnet_b0','resnet18']:
        m=build_model(name,5,cfg).eval();z=m(x);assert z.shape==(2,5),(name,z.shape);print(f'{name:18s} params={params(m):,} output={tuple(z.shape)}')
        if name in expected:assert params(m)==expected[name],(name,params(m),expected[name])
    m=TMSRNet();f=m.forward_features(x);assert f.shape==(2,80,8,12);assert m.leave_quarter_out(f,0,4).shape[-1]==9
    l=build_model('lhknet_reimpl',5,cfg);loss,st=lhk_loss(l,x,y);assert torch.isfinite(loss);print('LHK loss',float(loss.detach()),st)
    print('SELF TEST PASS')
if __name__=='__main__':main()
