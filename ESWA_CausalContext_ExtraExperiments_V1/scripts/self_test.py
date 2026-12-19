#!/usr/bin/env python3
from __future__ import annotations
import sys,torch,numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models import build_model,count_params,approximate_macs
from scripts.common import full_contiguous_contexts

def main():
    x=torch.randn(2,1,128,47)
    for n in ['resnet18','mobilenet_v3_small','efficientnet_b0','crnn','tmsr_ce']:
        m=build_model(n,4,False).eval();y=m(x);assert y.shape==(2,4),(n,y.shape);print(n,'params=',count_params(m),'macs=',approximate_macs(m))
    assert count_params(build_model('tmsr_ce',4,False))==177296
    assert count_params(build_model('tmsr_ce',5,False))==177377
    rid=np.array([0]*12+[1]*5);ci=np.array(list(range(12))+list(range(5)));q=full_contiguous_contexts(rid,ci,10,10);assert len(q)==1 and len(q[0])==10
    print('SELF TEST PASS')
if __name__=='__main__':main()
