#!/usr/bin/env python3
from __future__ import annotations
import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg
from models.tmsr_net import build_tmsr,build_sema
from training.sema_trainer import causal_loss

def main():
 cfg=load_cfg(ROOT);sema=build_sema(cfg,build_tmsr(cfg)).freeze_encoder();x=torch.randn(3,4,1,128,47);y=torch.tensor([0,1,2]);s,w,f=sema.forward_sequence(x);loss=causal_loss(s,y);loss.backward();assert any(p.grad is not None for p in sema.gate_parameters()) and all(p.grad is None for p in sema.encoder.parameters());print('SEMA MINI E2E PASS loss=%.6f w=%.3f±%.3f 3sInvariant=%s'%(float(loss.detach()),float(w.mean().detach()),float(w.std(unbiased=False).detach()),str(bool(torch.allclose(s[:,0],f[:,0],atol=1e-5)))))
if __name__=='__main__':main()
