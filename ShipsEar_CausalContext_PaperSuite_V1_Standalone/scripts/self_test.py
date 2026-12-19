#!/usr/bin/env python3
from __future__ import annotations
import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg
from models.tmsr_net import build_tmsr,build_sema,count_params,count_trainable,neural_macs,gate_macs,state_bytes
from models.smhl_resnet18 import ResNet18,SMHLResNet18
from training.wjct_trainer import wjct_losses

def main():
 cfg=load_cfg(ROOT);enc=build_tmsr(cfg);sema=build_sema(cfg,enc).freeze_encoder();rp=count_params(ResNet18());sp=count_params(SMHLResNet18());assert count_params(enc)==177377 and rp==11172805 and sp==11177950 and count_params(sema)<200000;x=torch.randn(2,10,1,128,47);sema.eval()
 with torch.no_grad():s,w,f=sema.forward_sequence(x)
 assert s.shape==(2,10,5) and w.shape==(2,10) and float(w.min())>=.5-1e-6 and float(w.max())<=1.5+1e-6 and torch.allclose(s[:,0],f[:,0],atol=1e-5,rtol=1e-5);state=None;outs=[]
 with torch.no_grad():
  for t in range(10):o,state,ww=sema.step(x[:,t],state);outs.append(o)
 assert torch.allclose(torch.stack(outs,1),s,atol=2e-5,rtol=2e-5);feat=enc.forward_features(torch.randn(8,1,128,47));loss,st=wjct_losses(enc,feat,torch.tensor([0,1]),2,4,int(cfg['wjct']['quarters']));assert torch.isfinite(loss);print(f'REFERENCE PARAM CONTRACT PASS ResNet18={rp:,} SMHL={sp:,}');print(f'SEMA CONTRACT PASS encoder={count_params(enc):,} total={count_params(sema):,} gateTrainable={count_trainable(sema):,} weightRange=[{float(w.min()):.3f},{float(w.max()):.3f}]');print(f'STREAMING INVARIANT PASS first3sExact=YES causalStepMatchesBatch=YES state={state_bytes(sema)}B per3sEncoderMACs={neural_macs(enc)/1e6:.3f}M gateMACs={gate_macs(sema)/1e6:.4f}M');print('SEMA-TMSR SELF TEST PASS')
if __name__=='__main__':main()
