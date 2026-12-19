#!/usr/bin/env python3
import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg
from models.tmsr_net import build_tmsr,build_sema,count_params,count_trainable,neural_macs,gate_macs,state_bytes
from training.wjct_trainer import wjct_losses
cfg=load_cfg(ROOT);enc=build_tmsr(cfg);assert enc.classifier.out_features==4;assert count_params(enc)<int(cfg['model']['max_total_params']);sema=build_sema(cfg,enc).freeze_encoder();x=torch.randn(2,10,1,128,47);sema.eval()
with torch.no_grad():s,w,f=sema.forward_sequence(x)
assert s.shape==(2,10,4) and w.shape==(2,10);assert torch.allclose(s[:,0],f[:,0],atol=2e-5,rtol=2e-5)
feat=enc.forward_features(torch.randn(8,1,128,47));loss,st=wjct_losses(enc,feat,torch.tensor([0,1]),2,4,int(cfg['wjct']['quarters']));assert torch.isfinite(loss)
print(f'DEEPSHIP MODEL CONTRACT PASS encoder={count_params(enc):,} totalSEMA={count_params(sema):,} gateTrainable={count_trainable(sema):,} per3sMACs={neural_macs(enc)/1e6:.3f}M gateMACs={gate_macs(sema)/1e6:.4f}M state={state_bytes(sema)}B')
