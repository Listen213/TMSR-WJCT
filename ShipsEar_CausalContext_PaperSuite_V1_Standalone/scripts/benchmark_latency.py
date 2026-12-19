#!/usr/bin/env python3
from __future__ import annotations
import time,sys,json
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg,choose_device,save_json
from models.tmsr_net import build_tmsr,neural_macs,count_params
cfg=load_cfg(ROOT);dev=choose_device(cfg['runtime']['device']);m=build_tmsr(cfg).to(dev).eval();x=torch.randn(1,1,128,47,device=dev)
with torch.no_grad():
 for _ in range(30):m(x)
 if dev.type=='cuda':torch.cuda.synchronize()
 ts=[]
 for _ in range(200):
  t=time.perf_counter();m(x)
  if dev.type=='cuda':torch.cuda.synchronize()
  ts.append((time.perf_counter()-t)*1000)
o={'device':str(dev),'batch1_latency_ms_mean':float(np.mean(ts)),'batch1_latency_ms_p50':float(np.median(ts)),'batch1_latency_ms_p95':float(np.quantile(ts,.95)),'params':count_params(m),'macs_per_3s':neural_macs(m),'note':'Hardware-specific supplementary measurement.'};save_json(o,ROOT/'reports'/'latency_profile.json');print(o)
