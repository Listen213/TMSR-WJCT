#!/usr/bin/env python3
from __future__ import annotations
import sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg
from models.tmsr_net import build_tmsr,build_sema
from training.sema_trainer import StrictContiguousSampler,nonoverlap_full_windows,split_gate_recordings,fetch_contexts,causal_loss
class FakeDS:
 def __init__(self):
  xs=[];ys=[];rs=[];cs=[];rid=1
  for y in range(5):
   for rr in range(3):
    for c in range(14):xs.append(torch.randn(1,128,47));ys.append(y);rs.append(rid);cs.append(c)
    rid+=1
  self.x=xs;self.y=torch.tensor(ys);self.recording_id=torch.tensor(rs);self.clip_index=torch.tensor(cs)
 def __len__(self):return len(self.y)
 def __getitem__(self,i):return self.x[i],self.y[i],self.recording_id[i],self.clip_index[i],torch.tensor(i)
def main():
 cfg=load_cfg(ROOT);ds=FakeDS();tr,va=split_gate_recordings(ds,48,.2);sam=StrictContiguousSampler(ds,10,4,48,tr);wins=sam.sample_indices();vw=nonoverlap_full_windows(ds,10,va);assert len(wins)==4 and vw;sema=build_sema(cfg,build_tmsr(cfg)).freeze_encoder();x,y,_=fetch_contexts(ds,wins,torch.device('cpu'));s,w,f=sema.forward_sequence(x);loss=causal_loss(s,y);loss.backward();print(f'SEMA SYNTHETIC STREAMING SMOKE PASS gateTrainRec={len(tr)} gateValRec={len(va)} trainWindows={len(sam.windows)} valWindows={len(vw)} loss={float(loss.detach()):.6f}')
if __name__=='__main__':main()
