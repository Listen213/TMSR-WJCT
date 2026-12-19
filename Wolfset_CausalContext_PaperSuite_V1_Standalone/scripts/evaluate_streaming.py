#!/usr/bin/env python3
from __future__ import annotations
import argparse,sys
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,choose_device,save_json
from data.cached_benchmark_dataset import BenchmarkDataset,load_manifest
from models.tmsr_net import build_tmsr,build_sema,count_params,neural_macs,gate_macs,state_bytes
from training.metrics import classification_metrics,recording_balanced_accuracy,vessel_balanced_accuracy
from paper_common import full_contiguous_contexts,max_available_recording_groups,aggregate_prefix

def metric(y,p,r,g):
 m=classification_metrics(y,p);m['recording_balanced_accuracy']=recording_balanced_accuracy(y,p,r);gb=vessel_balanced_accuracy(y,p,g);m['group_balanced_accuracy']=gb;m['vessel_balanced_accuracy']=gb;return m

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();cfg=load_cfg(ROOT);dev=choose_device(cfg['runtime']['device']);eps=float(cfg['frontend']['eps']);k=int(cfg['streaming']['full_context_chunks']);mf=load_manifest(ROOT/'manifests'/f'seed{a.seed}.json');ds=BenchmarkDataset(ROOT/'cache'/'wolfset_power_allclips.pt',mf['test_indices'],eps)
 enc=build_tmsr(cfg);ck=torch.load(ROOT/'outputs'/f'seed{a.seed}'/'encoder_wjct'/'model.pth',map_location='cpu',weights_only=False);enc.load_state_dict(ck['state_dict']);enc=enc.to(dev).eval();sema=None;selected='cummean';sckp=ROOT/'outputs'/f'seed{a.seed}'/'sema'/'stream_model.pth'
 if sckp.exists():
  sema=build_sema(cfg,build_tmsr(cfg));sck=torch.load(sckp,map_location='cpu',weights_only=False);sema.load_state_dict(sck['state_dict']);selected=sck.get('selected_streamer','cummean');sema=sema.to(dev).eval()
 loader=DataLoader(ds,batch_size=int(cfg['profile']['batch_size']),shuffle=False,num_workers=int(cfg['runtime']['num_workers']));hs=[];zs=[];yy=[];rr=[];cc=[];gg=[]
 with torch.no_grad():
  for x,y,r,c,gi in loader:
   h,z=enc.encode(x.float().to(dev));hs.append(h.cpu());zs.append(z.cpu());yy+=y.tolist();rr+=r.tolist();cc+=c.tolist();gg+=gi.tolist()
 h=torch.cat(hs).numpy();z=torch.cat(zs).numpy();y=np.asarray(yy,int);rid=np.asarray(rr,int);ci=np.asarray(cc,int);gi=np.asarray(gg,int);vid=ds.vessel_id.numpy();clipm=metric(y,z.argmax(1),rid,vid)
 full=full_contiguous_contexts(rid,ci,k=k,stride=k);curve={};sema_curve={};first=final=None
 if full:
  Z=np.stack([z[q] for q in full]);Y=np.asarray([y[q[0]] for q in full]);R=np.asarray([rid[q[0]] for q in full]);V=np.asarray([vid[q[0]] for q in full]);cum=aggregate_prefix(Z,'cumlogit_mean')
  for t in range(k):curve[str((t+1)*3)]=metric(Y,cum[:,t].argmax(1),R,V)
  first=curve['3'];final=curve[str(k*3)]
  if sema is not None:
   H=np.stack([h[q] for q in full]);
   with torch.no_grad():S,W,F=sema.forward_encoded(torch.from_numpy(H).float().to(dev),torch.from_numpy(Z).float().to(dev));S=S.cpu().numpy()
   for t in range(k):sema_curve[str((t+1)*3)]=metric(Y,S[:,t].argmax(1),R,V)
 max_groups=max_available_recording_groups(rid,ci,max_k=k);MZ=np.stack([z[q].mean(0) for q in max_groups]);MY=np.asarray([y[q[0]] for q in max_groups]);MR=np.asarray([rid[q[0]] for q in max_groups]);MV=np.asarray([vid[q[0]] for q in max_groups]);max30=metric(MY,MZ.argmax(1),MR,MV)
 out={'seed':a.seed,'protocol':mf['protocol'],'paper_main_streamer':'cumlogit_mean','gate_preselection_if_available':selected,'test_clips_3s':clipm,'full30_same_subset':{'n_contexts':len(full),'first3s':first,'cummean_30s':final,'curve':curve,'sema_curve':sema_curve},'max_available_up_to_30s_per_test_recording':{'n_recordings':len(max_groups),'cummean':max30},'test_groups':len(set(vid.tolist())),'group_kind':ds.group_kind,'test_vessels':len(set(vid.tolist())),'test_recordings':len(set(rid.tolist())),'encoder_params':count_params(enc),'per3s_encoder_macs':neural_macs(enc),'sema_total_params_if_used':count_params(sema) if sema else None,'sema_gate_macs_if_used':gate_macs(sema) if sema else None,'sema_state_bytes_fp32_if_used':state_bytes(sema) if sema else None}
 od=ROOT/'outputs'/f'seed{a.seed}';od.mkdir(parents=True,exist_ok=True);save_json(out,od/'streaming_main.json');np.savez_compressed(od/'main_eval_cache.npz',embedding=h,logits=z,y=y,recording_id=rid,vessel_id=vid,clip_index=ci,global_index=gi)
 print(f'MAIN 3s seed={a.seed} Acc={100*clipm["accuracy"]:.2f}% F1={100*clipm["macro_f1"]:.2f}% RB={100*clipm["recording_balanced_accuracy"]:.2f}% GB={100*clipm["group_balanced_accuracy"]:.2f}% testG={len(set(vid))} testR={len(set(rid))}')
 if full:
  print('FAIR SAME-SUBSET CONTEXT CURVE | n_full30=',len(full));print(' sec | CumMean Acc/F1'+(' | SEMA Acc/F1' if sema_curve else ''))
  for sec in sorted(curve,key=lambda x:int(x)):
   m=curve[sec];s=f'{int(sec):3d}s | {100*m["accuracy"]:6.2f}/{100*m["macro_f1"]:6.2f}'
   if sema_curve:q=sema_curve[sec];s+=f' | {100*q["accuracy"]:6.2f}/{100*q["macro_f1"]:6.2f}'
   print(s)
 print('MAX-AVAILABLE <=30s per recording Acc=%.2f F1=%.2f RB=%.2f GB=%.2f'%(100*max30['accuracy'],100*max30['macro_f1'],100*max30['recording_balanced_accuracy'],100*max30['group_balanced_accuracy']))
if __name__=='__main__':main()
