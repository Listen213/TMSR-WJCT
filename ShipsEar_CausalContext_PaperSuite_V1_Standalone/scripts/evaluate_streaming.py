#!/usr/bin/env python3
from __future__ import annotations
import argparse,sys,json
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,choose_device,save_json
from data.cached_benchmark_dataset import BenchmarkDataset,load_manifest
from models.tmsr_net import build_tmsr,build_sema,count_params,neural_macs,gate_macs,state_bytes
from training.metrics import classification_metrics,recording_balanced_accuracy
from paper_common import full_contiguous_contexts,max_available_recording_groups,aggregate_prefix

def metric(y,p,r):
    m=classification_metrics(list(map(int,y)),list(map(int,p)));m['recording_balanced_accuracy']=recording_balanced_accuracy(list(map(int,y)),list(map(int,p)),list(map(int,r)));return m

def group_eval_from_scores(scores,y,rid,groups):
    gy=[int(y[q[0]]) for q in groups];gr=[int(rid[q[0]]) for q in groups]
    gz=np.stack([scores[q].mean(0) for q in groups]);return metric(gy,gz.argmax(1),gr)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();cfg=load_cfg(ROOT);dev=choose_device(cfg['runtime']['device']);eps=float(cfg['frontend']['eps']);k=int(cfg['streaming']['full_context_chunks'])
    mf=load_manifest(ROOT/cfg['paths']['manifest_dir']/f'seed{a.seed}.json');ds=BenchmarkDataset(ROOT/cfg['paths']['cache_dir']/'official_power_allclips.pt',mf['test_indices'],eps)
    enc=build_tmsr(cfg);eck=torch.load(ROOT/cfg['paths']['output_dir']/f'seed{a.seed}'/'encoder_wjct'/'model.pth',map_location='cpu',weights_only=False);enc.load_state_dict(eck['state_dict']);enc=enc.to(dev).eval()
    sema=None;selected='cummean'
    sckp=ROOT/cfg['paths']['output_dir']/f'seed{a.seed}'/'sema'/'stream_model.pth'
    if sckp.exists():
        sema=build_sema(cfg,build_tmsr(cfg));sck=torch.load(sckp,map_location='cpu',weights_only=False);sema.load_state_dict(sck['state_dict']);selected=sck.get('selected_streamer','cummean');sema=sema.to(dev).eval()
    loader=DataLoader(ds,batch_size=int(cfg['profile']['batch_size']),shuffle=False,num_workers=0)
    hs=[];zs=[];yy=[];rr=[];cc=[];gg=[]
    with torch.no_grad():
        for x,y,r,c,gi in loader:
            h,z=enc.encode(x.float().to(dev));hs.append(h.cpu());zs.append(z.cpu());yy+=y.tolist();rr+=r.tolist();cc+=c.tolist();gg+=gi.tolist()
    h=torch.cat(hs).numpy();z=torch.cat(zs).numpy();y=np.asarray(yy,int);rid=np.asarray(rr,int);ci=np.asarray(cc,int);gi=np.asarray(gg,int)
    clipm=metric(y,z.argmax(1),rid)
    full=full_contiguous_contexts(rid,ci,k=k,stride=k)
    full_curve={};sema_curve={};full_first=None;full_final=None
    if full:
        Z=np.stack([z[q] for q in full]);Y=np.asarray([y[q[0]] for q in full]);R=np.asarray([rid[q[0]] for q in full])
        cum=aggregate_prefix(Z,'cumlogit_mean')
        for t in range(k):full_curve[str((t+1)*3)]=metric(Y,cum[:,t].argmax(1),R)
        full_first=full_curve['3'];full_final=full_curve[str(k*3)]
        if sema is not None:
            H=np.stack([h[q] for q in full]);
            with torch.no_grad():S,W,F=sema.forward_encoded(torch.from_numpy(H).float().to(dev),torch.from_numpy(Z).float().to(dev));S=S.cpu().numpy();W=W.cpu().numpy()
            for t in range(k):sema_curve[str((t+1)*3)]=metric(Y,S[:,t].argmax(1),R)
        else:W=None
    max_groups=max_available_recording_groups(rid,ci,max_k=k)
    max30=group_eval_from_scores(z,y,rid,max_groups)
    out={
      'seed':a.seed,'paper_main_streamer':'cumlogit_mean','gate_preselection_if_available':selected,
      'official_3s_encoder':clipm,
      'full30_same_subset':{'n_contexts':len(full),'first3s':full_first,'cummean_30s':full_final,'curve':full_curve,'sema_curve':sema_curve},
      'max_available_up_to_30s_all20recordings':{'n_recordings':len(max_groups),'cummean':max30},
      'encoder_params':count_params(enc),'per3s_encoder_macs':neural_macs(enc),
      'sema_total_params_if_used':count_params(sema) if sema is not None else None,
      'sema_gate_macs_if_used':gate_macs(sema) if sema is not None else None,
      'sema_state_bytes_fp32_if_used':state_bytes(sema) if sema is not None else None,
      'claim_guardrail':'30s and SMHL 3s are different observation durations; compare numerically only, not as same-context SOTA.'
    }
    od=ROOT/cfg['paths']['output_dir']/f'seed{a.seed}';od.mkdir(parents=True,exist_ok=True)
    save_json(out,od/'streaming_official.json')
    np.savez_compressed(od/'official_eval_cache.npz',embedding=h,logits=z,y=y,recording_id=rid,clip_index=ci,global_index=gi)
    print(f'OFFICIAL 3s seed={a.seed} Acc={100*clipm["accuracy"]:.2f}% F1={100*clipm["macro_f1"]:.2f}% RB={100*clipm["recording_balanced_accuracy"]:.2f}%')
    if full:
        print('FAIR SAME-SUBSET CONTEXT CURVE | n_full30=',len(full));print(' sec | CumMean Acc/F1'+(' | SEMA Acc/F1' if sema_curve else ''))
        for sec in sorted(full_curve,key=lambda x:int(x)):
            m=full_curve[sec];s=f'{int(sec):3d}s | {100*m["accuracy"]:6.2f}/{100*m["macro_f1"]:6.2f}'
            if sema_curve:
                q=sema_curve[sec];s+=f' | {100*q["accuracy"]:6.2f}/{100*q["macro_f1"]:6.2f}'
            print(s)
    print('ALL-20 RECORDING FINAL (<=30s max available) CumMean Acc=%.2f F1=%.2f RB=%.2f'%(100*max30['accuracy'],100*max30['macro_f1'],100*max30['recording_balanced_accuracy']))

if __name__=='__main__':main()
