#!/usr/bin/env python3
from __future__ import annotations
import argparse,sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg,seed_all,choose_device,save_json
from data.cached_benchmark_dataset import BenchmarkDataset,load_manifest
from models.tmsr_net import build_tmsr,build_sema,count_params,count_trainable,neural_macs,gate_macs,state_bytes
from training.sema_trainer import train_sema_gate

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();cfg=load_cfg(ROOT);seed_all(a.seed);dev=choose_device(cfg['runtime']['device']);eps=float(cfg['frontend']['eps']);cache=ROOT/'cache'/'deepship_power_allclips.pt';mf=load_manifest(ROOT/'manifests'/f'seed{a.seed}.json');tr=BenchmarkDataset(cache,mf['train_indices'],eps);pool=BenchmarkDataset(cache,mf['train_indices']+mf['val_indices'],eps);enc=build_tmsr(cfg);ck=torch.load(ROOT/'outputs'/f'seed{a.seed}'/'encoder_wjct'/'model.pth',map_location='cpu',weights_only=False);enc.load_state_dict(ck['state_dict']);sema=build_sema(cfg,enc).freeze_encoder();out=ROOT/'outputs'/f'seed{a.seed}'/'sema';print(f'STAGE B SEMA ABLATION seed={a.seed} totalParams={count_params(sema):,} gateTrainable={count_trainable(sema):,} state={state_bytes(sema)}B');sema,summary=train_sema_gate(sema,tr,pool,dev,cfg,a.seed,out);save_json(summary,out/'summary.json');print('STREAMER PRESELECTION ON HELD TRAINING VESSELS:',summary['selected_streamer'])
if __name__=='__main__':main()
