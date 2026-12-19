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
 ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();cfg=load_cfg(ROOT);seed_all(a.seed);dev=choose_device(cfg['runtime']['device']);eps=float(cfg['frontend']['eps']);cache=ROOT/cfg['paths']['cache_dir']/'official_power_allclips.pt';mf=load_manifest(ROOT/cfg['paths']['manifest_dir']/f'seed{a.seed}.json');tr=BenchmarkDataset(cache,mf['train_indices'],eps);pool=BenchmarkDataset(cache,mf['train_indices']+mf['val_indices'],eps);enc=build_tmsr(cfg);ck=torch.load(ROOT/cfg['paths']['output_dir']/f'seed{a.seed}'/'encoder_wjct'/'model.pth',map_location='cpu',weights_only=False);enc.load_state_dict(ck['state_dict']);sema=build_sema(cfg,enc).freeze_encoder();total=count_params(sema);trainable=count_trainable(sema);per3=neural_macs(enc)+gate_macs(sema)
 if total>int(cfg['model']['max_total_params']):raise RuntimeError('total parameter budget exceeded')
 print(f'STAGE B SEMA GATE seed={a.seed} totalParams={total:,} gateTrainable={trainable:,} per3sUpdateMACs≈{per3/1e6:.3f}M state={state_bytes(sema)} bytes(fp32)');print('Gate is scalar, positive and bounded; encoder is frozen. 3s prediction is mathematically unchanged because a single weight cancels.');out=ROOT/cfg['paths']['output_dir']/f'seed{a.seed}'/'sema';sema,info=train_sema_gate(sema,tr,pool,dev,cfg,a.seed,out);save_json({'seed':a.seed,'total_params':total,'gate_trainable_params':trainable,'per3s_update_macs':per3,'state_bytes_fp32':state_bytes(sema),**info},out/'summary.json');print('STREAMER PRESELECTION ON RECORDING-HELD GATE VALIDATION:',info['selected_streamer'])
if __name__=='__main__':main()
