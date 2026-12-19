#!/usr/bin/env python3
from __future__ import annotations
import argparse,sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg,seed_all,choose_device,save_json
from data.cached_benchmark_dataset import BenchmarkDataset,load_manifest,log1p_z
from models.tmsr_net import build_tmsr,count_params,neural_macs
from training.wjct_trainer import train_wjct

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();cfg=load_cfg(ROOT);seed_all(a.seed);dev=choose_device(cfg['runtime']['device']);eps=float(cfg['frontend']['eps']);cache=ROOT/cfg['paths']['cache_dir']/'official_power_allclips.pt';mf=load_manifest(ROOT/cfg['paths']['manifest_dir']/f'seed{a.seed}.json');tr=BenchmarkDataset(cache,mf['train_indices'],eps);va=BenchmarkDataset(cache,mf['val_indices'],eps);model=build_tmsr(cfg);params=count_params(model);macs=neural_macs(model);probe=log1p_z(tr.x[:min(32,len(tr))],eps);print(f'STAGE A WJCT ENCODER seed={a.seed} params={params:,} per3sMACs={macs/1e6:.3f}M input mean/std={float(probe.mean()):.4f}/{float(probe.std()):.4f}');print('Reason: WJCT is reused because it produced the strongest observed 30s anchor (73.61%) in prior one-shot experiments.');out=ROOT/cfg['paths']['output_dir']/f'seed{a.seed}'/'encoder_wjct';model,best=train_wjct(model,tr,va,dev,cfg['profile'],cfg['cbjs'],cfg['wjct'],a.seed,out,tag='encoder_wjct');torch.save({'state_dict':model.state_dict(),'seed':a.seed,'variant':'encoder_wjct'},out/'model.pth');save_json({'seed':a.seed,'params':params,'per3s_macs':macs,'best_epoch':best['epoch'],'val':best['val']},out/'summary.json')
if __name__=='__main__':main()
