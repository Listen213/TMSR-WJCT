#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,sys,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg,seed_all,choose_device,save_json
from data.cached_benchmark_dataset import BenchmarkDataset
from models.tmsr_net import build_tmsr,count_params,neural_macs
from training.wjct_trainer import train_wjct,evaluate_full
from training.cbjs_trainer import make_loader

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);a=ap.parse_args();cfg=load_cfg(ROOT);seed_all(a.seed);dev=choose_device(cfg['runtime']['device']);mf=json.loads((ROOT/'manifests'/f'segment_random_seed{a.seed}.json').read_text());cache=ROOT/'cache'/'official_power_allclips.pt';eps=float(cfg['frontend']['eps']);tr=BenchmarkDataset(cache,mf['train_indices'],eps);va=BenchmarkDataset(cache,mf['val_indices'],eps);te=BenchmarkDataset(cache,mf['test_indices'],eps);out=ROOT/'outputs'/'segment_random'/f'seed{a.seed}';out.mkdir(parents=True,exist_ok=True);model=build_tmsr(cfg)
 if (out/'model.pth').exists():model.load_state_dict(torch.load(out/'model.pth',map_location='cpu',weights_only=False)['state_dict'])
 else:model,b=train_wjct(model,tr,va,dev,cfg['profile'],cfg['cbjs'],cfg['wjct'],a.seed,out,tag=f'segment_random_{a.seed}');torch.save({'state_dict':model.state_dict(),'seed':a.seed,'protocol':'segment_random'},out/'model.pth')
 model=model.to(dev).eval();loader=make_loader(te,int(cfg['profile']['batch_size']),False,a.seed,0,dev);m=evaluate_full(model,loader,dev);save_json({'seed':a.seed,'protocol':'segment_random','metrics':m,'recording_overlap':mf['recording_overlap'],'params':count_params(model),'macs':neural_macs(model)},out/'eval.json');print('SEGMENT RANDOM TEST seed=%d Acc=%.2f F1=%.2f RB=%.2f'%(a.seed,100*m['accuracy'],100*m['macro_f1'],100*m['recording_balanced_accuracy']))
if __name__=='__main__':main()
