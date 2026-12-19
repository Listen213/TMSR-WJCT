#!/usr/bin/env python3
from __future__ import annotations
import sys,time,statistics
from pathlib import Path
import torch,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg,host_info,state_dict_mb
from models import build_model

def latency(model,x,warmup,repeats,device):
    model=model.to(device).eval();x=x.to(device)
    with torch.inference_mode():
        for _ in range(warmup):model(x)
        if device.type=='cuda':torch.cuda.synchronize()
        vals=[]
        for _ in range(repeats):
            if device.type=='cuda':torch.cuda.synchronize()
            t=time.perf_counter();model(x)
            if device.type=='cuda':torch.cuda.synchronize()
            vals.append((time.perf_counter()-t)*1000)
    return {'mean_ms':statistics.mean(vals),'median_ms':statistics.median(vals),'p95_ms':sorted(vals)[max(0,int(.95*len(vals))-1)]}

def macs(model,x):
    try:
        from thop import profile
        mac,_=profile(model,inputs=(x,),verbose=False);return float(mac)
    except Exception as e:
        print('THOP failed',e);return float('nan')

def main():
    cfg=load_cfg();info=host_info();(ROOT/'reports').mkdir(exist_ok=True);import json;(ROOT/'reports'/'hardware_info.json').write_text(json.dumps(info,indent=2),encoding='utf-8');print(info)
    shape=tuple(cfg['benchmark']['input_shape']);rows=[]
    for name in cfg['benchmark']['models']:
        nc=5;m=build_model(name,nc,cfg).eval();x=torch.randn(*shape);p=sum(q.numel() for q in m.parameters());row={'model':name,'params':p,'state_dict_mb':state_dict_mb(m),'macs_m':macs(m,x)/1e6,**info}
        for th in cfg['benchmark']['cpu_threads']:
            torch.set_num_threads(int(th));r=latency(m,x,int(cfg['benchmark']['warmup']),int(cfg['benchmark']['repeats_cpu']),torch.device('cpu'));row[f'cpu{th}_mean_ms']=r['mean_ms'];row[f'cpu{th}_median_ms']=r['median_ms'];row[f'cpu{th}_p95_ms']=r['p95_ms']
        if torch.cuda.is_available():
            dev=torch.device('cuda:0');torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats(dev)
            r=latency(m,x,int(cfg['benchmark']['warmup']),int(cfg['benchmark']['repeats_gpu']),dev);row['gpu_mean_ms']=r['mean_ms'];row['gpu_median_ms']=r['median_ms'];row['gpu_p95_ms']=r['p95_ms'];row['gpu_peak_alloc_mb']=torch.cuda.max_memory_allocated(dev)/(1024**2);torch.cuda.empty_cache()
        rows.append(row);print(row)
    pd.DataFrame(rows).to_csv(ROOT/'paper_tables'/'table_hardware_benchmark.csv',index=False)
if __name__=='__main__':main()
