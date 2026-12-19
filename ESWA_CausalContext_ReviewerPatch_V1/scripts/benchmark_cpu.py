#!/usr/bin/env python3
from pathlib import Path
import sys,time,platform,numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg
from models.baselines import build_model,count_params,state_size_mb,approximate_macs

def main():
    cfg=load_cfg();b=cfg['cpu_benchmark'];shape=tuple(b['input_shape']);rows=[]
    for th in b['threads']:
        torch.set_num_threads(int(th))
        for name in b['models']:
            m=build_model(name,int(cfg['model']['num_classes'])).cpu().eval();x=torch.randn(*shape); 
            with torch.inference_mode():
                for _ in range(int(b['warmup'])):m(x)
                ts=[]
                for _ in range(int(b['repeats'])):
                    t=time.perf_counter();m(x);ts.append((time.perf_counter()-t)*1000)
            rows.append({'model':name,'cpu_threads':int(th),'latency_ms_mean':float(np.mean(ts)),'latency_ms_p50':float(np.median(ts)),'latency_ms_p95':float(np.quantile(ts,.95)),'params':count_params(m),'macs_m':approximate_macs(m,shape)/1e6,'fp32_param_mb':count_params(m)*4/1024**2,'state_dict_mb':state_size_mb(m),'cpu':platform.processor() or platform.machine(),'torch':torch.__version__})
            print(rows[-1])
    pd.DataFrame(rows).to_csv(ROOT/'paper_tables'/'table_cpu_latency.csv',index=False)
if __name__=='__main__':main()
