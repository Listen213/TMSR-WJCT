"""Latency on the machine that actually runs this program; no simulated embedded timings."""
from __future__ import annotations
import argparse,platform,sys,subprocess,time,os,json
from pathlib import Path
import numpy as np
import torch
from .models import build,nparams
from .protocol import save_csv
from modules.r1_m1.core import save_json

def bench(out,devices,role,threads=(1,4),warmup=30,repeats=160):
    out=Path(out);rows=[];errors=[];meta={"platform":platform.platform(),"machine":platform.machine(),"processor":platform.processor(),
        "python":sys.version,"torch":torch.__version__,"role_user_supplied":role,"cuda":torch.version.cuda,"batch":1,"input_shape":[1,1,128,47],
        "measurement":"encoder forward, synthetic input, no feature extraction, no host/device transfer, FP32, inference_mode; random initialized architecture"}
    try:
        cmd=["sysctl","-n","machdep.cpu.brand_string"] if sys.platform=="darwin" else ["lscpu"]
        meta["cpu_description"]=subprocess.check_output(cmd,text=True,timeout=5).strip()
    except Exception:pass
    if torch.cuda.is_available():meta["gpu"]=torch.cuda.get_device_name(0)
    save_json(out/"device.json",meta)
    for d in devices:
        if d=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable")
        if d=="mps" and not torch.backends.mps.is_available():raise RuntimeError("MPS requested but unavailable")
        dev=torch.device(d)
        def sync():
            if d=="cuda":torch.cuda.synchronize()
            if d=="mps":torch.mps.synchronize()
        for nt in (threads if d=="cpu" else (threads[-1],)):
            torch.set_num_threads(int(nt));torch.manual_seed(48)
            for name in ("tmsr","uatfsn","crnn","lhk","resnet18","efficientnet_b0"):
                try:
                    model=build(name,5).eval().to(dev);x=torch.randn(1,1,128,47,device=dev)
                    with torch.inference_mode():
                        for _ in range(warmup):model(x)
                        sync();samples=[]
                        for _ in range(repeats):
                            sync();t=time.perf_counter_ns();model(x);sync();samples.append((time.perf_counter_ns()-t)/1e6)
                    rows.append({"device":d,"device_role":role,"threads":nt,"model":name,"parameters":nparams(model),"warmup":warmup,
                        "repeats":repeats,"mean_ms":float(np.mean(samples)),"median_ms":float(np.median(samples)),"p95_ms":float(np.percentile(samples,95)),"std_ms":float(np.std(samples,ddof=1))})
                    print("[LATENCY]",rows[-1],flush=True);del model,x
                except Exception as e:
                    errors.append({"device":d,"threads":nt,"model":name,"error":str(e)})
                    print("LATENCY FAILED",errors[-1],flush=True)
    if rows:save_csv(out/"latency.csv",rows)
    if errors:
        save_json(out/"errors.json",errors);raise RuntimeError("Some latency tests failed; see errors.json")
    save_json(out/"complete.json",{"n_rows":len(rows),"device_role":role})

def main():
    p=argparse.ArgumentParser();p.add_argument("--devices",nargs="+",choices=["cpu","cuda","mps"],default=["cpu"]);p.add_argument("--role",default="local_unspecified");p.add_argument("--out",default="reports/revision_low_power");p.add_argument("--threads",nargs="+",type=int,default=[1,4]);p.add_argument("--warmup",type=int,default=30);p.add_argument("--repeats",type=int,default=160);a=p.parse_args()
    if min(a.threads)<1 or a.warmup<1 or a.repeats<2:p.error("positive counts required")
    bench(a.out,a.devices,a.role,tuple(a.threads),a.warmup,a.repeats)
if __name__=="__main__":main()
