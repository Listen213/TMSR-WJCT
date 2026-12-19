from __future__ import annotations
import json, os, random
from pathlib import Path
import numpy as np, torch, yaml

def load_yaml(path):
    with open(path,'r',encoding='utf-8') as f: return yaml.safe_load(f)

def load_cfg(root):
    cfg=load_yaml(Path(root)/'config.yaml')
    # Runtime-only overrides are intentionally narrow so paper settings remain explicit.
    if os.getenv('PAPER_SUITE_BATCH_SIZE'):
        cfg['profile']['batch_size']=int(os.environ['PAPER_SUITE_BATCH_SIZE'])
    if os.getenv('PAPER_SUITE_NUM_WORKERS'):
        cfg['runtime']['num_workers']=int(os.environ['PAPER_SUITE_NUM_WORKERS'])
    return cfg

def save_json(obj,path):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8') as f: json.dump(obj,f,indent=2,ensure_ascii=False)

def seed_all(seed):
    seed=int(seed); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    try: torch.use_deterministic_algorithms(False)
    except Exception: pass

def choose_device(req='cuda'):
    if str(req).startswith('cuda') and torch.cuda.is_available():
        dev=torch.device(req if ':' in str(req) else 'cuda:0')
        frac=os.getenv('GPU_MEMORY_FRACTION')
        if frac:
            try: torch.cuda.set_per_process_memory_fraction(float(frac),device=dev)
            except Exception as e: print('WARN GPU_MEMORY_FRACTION ignored:',e)
        return dev
    return torch.device('cpu')
