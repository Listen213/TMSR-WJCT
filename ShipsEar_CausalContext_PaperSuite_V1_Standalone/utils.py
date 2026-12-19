from __future__ import annotations
import json, random
from pathlib import Path
import numpy as np, torch, yaml

def load_yaml(path):
    with open(path,'r',encoding='utf-8') as f: return yaml.safe_load(f)

def load_cfg(root): return load_yaml(Path(root)/'config.yaml')

def profile_cfg(cfg): return cfg['profile']

def save_json(obj,path):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8') as f: json.dump(obj,f,indent=2,ensure_ascii=False)

def seed_all(seed):
    seed=int(seed); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    try: torch.use_deterministic_algorithms(False)
    except Exception: pass

def choose_device(req='cuda'):
    if str(req).startswith('cuda') and torch.cuda.is_available(): return torch.device(req if ':' in str(req) else 'cuda')
    return torch.device('cpu')
