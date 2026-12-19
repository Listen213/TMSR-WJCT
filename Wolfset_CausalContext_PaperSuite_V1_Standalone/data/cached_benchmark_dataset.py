from __future__ import annotations
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset

def log1p_z(x: torch.Tensor, eps: float=1e-6) -> torch.Tensor:
    x=x.float()
    if not torch.isfinite(x).all():
        raise RuntimeError(f'NONFINITE CACHE INPUT: {int((~torch.isfinite(x)).sum().item())} values')
    q=torch.log1p(torch.clamp(x,min=0.0))
    mu=q.mean(dim=(-2,-1),keepdim=True);sd=q.std(dim=(-2,-1),keepdim=True,unbiased=False)
    z=(q-mu)/(sd+float(eps))
    if not torch.isfinite(z).all():
        raise RuntimeError(f'NONFINITE FRONTEND OUTPUT: {int((~torch.isfinite(z)).sum().item())} values')
    return z

class BenchmarkDataset(Dataset):
    def __init__(self,cache_path,indices,eps=1e-6):
        obj=torch.load(cache_path,map_location='cpu',weights_only=False);idx=torch.as_tensor(indices,dtype=torch.long)
        self.x=obj['x'][idx];self.y=obj['y'][idx].long();self.recording_id=obj['recording_id'][idx].long();self.group_id=obj.get('group_id',obj['vessel_id'])[idx].long();self.vessel_id=self.group_id;self.group_kind=str(obj.get('group_kind','recording'));self.clip_index=obj['clip_index'][idx].long();self.global_index=idx
        self.files=[obj['files'][int(i)] for i in idx.tolist()];self.eps=float(eps)
    def __len__(self):return len(self.y)
    def __getitem__(self,i):
        x=log1p_z(self.x[i].unsqueeze(0),self.eps).squeeze(0);return x,self.y[i],self.recording_id[i],self.clip_index[i],self.global_index[i]

def load_manifest(path):return json.loads(Path(path).read_text(encoding='utf-8'))
