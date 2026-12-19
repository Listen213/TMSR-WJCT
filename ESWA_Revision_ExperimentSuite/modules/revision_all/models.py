from __future__ import annotations
import torch
import torch.nn as nn
from models.tmsr import TMSRNet

def nparams(m):return sum(p.numel() for p in m.parameters())

class PoolTMSR(TMSRNet):
    """Same backbone/dropout/classifier; actual trainable MLP equalizes head size.
    mean: global mean. stats: temporal mean/std then mean over frequency.
    No learnable frequency projection in either control.
    """
    def __init__(self,nc,kind):
        super().__init__(nc);self.kind=kind
        target=nparams(self.moment_project); dim=80 if kind=="mean" else 160
        width=max(1,round((target-80)/(dim+80+1)))
        self.moment_project=nn.Sequential(nn.Linear(dim,width),nn.SiLU(),nn.Linear(width,80),nn.SiLU())
    def embedding_from_features(self,h):
        if self.kind=="mean":v=h.mean(dim=(-2,-1))
        else:v=torch.cat([h.mean(-1),h.std(-1,unbiased=False)],dim=1).mean(-1)
        return self.moment_project(v)

class PrefixGRU(nn.Module):
    """Unidirectional 32-state GRU; logits at every prefix, no future input."""
    def __init__(self,nc,hidden=32):
        super().__init__(); self.gru=nn.GRU(80,hidden,batch_first=True);self.fc=nn.Linear(hidden,nc)
    def forward(self,x):
        h,_=self.gru(x);return self.fc(h)

def build(name,nc):
    if name=="tmsr":return TMSRNet(nc)
    if name in ("mean","stats"):return PoolTMSR(nc,name)
    if name=="uatfsn":
        from .uatfsn_reimpl import UATFSNReimpl
        return UATFSNReimpl(nc,base_tau=32,kernel=3)
    if name=="lhk":
        from .lhknet_reimpl import LHKNetReimpl
        return LHKNetReimpl(nc,stem_channels=32,branch_channels=(52,88,144),expansion=2.,dropout=.2)
    if name in ("crnn","resnet18","efficientnet_b0"):
        from .generic_baselines import CRNN,make_resnet18,make_efficientnet_b0
        return {"crnn":CRNN,"resnet18":make_resnet18,"efficientnet_b0":make_efficientnet_b0}[name](nc)
    raise ValueError(name)
