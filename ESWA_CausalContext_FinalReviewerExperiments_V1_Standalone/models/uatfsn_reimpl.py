"""Paper-guided UATFSN reimplementation for strict same-protocol comparison.

This is not claimed to be the authors' official code. It implements the publicly
specified design principles: channel shuffle, parallel frequency/time anisotropic
paths, depthwise processing, adaptive residual normalization, nine TFSC blocks in
four stages, and a 1x1 classification projection. The manuscript should call this
"UATFSN (our reimplementation)".
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


def channel_shuffle(x, groups=2):
    b,c,h,w=x.shape
    if c%groups: return x
    x=x.reshape(b,groups,c//groups,h,w).transpose(1,2).contiguous()
    return x.reshape(b,c,h,w)

class AdaptiveResidualNorm(nn.Module):
    def __init__(self,c):
        super().__init__(); self.bn=nn.BatchNorm2d(c); self.logit_alpha=nn.Parameter(torch.tensor(0.0))
    def forward(self,x):
        a=torch.sigmoid(self.logit_alpha); return a*self.bn(x)+(1.0-a)*x

class TFSC(nn.Module):
    def __init__(self,cin,cout,k=3):
        super().__init__(); assert cin%2==0
        half=cin//2; pad=k//2
        self.freq=nn.Sequential(nn.Conv2d(half,half,(k,1),padding=(pad,0),groups=half,bias=False),nn.BatchNorm2d(half),nn.SiLU(inplace=True))
        self.time=nn.Sequential(nn.Conv2d(half,half,(1,k),padding=(0,pad),groups=half,bias=False),nn.BatchNorm2d(half),nn.SiLU(inplace=True))
        self.mix=nn.Sequential(nn.Conv2d(cin,cout,1,bias=False),nn.BatchNorm2d(cout),nn.SiLU(inplace=True))
        self.arn=AdaptiveResidualNorm(cout)
        self.skip=nn.Identity() if cin==cout else nn.Sequential(nn.Conv2d(cin,cout,1,bias=False),nn.BatchNorm2d(cout))
    def forward(self,x):
        s=self.skip(x); q=channel_shuffle(x,2); a,b=q.chunk(2,dim=1); y=self.mix(torch.cat([self.freq(a),self.time(b)],1)); return F.silu(self.arn(y)+s)

class UATFSNReimpl(nn.Module):
    def __init__(self,num_classes=5,base_tau=24,kernel=3):
        super().__init__(); t=int(base_tau); c0=max(4,t//2); c1=2*t
        self.stem1=nn.Sequential(nn.Conv2d(1,c0,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(c0),nn.SiLU(inplace=True))
        self.stem2=nn.Sequential(nn.Conv2d(c0,c1,3,stride=2,padding=1,groups=c0,bias=False),nn.BatchNorm2d(c1),nn.SiLU(inplace=True))
        # Nine TFSC modules over four processing stages. The public paper specifies
        # channel progression but not an official released layer list; we use 2/2/2/3.
        chans=[c1,t,int(round(1.5*t)),2*t,int(round(2.5*t))]
        reps=[2,2,2,3]; blocks=[]; cin=chans[0]
        for si,(cout,n) in enumerate(zip(chans[1:],reps)):
            if si in (1,2): blocks.append(nn.MaxPool2d(2))
            for j in range(n):
                blocks.append(TFSC(cin,cout,kernel)); cin=cout
        self.body=nn.Sequential(*blocks)
        self.head=nn.Conv2d(cin,num_classes,1,bias=True)
    def forward(self,x):
        x=self.stem2(self.stem1(x)); x=self.body(x); return self.head(x).mean(dim=(-2,-1))
