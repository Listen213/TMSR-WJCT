from __future__ import annotations
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride=(1,1)):
        super().__init__()
        self.conv1=nn.Conv2d(cin,cout,3,stride=stride,padding=1,bias=False)
        self.bn1=nn.BatchNorm2d(cout); self.act=nn.SiLU(inplace=True)
        self.conv2=nn.Conv2d(cout,cout,3,padding=1,bias=False); self.bn2=nn.BatchNorm2d(cout)
        self.skip=nn.Identity() if (cin==cout and tuple(stride)==(1,1)) else nn.Sequential(
            nn.Conv2d(cin,cout,1,stride=stride,bias=False),nn.BatchNorm2d(cout))
    def forward(self,x):
        y=self.act(self.bn1(self.conv1(x))); y=self.bn2(self.conv2(y)); return self.act(y+self.skip(x))

class TMSRNet(nn.Module):
    """Exact mean+std TMSR architecture used by the three frozen source projects."""
    def __init__(self,num_classes,channels=(20,32,48,80),dropout=0.2,moment_kernel=5,use_std=True):
        super().__init__(); c1,c2,c3,c4=map(int,channels); self.use_std=bool(use_std); self.embedding_dim=c4
        self.stem=nn.Sequential(nn.Conv2d(1,c1,3,stride=(2,2),padding=1,bias=False),nn.BatchNorm2d(c1),nn.SiLU(inplace=True))
        self.stage1=nn.Sequential(ResidualBlock(c1,c1),ResidualBlock(c1,c1))
        self.stage2=ResidualBlock(c1,c2,stride=(2,1)); self.stage3=ResidualBlock(c2,c3,stride=(2,2)); self.stage4=ResidualBlock(c3,c4,stride=(2,1))
        k=int(moment_kernel)
        self.moment_project=nn.Sequential(nn.Conv1d(2*c4,c4,1,bias=False),nn.BatchNorm1d(c4),nn.SiLU(inplace=True),
                                          nn.Conv1d(c4,c4,k,padding=k//2,groups=c4,bias=False),nn.BatchNorm1d(c4),nn.SiLU(inplace=True))
        self.dropout=nn.Dropout(float(dropout)); self.classifier=nn.Linear(c4,int(num_classes))
    def forward_features(self,x):
        x=self.stem(x);x=self.stage1(x);x=self.stage2(x);x=self.stage3(x);x=self.stage4(x);return x
    def moment_tensor(self,x):
        m=x.mean(dim=-1);s=x.std(dim=-1,unbiased=False) if self.use_std else torch.zeros_like(m);return torch.cat([m,s],dim=1)
    def embedding_from_features(self,feat): return self.moment_project(self.moment_tensor(feat)).mean(dim=-1)
    def logits_from_embedding(self,h): return self.classifier(self.dropout(h))
    def logits_from_features(self,feat): return self.logits_from_embedding(self.embedding_from_features(feat))
    def encode(self,x):
        h=self.embedding_from_features(self.forward_features(x)); return h,self.logits_from_embedding(h)
    @staticmethod
    def _bounds(T,quarters=4): return [round(i*T/int(quarters)) for i in range(int(quarters)+1)]
    @staticmethod
    def leave_quarters_out(feat,drop_quarters,quarters=4):
        T=feat.shape[-1]; qs=sorted(set(int(q) for q in drop_quarters)); Q=int(quarters)
        if not qs or any(q<0 or q>=Q for q in qs): raise ValueError((qs,Q))
        b=TMSRNet._bounds(T,Q); keep=[]
        for q in range(Q):
            if q not in qs and b[q+1]>b[q]: keep.append(feat[...,b[q]:b[q+1]])
        if not keep: raise RuntimeError('cannot remove all temporal quarters')
        out=torch.cat(keep,dim=-1)
        if out.shape[-1]<2: raise RuntimeError('jackknife view too short')
        return out
    @staticmethod
    def leave_quarter_out(feat,quarter,quarters=4):
        return TMSRNet.leave_quarters_out(feat,[quarter],quarters)
    def forward(self,x): return self.logits_from_features(self.forward_features(x))
