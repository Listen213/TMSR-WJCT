"""Paper-guided LHK-Net reimplementation for common-front-end comparison.

The open paper specifies the heterogeneous 7x7/5x5/3x3 branches, residual
Depthwise-Separable Convolution, Time-Frequency Attention, ASKF channel-wise
fusion, auxiliary branch supervision, diversity regularization, and progressive
loss schedule. Exact authors' source code was not assumed. Report as
"LHK-Net (our reimplementation)" rather than the original-paper number.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResDSConv(nn.Module):
    def __init__(self,cin,cout,k=3,stride=1,expansion=2.0):
        super().__init__(); mid=max(cin,int(round(cin*expansion)))
        self.pw1=nn.Sequential(nn.Conv2d(cin,mid,1,bias=False),nn.BatchNorm2d(mid),nn.SiLU(inplace=True))
        self.dw=nn.Sequential(nn.Conv2d(mid,mid,k,stride=stride,padding=k//2,groups=mid,bias=False),nn.BatchNorm2d(mid),nn.SiLU(inplace=True))
        self.pw2=nn.Sequential(nn.Conv2d(mid,cout,1,bias=False),nn.BatchNorm2d(cout))
        self.skip=nn.Identity() if cin==cout and stride==1 else nn.Sequential(nn.Conv2d(cin,cout,1,stride=stride,bias=False),nn.BatchNorm2d(cout))
    def forward(self,x): return F.silu(self.pw2(self.dw(self.pw1(x)))+self.skip(x))

class TFA(nn.Module):
    def __init__(self,c,reduction=8):
        super().__init__(); h=max(8,c//reduction)
        self.channel=nn.Sequential(nn.Conv2d(c,h,1,bias=False),nn.SiLU(inplace=True),nn.Conv2d(h,c,1,bias=True))
        self.freq=nn.Conv2d(c,1,1,bias=True); self.time=nn.Conv2d(c,1,1,bias=True)
        self.fuse=nn.Sequential(nn.Conv2d(2*c,c,1,bias=False),nn.BatchNorm2d(c),nn.SiLU(inplace=True))
    def forward(self,x):
        desc=F.adaptive_avg_pool2d(x,1)+F.adaptive_max_pool2d(x,1); xc=x*torch.sigmoid(self.channel(desc))
        # Frequency attention retains H; time attention retains W.
        wf=torch.sigmoid(self.freq(xc.mean(dim=3,keepdim=True)))
        wt=torch.sigmoid(self.time(xc.mean(dim=2,keepdim=True)))
        return self.fuse(torch.cat([xc*wf,xc*wt],dim=1))

class Branch(nn.Module):
    def __init__(self,cin,channels,k,expansion):
        super().__init__(); layers=[]; cur=cin
        for i,c in enumerate(channels):
            layers.append(ResDSConv(cur,c,k=k,stride=2 if i>0 else 1,expansion=expansion));
            if i>0: layers.append(ResDSConv(c,c,k=k,stride=1,expansion=expansion))
            cur=c
        self.body=nn.Sequential(*layers); self.tfa=TFA(cur); self.out_channels=cur
    def forward(self,x): return self.tfa(self.body(x))

class ASKF(nn.Module):
    def __init__(self,c,reduction=8):
        super().__init__(); h=max(16,c//reduction)
        self.fc1=nn.Linear(c,h); self.fc2=nn.Linear(h,3*c); self.c=c
    def forward(self,features):
        u=features[0]+features[1]+features[2]; d=u.mean(dim=(-2,-1)); a=self.fc2(F.silu(self.fc1(d))).reshape(-1,3,self.c)
        a=torch.softmax(a,dim=1)
        out=sum(features[i]*a[:,i,:,None,None] for i in range(3))
        return out,a

class LHKNetReimpl(nn.Module):
    def __init__(self,num_classes=5,stem_channels=32,branch_channels=(48,80,128),expansion=2.0,dropout=0.2):
        super().__init__(); s=int(stem_channels)
        self.stem=nn.Sequential(nn.Conv2d(1,s,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(s),nn.SiLU(inplace=True))
        ks=(7,5,3); self.branches=nn.ModuleList([Branch(s,tuple(map(int,branch_channels)),k,float(expansion)) for k in ks])
        c=int(branch_channels[-1]); self.askf=ASKF(c); self.drop=nn.Dropout(float(dropout)); self.classifier=nn.Linear(c,num_classes)
        self.branch_heads=nn.ModuleList([nn.Linear(c,num_classes) for _ in range(3)])
    def forward_features(self,x):
        x=self.stem(x); fs=[b(x) for b in self.branches]; fused,w=self.askf(fs); return fs,fused,w
    def forward_with_aux(self,x):
        fs,fused,w=self.forward_features(x); z=self.classifier(self.drop(fused.mean(dim=(-2,-1))))
        aux=[h(f.mean(dim=(-2,-1))) for h,f in zip(self.branch_heads,fs)]
        return z,aux,fs,w
    def forward(self,x): return self.forward_with_aux(x)[0]

def lhk_loss(model,x,y,alpha=1.0,beta=0.1,phase='joint'):
    z,aux,fs,_=model.forward_with_aux(x); main=F.cross_entropy(z,y)
    if phase=='main': return main,{'main':float(main.detach()),'aux':0.0,'div':0.0}
    aux_loss=sum(F.cross_entropy(a,y) for a in aux)/3.0
    emb=[F.normalize(f.mean(dim=(-2,-1)),dim=1) for f in fs]
    div=( (emb[0]*emb[1]).sum(1).abs().mean() + (emb[0]*emb[2]).sum(1).abs().mean() + (emb[1]*emb[2]).sum(1).abs().mean() )/3.0
    loss=main+float(alpha)*aux_loss+float(beta)*div
    return loss,{'main':float(main.detach()),'aux':float(aux_loss.detach()),'div':float(div.detach())}
