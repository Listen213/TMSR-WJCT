from __future__ import annotations
import torch
import torch.nn as nn
from torchvision.models import resnet18, mobilenet_v3_small, efficientnet_b0
from .tmsr import TMSRNet

class CRNN(nn.Module):
    """Conventional 2-D CNN + bidirectional GRU acoustic baseline."""
    def __init__(self,num_classes:int,hidden:int=128):
        super().__init__()
        self.cnn=nn.Sequential(
            nn.Conv2d(1,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True),nn.MaxPool2d((2,2)),
            nn.Conv2d(32,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True),nn.MaxPool2d((2,2)),
            nn.Conv2d(64,128,3,padding=1,bias=False),nn.BatchNorm2d(128),nn.ReLU(inplace=True),nn.MaxPool2d((2,1)),
        )
        self.gru=nn.GRU(128,hidden,num_layers=1,batch_first=True,bidirectional=True)
        self.dropout=nn.Dropout(0.2);self.fc=nn.Linear(2*hidden,int(num_classes))
    def forward(self,x):
        x=self.cnn(x).mean(dim=2).transpose(1,2)  # B,T,C
        y,_=self.gru(x); return self.fc(self.dropout(y.mean(dim=1)))

def build_model(name:str,num_classes:int,pretrained:bool=False):
    if pretrained:
        raise ValueError('This suite intentionally forbids pretrained weights for protocol fairness.')
    n=name.lower()
    if n=='resnet18':
        m=resnet18(weights=None); m.conv1=nn.Conv2d(1,64,7,stride=2,padding=3,bias=False); m.fc=nn.Linear(m.fc.in_features,num_classes); return m
    if n=='mobilenet_v3_small':
        m=mobilenet_v3_small(weights=None)
        c=m.features[0][0];m.features[0][0]=nn.Conv2d(1,c.out_channels,c.kernel_size,c.stride,c.padding,dilation=c.dilation,groups=c.groups,bias=False)
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,num_classes);return m
    if n=='efficientnet_b0':
        m=efficientnet_b0(weights=None)
        c=m.features[0][0];m.features[0][0]=nn.Conv2d(1,c.out_channels,c.kernel_size,c.stride,c.padding,dilation=c.dilation,groups=c.groups,bias=False)
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,num_classes);return m
    if n=='crnn': return CRNN(num_classes)
    if n=='tmsr_ce': return TMSRNet(num_classes=num_classes)
    raise ValueError(f'unknown model: {name}')

def count_params(model): return int(sum(p.numel() for p in model.parameters()))

@torch.no_grad()
def approximate_macs(model,input_shape=(1,1,128,47)):
    """Approximate multiply-accumulate count for one 3-s input; consistent across compared models."""
    total=0; hooks=[]
    def hook(m,inp,out):
        nonlocal total
        if isinstance(m,nn.Conv2d):
            b,co,h,w=out.shape;kh,kw=m.kernel_size;total += co*h*w*(m.in_channels//m.groups)*kh*kw
        elif isinstance(m,nn.Conv1d):
            b,co,l=out.shape;k=m.kernel_size[0];total += co*l*(m.in_channels//m.groups)*k
        elif isinstance(m,nn.Linear): total += m.in_features*m.out_features
        elif isinstance(m,nn.GRU):
            x=inp[0]; B,T,D=x.shape; H=m.hidden_size; dirs=2 if m.bidirectional else 1
            # 3 gates: input projection + recurrent projection, per time step/direction/layer.
            layer_in=D
            for _ in range(m.num_layers):
                total += T*dirs*3*(layer_in*H + H*H)
                layer_in=H*dirs
    for mod in model.modules():
        if isinstance(mod,(nn.Conv2d,nn.Conv1d,nn.Linear,nn.GRU)): hooks.append(mod.register_forward_hook(hook))
    was=model.training; model.eval(); dev=next(model.parameters()).device
    model(torch.zeros(*input_shape,device=dev))
    if was:model.train()
    for h in hooks:h.remove()
    return int(total)
