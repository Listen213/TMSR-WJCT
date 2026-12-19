from __future__ import annotations
import io
import torch
import torch.nn as nn
from torchvision.models import resnet18, efficientnet_b0
from .tmsr import TMSRNet

class CRNN(nn.Module):
    def __init__(self,num_classes=5,hidden=128):
        super().__init__()
        self.cnn=nn.Sequential(
            nn.Conv2d(1,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True),nn.MaxPool2d((2,2)),
            nn.Conv2d(32,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True),nn.MaxPool2d((2,2)),
            nn.Conv2d(64,128,3,padding=1,bias=False),nn.BatchNorm2d(128),nn.ReLU(inplace=True),nn.MaxPool2d((2,1)),
        )
        self.gru=nn.GRU(128,hidden,num_layers=1,batch_first=True,bidirectional=True)
        self.dropout=nn.Dropout(0.2); self.fc=nn.Linear(2*hidden,int(num_classes))
    def forward(self,x):
        x=self.cnn(x).mean(dim=2).transpose(1,2); y,_=self.gru(x); return self.fc(self.dropout(y.mean(dim=1)))

def build_model(name,num_classes=5):
    n=str(name).lower()
    if n=='tmsr': return TMSRNet(num_classes=num_classes)
    if n=='crnn': return CRNN(num_classes=num_classes)
    if n=='resnet18':
        m=resnet18(weights=None); m.conv1=nn.Conv2d(1,64,7,stride=2,padding=3,bias=False); m.fc=nn.Linear(m.fc.in_features,num_classes); return m
    if n=='efficientnet_b0':
        m=efficientnet_b0(weights=None); c=m.features[0][0]
        m.features[0][0]=nn.Conv2d(1,c.out_channels,c.kernel_size,c.stride,c.padding,dilation=c.dilation,groups=c.groups,bias=False)
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,num_classes); return m
    raise ValueError(name)

def count_params(model): return int(sum(p.numel() for p in model.parameters()))

def state_size_mb(model):
    b=io.BytesIO(); torch.save(model.state_dict(),b); return len(b.getvalue())/(1024**2)

def approximate_macs(model,input_shape=(1,1,128,47)):
    total=0; hooks=[]
    def hook(m,inp,out):
        nonlocal total
        if isinstance(m,nn.Conv2d):
            _,co,h,w=out.shape; kh,kw=m.kernel_size; total+=co*h*w*(m.in_channels//m.groups)*kh*kw
        elif isinstance(m,nn.Conv1d):
            _,co,l=out.shape; k=m.kernel_size[0]; total+=co*l*(m.in_channels//m.groups)*k
        elif isinstance(m,nn.Linear): total+=m.in_features*m.out_features
        elif isinstance(m,nn.GRU):
            x=inp[0]; _,T,D=x.shape; H=m.hidden_size; dirs=2 if m.bidirectional else 1; layer_in=D
            for _ in range(m.num_layers):
                total+=T*dirs*3*(layer_in*H+H*H); layer_in=H*dirs
    for mod in model.modules():
        if isinstance(mod,(nn.Conv2d,nn.Conv1d,nn.Linear,nn.GRU)): hooks.append(mod.register_forward_hook(hook))
    was=model.training; model.eval(); dev=next(model.parameters()).device
    with torch.no_grad(): model(torch.zeros(*input_shape,device=dev))
    if was:model.train()
    for h in hooks:h.remove()
    return int(total)
