from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    expansion=1
    def __init__(self,in_ch,out_ch,stride=1):
        super().__init__()
        self.conv1=nn.Conv2d(in_ch,out_ch,3,stride=stride,padding=1,bias=False)
        self.bn1=nn.BatchNorm2d(out_ch)
        self.conv2=nn.Conv2d(out_ch,out_ch,3,padding=1,bias=False)
        self.bn2=nn.BatchNorm2d(out_ch)
        if stride!=1 or in_ch!=out_ch:
            self.shortcut=nn.Sequential(nn.Conv2d(in_ch,out_ch,1,stride=stride,bias=False),nn.BatchNorm2d(out_ch))
        else: self.shortcut=nn.Identity()
    def forward(self,x):
        y=F.relu(self.bn1(self.conv1(x)),inplace=True); y=self.bn2(self.conv2(y)); y=y+self.shortcut(x); return F.relu(y,inplace=True)

class ResNet18(nn.Module):
    """1-channel five-class ResNet18 matching the released SMHL backbone parameterization."""
    def __init__(self,num_classes=5):
        super().__init__(); self.in_ch=64
        self.conv1=nn.Conv2d(1,64,7,stride=2,padding=3,bias=False); self.bn1=nn.BatchNorm2d(64); self.maxpool=nn.MaxPool2d(3,2,1)
        self.layer1=self._make(64,2,1); self.layer2=self._make(128,2,2); self.layer3=self._make(256,2,2); self.layer4=self._make(512,2,2)
        self.avgpool=nn.AdaptiveAvgPool2d((1,1)); self.fc=nn.Linear(512,num_classes)
        self._init()
    def _make(self,out_ch,n,stride):
        layers=[ResBlock(self.in_ch,out_ch,stride)]; self.in_ch=out_ch
        for _ in range(1,n): layers.append(ResBlock(self.in_ch,out_ch,1))
        return nn.Sequential(*layers)
    def _init(self):
        for m in self.modules():
            if isinstance(m,nn.Conv2d): nn.init.kaiming_normal_(m.weight,mode='fan_out',nonlinearity='relu')
            elif isinstance(m,nn.BatchNorm2d): nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m,nn.Linear): nn.init.normal_(m.weight,0,0.01); nn.init.zeros_(m.bias)
    def features(self,x):
        x=F.relu(self.bn1(self.conv1(x)),inplace=True); m=self.maxpool(x); l1=self.layer1(m); l2=self.layer2(l1); l3=self.layer3(l2); l4=self.layer4(l3)
        return m,l1,l2,l3,l4
    def forward(self,x):
        *_,l4=self.features(x); return self.fc(self.avgpool(l4).flatten(1))

class SMHLResNet18(ResNet18):
    """Six outputs: maxpool, layer1, layer2, layer3, layer4, original fc.
    Parameter count must be 11,177,950 for 1-channel/5-class input.
    """
    def __init__(self,num_classes=5):
        super().__init__(num_classes)
        self.head_maxpool=nn.Linear(64,num_classes)
        self.head_layer1=nn.Linear(64,num_classes)
        self.head_layer2=nn.Linear(128,num_classes)
        self.head_layer3=nn.Linear(256,num_classes)
        self.head_layer4=nn.Linear(512,num_classes)
        for h in [self.head_maxpool,self.head_layer1,self.head_layer2,self.head_layer3,self.head_layer4]:
            nn.init.normal_(h.weight,0,0.01); nn.init.zeros_(h.bias)
    @staticmethod
    def _pool(x): return F.adaptive_avg_pool2d(x,1).flatten(1)
    def forward_heads(self,x):
        m,l1,l2,l3,l4=self.features(x)
        return [self.head_maxpool(self._pool(m)),self.head_layer1(self._pool(l1)),self.head_layer2(self._pool(l2)),self.head_layer3(self._pool(l3)),self.head_layer4(self._pool(l4)),self.fc(self._pool(l4))]
    def forward(self,x): return self.forward_heads(x)
    def cumulative(self,x,step=6): return torch.stack(self.forward_heads(x)[:int(step)],0).sum(0)
    def set_step_trainable(self,step):
        step=int(step); names=['head_maxpool','head_layer1','head_layer2','head_layer3','head_layer4','fc']; current=names[step-1]
        for name,p in self.named_parameters():
            if name.startswith(('head_maxpool.','head_layer1.','head_layer2.','head_layer3.','head_layer4.','fc.')):
                p.requires_grad=name.startswith(current+'.')
            else: p.requires_grad=True

def count_params(m): return sum(p.numel() for p in m.parameters())
