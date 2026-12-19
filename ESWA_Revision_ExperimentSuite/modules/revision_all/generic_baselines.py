from __future__ import annotations
import torch
import torch.nn as nn
from torchvision.models import resnet18, efficientnet_b0

class CRNN(nn.Module):
    """Exact CRNN architecture used by the manuscript's existing controlled baseline suite."""
    def __init__(self,num_classes=5,hidden=128):
        super().__init__()
        self.cnn=nn.Sequential(
            nn.Conv2d(1,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True),nn.MaxPool2d((2,2)),
            nn.Conv2d(32,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True),nn.MaxPool2d((2,2)),
            nn.Conv2d(64,128,3,padding=1,bias=False),nn.BatchNorm2d(128),nn.ReLU(inplace=True),nn.MaxPool2d((2,1)),
        )
        self.gru=nn.GRU(128,hidden,num_layers=1,batch_first=True,bidirectional=True)
        self.dropout=nn.Dropout(0.2);self.fc=nn.Linear(2*hidden,int(num_classes))
    def forward(self,x):
        x=self.cnn(x).mean(dim=2).transpose(1,2);y,_=self.gru(x);return self.fc(self.dropout(y.mean(dim=1)))

def make_resnet18(num_classes):
    m=resnet18(weights=None);m.conv1=nn.Conv2d(1,64,7,stride=2,padding=3,bias=False);m.fc=nn.Linear(m.fc.in_features,num_classes);return m

def make_efficientnet_b0(num_classes):
    m=efficientnet_b0(weights=None);c=m.features[0][0];m.features[0][0]=nn.Conv2d(1,c.out_channels,c.kernel_size,c.stride,c.padding,dilation=c.dilation,groups=c.groups,bias=False);m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,num_classes);return m
