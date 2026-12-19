from __future__ import annotations
import math
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self,cin,cout,stride=(1,1)):
        super().__init__(); self.conv1=nn.Conv2d(cin,cout,3,stride=stride,padding=1,bias=False); self.bn1=nn.BatchNorm2d(cout); self.act=nn.SiLU(inplace=True); self.conv2=nn.Conv2d(cout,cout,3,padding=1,bias=False); self.bn2=nn.BatchNorm2d(cout); self.skip=(nn.Identity() if (cin==cout and tuple(stride)==(1,1)) else nn.Sequential(nn.Conv2d(cin,cout,1,stride=stride,bias=False),nn.BatchNorm2d(cout)))
    def forward(self,x):
        y=self.act(self.bn1(self.conv1(x))); y=self.bn2(self.conv2(y)); return self.act(y+self.skip(x))

class TMSRNet(nn.Module):
    def __init__(self,num_classes=5,channels=(20,32,48,80),dropout=0.2,moment_kernel=5,use_std=True):
        super().__init__(); c1,c2,c3,c4=map(int,channels); self.use_std=bool(use_std); self.embedding_dim=c4
        self.stem=nn.Sequential(nn.Conv2d(1,c1,3,stride=(2,2),padding=1,bias=False),nn.BatchNorm2d(c1),nn.SiLU(inplace=True)); self.stage1=nn.Sequential(ResidualBlock(c1,c1),ResidualBlock(c1,c1)); self.stage2=ResidualBlock(c1,c2,stride=(2,1)); self.stage3=ResidualBlock(c2,c3,stride=(2,2)); self.stage4=ResidualBlock(c3,c4,stride=(2,1))
        k=int(moment_kernel); assert k%2==1; self.moment_project=nn.Sequential(nn.Conv1d(2*c4,c4,1,bias=False),nn.BatchNorm1d(c4),nn.SiLU(inplace=True),nn.Conv1d(c4,c4,k,padding=k//2,groups=c4,bias=False),nn.BatchNorm1d(c4),nn.SiLU(inplace=True)); self.dropout=nn.Dropout(float(dropout)); self.classifier=nn.Linear(c4,int(num_classes))
    def forward_features(self,x): x=self.stem(x);x=self.stage1(x);x=self.stage2(x);x=self.stage3(x);x=self.stage4(x);return x
    def moment_tensor(self,x):
        m=x.mean(dim=-1);s=x.std(dim=-1,unbiased=False) if self.use_std else torch.zeros_like(m);return torch.cat([m,s],dim=1)
    def embedding_from_features(self,feat): return self.moment_project(self.moment_tensor(feat)).mean(dim=-1)
    def logits_from_embedding(self,h): return self.classifier(self.dropout(h))
    def logits_from_features(self,feat): return self.logits_from_embedding(self.embedding_from_features(feat))
    def encode(self,x):
        h=self.embedding_from_features(self.forward_features(x)); return h,self.logits_from_embedding(h)
    @staticmethod
    def leave_quarter_out(feat,quarter,quarters=4):
        T=feat.shape[-1];q=int(quarter);n=int(quarters)
        if n<2 or not (0<=q<n): raise ValueError((q,n))
        b=[round(i*T/n) for i in range(n+1)];a,c=b[q],b[q+1]
        if a==0: out=feat[...,c:]
        elif c==T: out=feat[...,:a]
        else: out=torch.cat([feat[...,:a],feat[...,c:]],dim=-1)
        if out.shape[-1]<2: raise RuntimeError('jackknife view too short')
        return out
    def forward(self,x): return self.logits_from_features(self.forward_features(x))

class StreamingEvidenceMemory(nn.Module):
    def __init__(self,encoder:TMSRNet,hidden=16,span=0.5):
        super().__init__();self.encoder=encoder;self.dim=int(encoder.embedding_dim);self.classes=int(encoder.classifier.out_features);self.span=float(span);din=3*self.dim+1;self.gate_norm=nn.LayerNorm(din);self.gate_mlp=nn.Sequential(nn.Linear(din,int(hidden)),nn.SiLU(),nn.Linear(int(hidden),1))
    def train(self,mode=True): super().train(mode);self.encoder.eval();return self
    def freeze_encoder(self):
        for p in self.encoder.parameters():p.requires_grad_(False)
        self.encoder.eval();return self
    def gate_parameters(self): return list(self.gate_norm.parameters())+list(self.gate_mlp.parameters())
    def _weight(self,h,prev_mean,count):
        t=torch.full((h.shape[0],1),float(count),device=h.device,dtype=h.dtype);t=torch.log1p(t)/math.log(10.0);inp=torch.cat([h,prev_mean,(h-prev_mean).abs(),t],dim=1);raw=self.gate_mlp(self.gate_norm(inp));return 1.0+self.span*torch.tanh(raw)
    def forward_encoded(self,h,z):
        B,K,D=h.shape;sum_wz=torch.zeros(B,self.classes,device=z.device,dtype=z.dtype);sum_w=torch.zeros(B,1,device=z.device,dtype=z.dtype);mean_h=torch.zeros(B,D,device=h.device,dtype=h.dtype);outs=[];ws=[]
        for t in range(K):
            ht=h[:,t];zt=z[:,t];wt=self._weight(ht,mean_h,t);sum_wz=sum_wz+wt*zt;sum_w=sum_w+wt;outs.append(sum_wz/sum_w.clamp_min(1e-8));ws.append(wt.squeeze(1));mean_h=(mean_h*float(t)+ht)/float(t+1)
        stream=torch.stack(outs,dim=1);weights=torch.stack(ws,dim=1);den=torch.arange(1,K+1,device=z.device,dtype=z.dtype).view(1,K,1);fixed=z.cumsum(dim=1)/den;return stream,weights,fixed
    def forward_sequence(self,x):
        B,K=x.shape[:2]
        with torch.no_grad():h,z=self.encoder.encode(x.reshape(B*K,*x.shape[2:]));h=h.reshape(B,K,-1);z=z.reshape(B,K,-1)
        return self.forward_encoded(h,z)
    @torch.no_grad()
    def init_state(self,batch_size,device=None,dtype=None):
        ref=next(self.parameters());device=device or ref.device;dtype=dtype or ref.dtype;return {'sum_wz':torch.zeros(batch_size,self.classes,device=device,dtype=dtype),'sum_w':torch.zeros(batch_size,1,device=device,dtype=dtype),'mean_h':torch.zeros(batch_size,self.dim,device=device,dtype=dtype),'count':0}
    @torch.no_grad()
    def step(self,x,state=None):
        self.eval();h,z=self.encoder.encode(x)
        if state is None:state=self.init_state(x.shape[0],x.device,h.dtype)
        c=int(state['count']);w=self._weight(h,state['mean_h'],c);swz=state['sum_wz']+w*z;sw=state['sum_w']+w;out=swz/sw.clamp_min(1e-8);mh=(state['mean_h']*float(c)+h)/float(c+1);return out,{'sum_wz':swz,'sum_w':sw,'mean_h':mh,'count':c+1},w.squeeze(1)

def build_tmsr(cfg,variant='tmsr_meanstd'):
    m=cfg['model'];v=str(variant)
    if v not in ('tmsr_mean','tmsr_meanstd'):raise ValueError(v)
    return TMSRNet(num_classes=int(m['num_classes']),channels=tuple(m['channels']),dropout=float(m['dropout']),moment_kernel=int(m['moment_project_kernel']),use_std=(v=='tmsr_meanstd'))
def build_sema(cfg,encoder=None):
    if encoder is None:encoder=build_tmsr(cfg,'tmsr_meanstd')
    s=cfg['streaming'];return StreamingEvidenceMemory(encoder,hidden=int(s['gate_hidden']),span=float(s['gate_span']))
def count_params(m):return sum(p.numel() for p in m.parameters())
def count_trainable(m):return sum(p.numel() for p in m.parameters() if p.requires_grad)
def neural_macs(model,input_shape=(1,1,128,47)):
    total=0;hooks=[]
    def hook(m,inp,out):
        nonlocal total
        if isinstance(m,nn.Conv2d):_,co,h,w=out.shape;kh,kw=m.kernel_size;total+=co*h*w*(m.in_channels//m.groups)*kh*kw
        elif isinstance(m,nn.Conv1d):_,co,l=out.shape;k=m.kernel_size[0];total+=co*l*(m.in_channels//m.groups)*k
        elif isinstance(m,nn.Linear):total+=m.in_features*m.out_features
    for m in model.modules():
        if isinstance(m,(nn.Conv2d,nn.Conv1d,nn.Linear)):hooks.append(m.register_forward_hook(hook))
    was=model.training;model.eval();ref=next(model.parameters());dummy=torch.zeros(*input_shape,device=ref.device,dtype=ref.dtype)
    with torch.no_grad():model(dummy)
    if was:model.train()
    for h in hooks:h.remove()
    return int(total)
def gate_macs(sema):return int(sum(m.in_features*m.out_features for m in sema.gate_mlp.modules() if isinstance(m,nn.Linear)))
def state_bytes(sema,dtype_bytes=4):return int((sema.classes+1+sema.dim)*dtype_bytes)
