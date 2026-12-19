from __future__ import annotations
import copy,random
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F

class StrictContiguousSampler:
    def __init__(self,ds,k=10,batch_contexts=12,seed=0,allowed_recordings=None):
        self.ds=ds;self.k=int(k);self.g=int(batch_contexts);self.rng=random.Random(int(seed));allowed=None if allowed_recordings is None else set(map(int,allowed_recordings));by=defaultdict(list)
        for li,(r,c) in enumerate(zip(ds.recording_id.tolist(),ds.clip_index.tolist())):
            if allowed is None or int(r) in allowed:by[int(r)].append((int(c),li))
        self.windows=[]
        for arr in by.values():
            arr=sorted(arr)
            for j in range(0,len(arr)-self.k+1):
                seg=arr[j:j+self.k]
                if all(seg[q+1][0]-seg[q][0]==1 for q in range(self.k-1)):self.windows.append([x[1] for x in seg])
        if not self.windows:raise RuntimeError('no strict contiguous training windows; check split/cache')
    def sample_indices(self):return [self.rng.choice(self.windows) for _ in range(self.g)]

def nonoverlap_full_windows(ds,k,allowed_recordings=None):
    allowed=None if allowed_recordings is None else set(map(int,allowed_recordings));by=defaultdict(list)
    for li,(r,c) in enumerate(zip(ds.recording_id.tolist(),ds.clip_index.tolist())):
        if allowed is None or int(r) in allowed:by[int(r)].append((int(c),li))
    out=[]
    for r,arr in sorted(by.items()):
        arr=sorted(arr);run=[]
        def flush(run):
            if len(run)>=k:
                for j in range(0,len(run)-k+1,k):out.append([x[1] for x in run[j:j+k]])
        for item in arr:
            if not run or item[0]==run[-1][0]+1:run.append(item)
            else:flush(run);run=[item]
        flush(run)
    return out

def split_gate_vessels(ds,seed,val_fraction=.2):
    by=defaultdict(list)
    for v,y in zip(ds.vessel_id.tolist(),ds.y.tolist()):by[int(y)].append(int(v))
    rng=random.Random(int(seed)+9117);trv=[];vav=[]
    for y,vs in sorted(by.items()):
        vs=sorted(set(vs));rng.shuffle(vs);n=max(1,int(round(len(vs)*float(val_fraction))));n=min(n,max(1,len(vs)-1));vav+=vs[:n];trv+=vs[n:]
    if set(trv)&set(vav):raise RuntimeError('gate vessel split overlap')
    trr=sorted(set(int(r) for r,v in zip(ds.recording_id.tolist(),ds.vessel_id.tolist()) if int(v) in set(trv)))
    var=sorted(set(int(r) for r,v in zip(ds.recording_id.tolist(),ds.vessel_id.tolist()) if int(v) in set(vav)))
    return sorted(trv),sorted(vav),trr,var

def fetch_contexts(ds,windows,device):
    xs=[];ys=[];rids=[]
    for w in windows:
        gx=[];gy=[];gr=[]
        for i in w:
            x,y,r,c,gi=ds[i];gx.append(x);gy.append(int(y));gr.append(int(r))
        if len(set(gy))!=1 or len(set(gr))!=1:raise RuntimeError('context contract')
        xs.append(torch.stack(gx));ys.append(gy[0]);rids.append(gr[0])
    return torch.stack(xs).float().to(device),torch.tensor(ys,dtype=torch.long,device=device),rids

def causal_loss(stream,labels):
    B,K,C=stream.shape
    if K<2:raise RuntimeError('need >=2 chunks')
    y=labels[:,None].expand(B,K-1).reshape(-1);return F.cross_entropy(stream[:,1:,:].reshape(B*(K-1),C),y)

@torch.no_grad()
def eval_windows(sema,ds,windows,device,batch=32):
    sema.eval();ss=[];ff=[];yy=[];ww=[]
    for j in range(0,len(windows),batch):
        x,y,_=fetch_contexts(ds,windows[j:j+batch],device);s,w,f=sema.forward_sequence(x);ss.append(s.cpu());ff.append(f.cpu());yy.append(y.cpu());ww.append(w.cpu())
    s=torch.cat(ss);f=torch.cat(ff);y=torch.cat(yy);w=torch.cat(ww);K=s.shape[1]
    def stats(q):
        acc=[];ce=[]
        for t in range(K):acc.append(float((q[:,t].argmax(1)==y).float().mean()));ce.append(float(F.cross_entropy(q[:,t],y)))
        return {'accuracy_by_horizon':acc,'ce_by_horizon':ce,'final_accuracy':acc[-1],'anytime_accuracy':sum(acc[1:])/max(1,K-1),'mean_ce':sum(ce[1:])/max(1,K-1)}
    return {'sema':stats(s),'cummean':stats(f),'weight_mean':float(w.mean()),'weight_std':float(w.std(unbiased=False)),'n_contexts':int(len(y))}

def train_sema_gate(sema,train_ds,pool_ds,device,cfg,seed,outdir):
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True);s=cfg['streaming'];k=int(s['full_context_chunks']);train_v,val_v,train_r,val_r=split_gate_vessels(train_ds,seed,float(s['gate_validation_vessel_fraction']));sampler=StrictContiguousSampler(train_ds,k,int(s['gate_contexts_per_batch']),seed,train_r);val_windows=nonoverlap_full_windows(pool_ds,k,val_r)
    if not val_windows:raise RuntimeError('no gate validation contexts')
    sema=sema.to(device).freeze_encoder();opt=torch.optim.AdamW(sema.gate_parameters(),lr=float(s['gate_lr']),weight_decay=float(s['gate_weight_decay']));best=None;bad=0;epochs=int(s['gate_epochs']);steps=int(s['gate_steps_per_epoch']);pat=int(s['gate_patience'])
    for ep in range(1,epochs+1):
        sema.train(True);sums={'loss':0.,'final':0.,'any':0.,'wm':0.,'ws':0.}
        for _ in range(steps):
            x,y,_=fetch_contexts(train_ds,sampler.sample_indices(),device);opt.zero_grad(set_to_none=True);stream,w,fixed=sema.forward_sequence(x);loss=causal_loss(stream,y);loss.backward();opt.step()
            with torch.no_grad():
                aa=[float((stream[:,t].argmax(1)==y).float().mean()) for t in range(1,k)];sums['loss']+=float(loss);sums['final']+=aa[-1];sums['any']+=sum(aa)/len(aa);sums['wm']+=float(w.mean());sums['ws']+=float(w.std(unbiased=False))
        vm=eval_windows(sema,pool_ds,val_windows,device);a=vm['sema'];b=vm['cummean'];print(f'[sema_gate] ep={ep:03d} loss={sums["loss"]/steps:.4f} trainFinal={100*sums["final"]/steps:.1f}% trainAny={100*sums["any"]/steps:.1f}% w={sums["wm"]/steps:.3f}±{sums["ws"]/steps:.3f} | gateVal30={100*a["final_accuracy"]:.2f}% fixed30={100*b["final_accuracy"]:.2f}% gateAny={100*a["anytime_accuracy"]:.2f}% n={vm["n_contexts"]}')
        key=(-a['final_accuracy'],-a['anytime_accuracy'],a['mean_ce'])
        if best is None or key<best['key']:best={'key':key,'epoch':ep,'state':copy.deepcopy({k:v.cpu() for k,v in sema.state_dict().items()}),'val':vm};bad=0
        else:bad+=1
        if bad>pat:print(f'[sema_gate] early stop after {bad} epochs without held-vessel 30s improvement');break
    sema.load_state_dict(best['state']);sema=sema.to(device);final_val=eval_windows(sema,pool_ds,val_windows,device);sa=final_val['sema'];fa=final_val['cummean'];better=(sa['final_accuracy']>fa['final_accuracy']+1e-12) or (abs(sa['final_accuracy']-fa['final_accuracy'])<=1e-12 and sa['anytime_accuracy']>fa['anytime_accuracy']+1e-12);selected='sema' if better else 'cummean';torch.save({'state_dict':{k:v.cpu() for k,v in sema.state_dict().items()},'epoch':best['epoch'],'seed':seed,'gate_train_vessels':train_v,'gate_val_vessels':val_v,'gate_train_recordings':train_r,'gate_val_recordings':val_r,'gate_validation':final_val,'selected_streamer':selected},out/'stream_model.pth');return sema,{'best_epoch':best['epoch'],'gate_train_vessels':train_v,'gate_val_vessels':val_v,'gate_train_recordings':train_r,'gate_val_recordings':val_r,'gate_validation':final_val,'selected_streamer':selected}
