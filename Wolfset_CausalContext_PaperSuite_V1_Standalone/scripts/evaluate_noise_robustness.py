#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json,sys
from math import gcd
from pathlib import Path
import numpy as np,pandas as pd,soundfile as sf,torch,torchaudio
from scipy.signal import resample_poly
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,choose_device,save_json
from models.tmsr_net import build_tmsr
from data.cached_benchmark_dataset import log1p_z
from training.metrics import classification_metrics,recording_balanced_accuracy,vessel_balanced_accuracy
from paper_common import full_contiguous_contexts,aggregate_prefix,save_csv

def rs(x,o,t):
 if x.ndim==2:x=x.mean(1)
 if int(o)==int(t):return np.asarray(x,np.float32)
 g=gcd(int(o),int(t));return np.asarray(resample_poly(x,int(t)//g,int(o)//g),np.float32)
def read_unit(files,sr):
 a=[]
 for f in files:
  x,o=sf.read(f,dtype='float32',always_2d=False);a.append(rs(x,o,sr))
 return np.concatenate(a) if a else np.zeros(0,np.float32)
def base_noise(kind,n,rng):
 if kind=='white':return rng.standard_normal(n).astype(np.float32)
 if kind=='pink':
  w=rng.standard_normal(n);F=np.fft.rfft(w);f=np.arange(len(F),dtype=float);sc=np.ones_like(f);sc[1:]=1/np.sqrt(f[1:]);return np.fft.irfft(F*sc,n=n).astype(np.float32)
 if kind=='impulsive':
  q=np.zeros(n,np.float32);m=max(8,n//800);idx=rng.choice(n,size=m,replace=False);q[idx]=rng.standard_normal(m).astype(np.float32);return np.convolve(q,np.ones(9,np.float32),mode='same').astype(np.float32)
 raise ValueError(kind)
def add_snr(x,kind,snr,seed):
 rng=np.random.default_rng(seed);n=base_noise(kind,len(x),rng);xr=np.sqrt(np.mean(x.astype(np.float64)**2)+1e-12);nr=np.sqrt(np.mean(n.astype(np.float64)**2)+1e-12);return (x+n*(xr/(10**(snr/20))/nr)).astype(np.float32)
def metric(y,p,r,v):
 m=classification_metrics(y,p);m['recording_balanced_accuracy']=recording_balanced_accuracy(y,p,r);m['vessel_balanced_accuracy']=vessel_balanced_accuracy(y,p,v);return m

def main():
 cfg=load_cfg(ROOT);p=cfg['profile'];sr=int(p['sample_rate']);ns=int(sr*float(p['clip_seconds']));dev=choose_device(cfg['runtime']['device']);tab=pd.read_csv(ROOT/'cache'/'recording_table.csv');conditions=[(k,int(s)) for k in cfg['noise']['types'] for s in cfg['noise']['snr_db']];rows=[];batch=max(16,min(128,int(cfg['profile']['batch_size'])))
 mel=torchaudio.transforms.MelSpectrogram(sample_rate=sr,n_fft=int(p['n_fft']),win_length=int(p['win_length']),hop_length=int(p['hop_length']),n_mels=int(p['n_mels']),power=float(p['power']),center=bool(p['center']),norm=None,mel_scale=str(p['mel_scale'])).to(dev);base=int(cfg['noise']['deterministic_noise_seed'])
 for seed in cfg['noise']['eval_seeds']:
  mf=json.loads((ROOT/'manifests'/f'seed{seed}.json').read_text());test=set(mf['test_recording_ids']);model=build_tmsr(cfg);ck=torch.load(ROOT/'outputs'/f'seed{seed}'/'encoder_wjct'/'model.pth',map_location='cpu',weights_only=False);model.load_state_dict(ck['state_dict']);model=model.to(dev).eval();store={c:{'z':[],'y':[],'r':[],'v':[],'ci':[]} for c in conditions}
  for rec in tab[tab.recording_id.isin(test)].itertuples(index=False):
   x=read_unit(json.loads(rec.source_files_json),sr);n=len(x)//ns
   if n<1:continue
   clean=np.stack([x[i*ns:(i+1)*ns] for i in range(n)]).astype(np.float32)
   for kind,snr in conditions:
    noisy=[]
    for ci in range(n):
     salt=int(hashlib.sha256(f'{seed}|{rec.recording_id}|{ci}|{kind}|{snr}'.encode()).hexdigest()[:8],16);noisy.append(add_snr(clean[ci],kind,snr,base+salt))
    noisy=np.stack(noisy)
    if bool(p['waveform_zscore']):noisy=(noisy-noisy.mean(1,keepdims=True))/(noisy.std(1,keepdims=True)+1e-8)
    zparts=[]
    with torch.no_grad():
     for s in range(0,n,batch):
      q=torch.from_numpy(noisy[s:s+batch]).to(dev);feat=mel(q).unsqueeze(1).cpu();inp=log1p_z(feat,float(cfg['frontend']['eps'])).float().to(dev);zparts.append(model(inp).cpu().numpy())
    z=np.concatenate(zparts);d=store[(kind,snr)];d['z'].extend(z);d['y'].extend([int(rec.label)]*n);d['r'].extend([int(rec.recording_id)]*n);d['v'].extend([int(rec.vessel_id)]*n);d['ci'].extend(range(n))
  for kind,snr in conditions:
   d=store[(kind,snr)];z=np.asarray(d['z']);y=np.asarray(d['y']);r=np.asarray(d['r']);v=np.asarray(d['v']);c=np.asarray(d['ci']);m3=metric(y,z.argmax(1),r,v);groups=full_contiguous_contexts(r,c,10,10);Z=np.stack([z[g] for g in groups]);Y=np.asarray([y[g[0]] for g in groups]);R=np.asarray([r[g[0]] for g in groups]);V=np.asarray([v[g[0]] for g in groups]);A=aggregate_prefix(Z,'cumlogit_mean');mfirst=metric(Y,A[:,0].argmax(1),R,V);m30=metric(Y,A[:,-1].argmax(1),R,V);rows.append({'seed':seed,'noise':kind,'snr_db':snr,'acc3_pct':100*m3['accuracy'],'f1_3_pct':100*m3['macro_f1'],'fair3_pct':100*mfirst['accuracy'],'acc30_pct':100*m30['accuracy'],'f1_30_pct':100*m30['macro_f1'],'gain_pp':100*(m30['accuracy']-mfirst['accuracy']),'n_full30':len(groups)});print('NOISE',seed,kind,snr,'3s %.2f 30s %.2f'%(100*m3['accuracy'],100*m30['accuracy']))
 save_csv(ROOT/'paper_tables'/'table_noise_all_runs.csv',rows);summary=[]
 for kind,snr in conditions:
  q=[x for x in rows if x['noise']==kind and x['snr_db']==snr];summary.append({'noise':kind,'snr_db':snr,'runs':len(q),'acc3_mean_pct':np.mean([x['acc3_pct'] for x in q]),'acc3_std_pct':np.std([x['acc3_pct'] for x in q],ddof=1) if len(q)>1 else 0.0,'acc30_mean_pct':np.mean([x['acc30_pct'] for x in q]),'acc30_std_pct':np.std([x['acc30_pct'] for x in q],ddof=1) if len(q)>1 else 0.0,'f1_30_mean_pct':np.mean([x['f1_30_pct'] for x in q]),'gain_mean_pp':np.mean([x['gain_pp'] for x in q])})
 save_csv(ROOT/'paper_tables'/'table_noise_summary.csv',summary);save_json({'summary':summary,'noise_seeds':cfg['noise']['eval_seeds']},ROOT/'reports'/'noise_robustness.json')
if __name__=='__main__':main()
