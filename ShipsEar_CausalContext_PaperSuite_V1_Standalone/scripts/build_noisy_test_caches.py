#!/usr/bin/env python3
from __future__ import annotations
import sys,math,hashlib
from pathlib import Path
from math import gcd
import numpy as np,soundfile as sf,torch,torchaudio
from scipy.signal import resample_poly
from tqdm import tqdm
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg,choose_device
from data.shipsear_meta import load_recording_table

def resample_mono(x,orig,target):
 if x.ndim==2:x=x.mean(1)
 if int(orig)==int(target):return np.asarray(x,np.float32)
 g=gcd(int(orig),int(target));return np.asarray(resample_poly(x,int(target)//g,int(orig)//g),np.float32)

def base_noise(kind,n,rng):
 if kind=='white':return rng.standard_normal(n).astype(np.float32)
 if kind=='pink':
  w=rng.standard_normal(n);F=np.fft.rfft(w);f=np.arange(len(F),dtype=float);scale=np.ones_like(f);scale[1:]=1/np.sqrt(f[1:]);q=np.fft.irfft(F*scale,n=n);return q.astype(np.float32)
 if kind=='impulsive':
  q=np.zeros(n,np.float32);m=max(8,n//800);idx=rng.choice(n,size=m,replace=False);q[idx]=rng.standard_normal(m).astype(np.float32);q=np.convolve(q,np.ones(9,dtype=np.float32),mode='same');return q.astype(np.float32)
 raise ValueError(kind)

def add_snr(x,kind,snr,seed):
 rng=np.random.default_rng(int(seed));n=base_noise(kind,len(x),rng);xr=np.sqrt(np.mean(x.astype(np.float64)**2)+1e-12);nr=np.sqrt(np.mean(n.astype(np.float64)**2)+1e-12);target=xr/(10**(float(snr)/20.0));return (x+n*(target/nr)).astype(np.float32)

def main():
 cfg=load_cfg(ROOT);p=cfg['profile'];sr=int(p['sample_rate']);ns=int(round(sr*float(p['clip_seconds'])));dev=choose_device(cfg['runtime']['device']);table=load_recording_table(cfg['paths']['raw_shipsear']);test_ids=set(sum([list(v) for v in cfg['benchmark']['fixed_test_ids'].values()],[]));outdir=ROOT/'cache'/'noise';outdir.mkdir(parents=True,exist_ok=True)
 mel=torchaudio.transforms.MelSpectrogram(sample_rate=sr,n_fft=int(p['n_fft']),win_length=int(p['win_length']),hop_length=int(p['hop_length']),n_mels=int(p['n_mels']),power=float(p['power']),center=bool(p['center']),norm=None,mel_scale=str(p['mel_scale'])).to(dev)
 conditions=[(k,int(s)) for k in cfg['noise']['types'] for s in cfg['noise']['snr_db']];base=int(cfg['noise']['deterministic_noise_seed'])
 pending=[c for c in conditions if not (outdir/f'{c[0]}_snr{c[1]}.pt').exists()]
 if not pending:print('NOISE CACHES EXIST');return
 store={c:{'x':[],'y':[],'recording_id':[],'clip_index':[],'global_index':[]} for c in pending};gidx=0
 for rec in tqdm(list(table.itertuples(index=False)),desc='build synthetic-noise test caches'):
  x,orig=sf.read(rec.path,dtype='float32',always_2d=False);x=resample_mono(x,orig,sr);nclip=int(math.floor(len(x)/ns))
  if int(rec.recording_id) not in test_ids:gidx+=nclip;continue
  for ci in range(nclip):
   clean=x[ci*ns:(ci+1)*ns].astype(np.float32)
   for kind,snr in pending:
    salt=int(hashlib.sha256(f'{kind}|{snr}|{gidx}'.encode()).hexdigest()[:8],16);q=add_snr(clean,kind,snr,base+salt)
    if bool(p['waveform_zscore']):q=(q-q.mean())/(q.std()+1e-8)
    with torch.no_grad():feat=mel(torch.from_numpy(q[None,:]).to(dev)).unsqueeze(1).cpu().float()[0]
    d=store[(kind,snr)];d['x'].append(feat);d['y'].append(int(rec.label));d['recording_id'].append(int(rec.recording_id));d['clip_index'].append(ci);d['global_index'].append(gidx)
   gidx+=1
 for cond,d in store.items():
  obj={'x':torch.stack(d['x']),'y':torch.tensor(d['y']).long(),'recording_id':torch.tensor(d['recording_id']).long(),'clip_index':torch.tensor(d['clip_index']).long(),'global_index':torch.tensor(d['global_index']).long(),'noise_type':cond[0],'snr_db':cond[1]}
  if len(obj['y'])!=int(cfg['benchmark']['expected_test_clips']):raise RuntimeError((cond,len(obj['y'])))
  path=outdir/f'{cond[0]}_snr{cond[1]}.pt';torch.save(obj,path);print('WROTE',path,tuple(obj['x'].shape))
if __name__=='__main__':main()
