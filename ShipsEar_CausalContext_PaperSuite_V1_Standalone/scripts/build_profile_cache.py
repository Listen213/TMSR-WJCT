#!/usr/bin/env python3
from __future__ import annotations
import math,sys,argparse
from math import gcd
from pathlib import Path
import numpy as np, soundfile as sf, torch, torchaudio
from scipy.signal import resample_poly
from tqdm import tqdm
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from utils import load_cfg,profile_cfg,choose_device
from data.shipsear_meta import load_recording_table

def resample_mono(x,orig_sr,target_sr):
    if x.ndim==2: x=x.mean(1)
    x=np.asarray(x,dtype=np.float32)
    if int(orig_sr)==int(target_sr): return x
    g=gcd(int(orig_sr),int(target_sr)); return np.asarray(resample_poly(x,int(target_sr)//g,int(orig_sr)//g),dtype=np.float32)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--force',action='store_true'); args=ap.parse_args(); cfg=load_cfg(ROOT); p=cfg['profile']
    out=ROOT/cfg['paths']['cache_dir']/'official_power_allclips.pt'; out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and not args.force:
        o=torch.load(out,map_location='cpu',weights_only=False); print(f'CACHE EXISTS {out} shape={tuple(o["x"].shape)} clips={len(o["y"])}'); return
    table=load_recording_table(cfg['paths']['raw_shipsear']); sr=int(p['sample_rate']); ns=int(round(sr*float(p['clip_seconds']))); dev=choose_device(cfg['runtime']['device'])
    mel=torchaudio.transforms.MelSpectrogram(sample_rate=sr,n_fft=int(p['n_fft']),win_length=int(p['win_length']),hop_length=int(p['hop_length']),n_mels=int(p['n_mels']),power=float(p['power']),center=bool(p['center']),norm=None,mel_scale=str(p['mel_scale'])).to(dev)
    xs=[];ys=[];rids=[];cis=[];files=[]
    for rec in tqdm(list(table.itertuples(index=False)),desc='official power recordings'):
        x,orig=sf.read(rec.path,dtype='float32',always_2d=False); x=resample_mono(x,orig,sr); n=int(math.floor(len(x)/ns))
        if n<1: continue
        clips=np.stack([x[i*ns:(i+1)*ns] for i in range(n)]).astype(np.float32)
        if bool(p['waveform_zscore']):
            clips=(clips-clips.mean(1,keepdims=True))/(clips.std(1,keepdims=True)+1e-8)
        with torch.no_grad(): feat=mel(torch.from_numpy(clips).to(dev)).unsqueeze(1).cpu().float()
        xs.append(feat); ys.extend([int(rec.label)]*n); rids.extend([int(rec.recording_id)]*n); cis.extend(range(n)); files.extend([f'{rec.filename}::clip{i}' for i in range(n)])
    X=torch.cat(xs);Y=torch.tensor(ys);R=torch.tensor(rids);C=torch.tensor(cis)
    if len(Y)!=int(cfg['benchmark']['expected_total_clips']): raise RuntimeError(f'clip contract {len(Y)}')
    test_ids=set(sum([list(v) for v in cfg['benchmark']['fixed_test_ids'].values()],[])); tm=torch.tensor([int(r) in test_ids for r in R.tolist()])
    if int(tm.sum())!=int(cfg['benchmark']['expected_test_clips']): raise RuntimeError('test count contract')
    torch.save({'x':X,'y':Y.long(),'recording_id':R.long(),'clip_index':C.long(),'files':files},out)
    print(f'CACHE READY shape={tuple(X.shape)} total={len(Y)} test={int(tm.sum())}')
    print('RAW POWER stats finite=',bool(torch.isfinite(X).all()),'min/max/mean/std=',float(X.min()),float(X.max()),float(X.mean()),float(X.std()))
if __name__=='__main__': main()
