#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,math,sys
from math import gcd
from pathlib import Path
import numpy as np,soundfile as sf,torch,torchaudio
from scipy.signal import resample_poly
from tqdm import tqdm
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg,choose_device
from data.wolfset_meta import save_recording_table

def resample_mono(x,orig,target):
    if x.ndim==2:x=x.mean(1)
    x=np.asarray(x,np.float32)
    if not np.isfinite(x).all():
        x=np.nan_to_num(x,nan=0.0,posinf=0.0,neginf=0.0)
    if int(orig)==int(target):return x
    g=gcd(int(orig),int(target));return np.asarray(resample_poly(x,int(target)//g,int(orig)//g),np.float32)

def read_unit(files,target_sr):
    parts=[]
    for f in files:
        x,sr=sf.read(f,dtype='float32',always_2d=False);parts.append(resample_mono(x,sr,target_sr))
    return np.concatenate(parts) if parts else np.zeros(0,np.float32)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--force',action='store_true');a=ap.parse_args();cfg=load_cfg(ROOT);p=cfg['profile'];out=ROOT/cfg['paths']['cache_dir']/'wolfset_power_allclips.pt';out.parent.mkdir(parents=True,exist_ok=True)
    table_csv=ROOT/cfg['paths']['cache_dir']/'recording_table.csv'; table=save_recording_table(cfg['paths']['raw_wolfset'],table_csv,main_group=cfg['benchmark'].get('main_group','configuration'))
    if out.exists() and not a.force:
        o=torch.load(out,map_location='cpu',weights_only=False);print(f'CACHE EXISTS {out} shape={tuple(o["x"].shape)} clips={len(o["y"])} recordings={len(set(o["recording_id"].tolist()))} groups={len(set(o["vessel_id"].tolist()))} group_kind={o.get("group_kind","unknown")}');return
    sr=int(p['sample_rate']);ns=int(round(sr*float(p['clip_seconds'])));dev=choose_device(cfg['runtime']['device']);dtype=torch.float16 if str(p.get('cache_dtype','float16')).lower()=='float16' else torch.float32
    mel=torchaudio.transforms.MelSpectrogram(sample_rate=sr,n_fft=int(p['n_fft']),win_length=int(p['win_length']),hop_length=int(p['hop_length']),n_mels=int(p['n_mels']),power=float(p['power']),center=bool(p['center']),norm=None,mel_scale=str(p['mel_scale'])).to(dev)
    xs=[];ys=[];rids=[];vids=[];cis=[];files=[];rec_keys=[]
    for rec in tqdm(list(table.itertuples(index=False)),desc='Wolfset-M4 recordings'):
        wavs=json.loads(rec.source_files_json);x=read_unit(wavs,sr);n=len(x)//ns
        if n<1:continue
        # Process in moderate GPU chunks to keep shared-GPU mode safe.
        feats=[]
        for s in range(0,n,128):
            e=min(n,s+128);clips=np.stack([x[i*ns:(i+1)*ns] for i in range(s,e)]).astype(np.float32)
            if bool(p['waveform_zscore']):
                mu=clips.mean(1,keepdims=True); sd=clips.std(1,keepdims=True)
                clips=(clips-mu)/np.maximum(sd,1e-8)
            clips=np.nan_to_num(clips,nan=0.0,posinf=0.0,neginf=0.0)
            with torch.no_grad():
                q=mel(torch.from_numpy(clips).to(dev)).unsqueeze(1).cpu()
            if not torch.isfinite(q).all():
                bad=int((~torch.isfinite(q)).sum().item())
                raise RuntimeError(f'NONFINITE MEL FEATURES before cache cast: recording={rec.recording_key} batch={s}:{e} bad={bad}')
            q=q.to(dtype)
            if not torch.isfinite(q).all():
                bad=int((~torch.isfinite(q)).sum().item())
                raise RuntimeError(f'NONFINITE MEL FEATURES after cache cast dtype={dtype}: recording={rec.recording_key} batch={s}:{e} bad={bad}')
            feats.append(q)
        feat=torch.cat(feats);xs.append(feat);ys.extend([int(rec.label)]*n);rids.extend([int(rec.recording_id)]*n);vids.extend([int(rec.vessel_id)]*n);cis.extend(range(n));files.extend([f'{rec.recording_key}::clip{i}' for i in range(n)]);rec_keys.extend([str(rec.recording_key)]*n)
    X=torch.cat(xs)
    if not torch.isfinite(X).all():
        raise RuntimeError(f'CACHE BUILD FAILED: nonfinite values={int((~torch.isfinite(X)).sum().item())}')
    print(f'CACHE FINITE CHECK PASS min={float(X.min()):.6g} max={float(X.max()):.6g} mean={float(X.mean()):.6g}')
    group_kind=str(table['split_group_kind'].iloc[0]); obj={'x':X,'y':torch.tensor(ys).long(),'recording_id':torch.tensor(rids).long(),'vessel_id':torch.tensor(vids).long(),'group_id':torch.tensor(vids).long(),'group_kind':group_kind,'clip_index':torch.tensor(cis).long(),'files':files,'recording_keys':rec_keys,'class_names':cfg['benchmark']['class_names']}
    torch.save(obj,out)
    print('CACHE READY',out,'shape=',tuple(X.shape),'dtype=',X.dtype,'clips=',len(ys),'recordings=',len(set(rids)),'groups=',len(set(vids)),'group_kind=',group_kind)
    for i,c in enumerate(cfg['benchmark']['class_names']):print(c,'clips=',int((obj['y']==i).sum()),'recordings=',int(table[table['label']==i].recording_id.nunique()),'groups=',int(table[table['label']==i].vessel_id.nunique()))
if __name__=='__main__':main()
