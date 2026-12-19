#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math, sys
from math import gcd
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, torch, torchaudio
from scipy.signal import resample_poly
from sklearn.model_selection import train_test_split
from tqdm import tqdm
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg,save_json,choose_device
from data.shipsear_meta import load_recording_table
from data.deepship_meta import save_recording_table
from data.wolfset_meta import save_recording_table as save_wolfset_recording_table

def resample_mono(x,orig,target):
    if x.ndim==2:x=x.mean(1)
    x=np.asarray(x,np.float32);x=np.nan_to_num(x,nan=0.0,posinf=0.0,neginf=0.0)
    if int(orig)==int(target):return x
    g=gcd(int(orig),int(target));return np.asarray(resample_poly(x,int(target)//g,int(orig)//g),np.float32)

def make_mel(cfg,device):
    p=cfg['frontend'];return torchaudio.transforms.MelSpectrogram(sample_rate=int(p['sample_rate']),n_fft=int(p['n_fft']),win_length=int(p['win_length']),hop_length=int(p['hop_length']),n_mels=int(p['n_mels']),power=float(p['power']),center=bool(p['center']),norm=None,mel_scale=str(p['mel_scale'])).to(device)

def clips_to_mel(x,sr,cfg,mel,device,dtype):
    ns=int(round(sr*float(cfg['frontend']['clip_seconds'])));n=len(x)//ns
    feats=[]
    for s in range(0,n,128):
        e=min(n,s+128);c=np.stack([x[i*ns:(i+1)*ns] for i in range(s,e)]).astype(np.float32)
        if cfg['frontend']['waveform_zscore']:c=(c-c.mean(1,keepdims=True))/np.maximum(c.std(1,keepdims=True),1e-8)
        with torch.no_grad():q=mel(torch.from_numpy(c).to(device)).unsqueeze(1).cpu().to(dtype)
        if not torch.isfinite(q).all():raise RuntimeError('nonfinite Mel features')
        feats.append(q)
    return torch.cat(feats) if feats else None,n

def build_shipsear(cfg,force=False):
    out=ROOT/'cache'/'shipsear_power_allclips.pt';out.parent.mkdir(exist_ok=True)
    if out.exists() and not force:
        o=torch.load(out,map_location='cpu',weights_only=False);print('ShipsEar cache exists',tuple(o['x'].shape));return
    p=cfg['frontend'];sr=int(p['sample_rate']);device=choose_device(cfg['runtime']['device']);mel=make_mel(cfg,device)
    table=load_recording_table(cfg['paths']['raw_shipsear']);xs=[];ys=[];rids=[];cis=[];files=[]
    dtype=torch.float32 if p['cache_dtype_shipsear']=='float32' else torch.float16
    for rec in tqdm(list(table.itertuples(index=False)),desc='ShipsEar cache'):
        x,orig=sf.read(rec.path,dtype='float32',always_2d=False);x=resample_mono(x,orig,sr);feat,n=clips_to_mel(x,sr,cfg,mel,device,dtype)
        if n<1:continue
        xs.append(feat);ys.extend([int(rec.label)]*n);rids.extend([int(rec.recording_id)]*n);cis.extend(range(n));files.extend([f'{rec.filename}::clip{i}' for i in range(n)])
    obj={'x':torch.cat(xs),'y':torch.tensor(ys).long(),'recording_id':torch.tensor(rids).long(),'clip_index':torch.tensor(cis).long(),'files':files,'class_names':list('ABCDE')}
    if len(ys)!=int(cfg['shipsear']['expected_total_clips']):raise RuntimeError(f'ShipsEar clip contract got {len(ys)}')
    torch.save(obj,out);print('ShipsEar cache ready',tuple(obj['x'].shape))

def read_unit(files,target_sr):
    parts=[]
    for f in files:
        x,sr=sf.read(f,dtype='float32',always_2d=False);parts.append(resample_mono(x,sr,target_sr))
    return np.concatenate(parts) if parts else np.zeros(0,np.float32)

def build_deepship(cfg,force=False):
    out=ROOT/'cache'/'deepship_power_allclips.pt';out.parent.mkdir(exist_ok=True)
    table=save_recording_table(cfg['paths']['raw_deepship'],ROOT/'cache'/'deepship_recording_table.csv')
    if len(table)!=int(cfg['deepship']['expected_recording_units']) or int(table.vessel_id.nunique())!=int(cfg['deepship']['expected_vessel_groups']):raise RuntimeError(f'DeepShip metadata contract mismatch: recordings={len(table)} vessels={table.vessel_id.nunique()}')
    if out.exists() and not force:
        o=torch.load(out,map_location='cpu',weights_only=False);print('DeepShip cache exists',tuple(o['x'].shape));return
    p=cfg['frontend'];sr=int(p['sample_rate']);device=choose_device(cfg['runtime']['device']);mel=make_mel(cfg,device);dtype=torch.float16 if p['cache_dtype_deepship']=='float16' else torch.float32
    xs=[];ys=[];rids=[];vids=[];cis=[];files=[]
    for rec in tqdm(list(table.itertuples(index=False)),desc='DeepShip cache'):
        wavs=json.loads(rec.source_files_json);x=read_unit(wavs,sr);feat,n=clips_to_mel(x,sr,cfg,mel,device,dtype)
        if n<1:continue
        xs.append(feat);ys.extend([int(rec.label)]*n);rids.extend([int(rec.recording_id)]*n);vids.extend([int(rec.vessel_id)]*n);cis.extend(range(n));files.extend([f'{rec.recording_key}::clip{i}' for i in range(n)])
    obj={'x':torch.cat(xs),'y':torch.tensor(ys).long(),'recording_id':torch.tensor(rids).long(),'vessel_id':torch.tensor(vids).long(),'clip_index':torch.tensor(cis).long(),'files':files,'class_names':cfg['deepship']['class_names']}
    torch.save(obj,out);print('DeepShip cache ready',tuple(obj['x'].shape),'recordings',len(set(rids)),'vessels',len(set(vids)))


def build_wolfset(cfg,force=False):
    out=ROOT/'cache'/'wolfset_power_allclips.pt';out.parent.mkdir(exist_ok=True)
    table=save_wolfset_recording_table(cfg['paths']['raw_wolfset'],ROOT/'cache'/'wolfset_recording_table.csv',main_group=cfg['wolfset']['main_group'])
    if len(table)!=int(cfg['wolfset']['expected_task_recordings']) or int(table.split_group_id.nunique())!=int(cfg['wolfset']['expected_configuration_groups']):raise RuntimeError(f'Wolfset-M4 metadata contract mismatch: recordings={len(table)} groups={table.split_group_id.nunique()}')
    if out.exists() and not force:
        o=torch.load(out,map_location='cpu',weights_only=False);print('Wolfset cache exists',tuple(o['x'].shape));return
    p=cfg['frontend'];sr=int(p['sample_rate']);device=choose_device(cfg['runtime']['device']);mel=make_mel(cfg,device);dtype=torch.float32 if p['cache_dtype_wolfset']=='float32' else torch.float16
    xs=[];ys=[];rids=[];gids=[];cis=[];files=[]
    for rec in tqdm(list(table.itertuples(index=False)),desc='Wolfset-M4 cache'):
        wavs=json.loads(rec.source_files_json);x=read_unit(wavs,sr);feat,n=clips_to_mel(x,sr,cfg,mel,device,dtype)
        if n<1:continue
        xs.append(feat);ys.extend([int(rec.label)]*n);rids.extend([int(rec.recording_id)]*n);gids.extend([int(rec.split_group_id)]*n);cis.extend(range(n));files.extend([f'{rec.recording_key}::clip{i}' for i in range(n)])
    obj={'x':torch.cat(xs),'y':torch.tensor(ys).long(),'recording_id':torch.tensor(rids).long(),'group_id':torch.tensor(gids).long(),'vessel_id':torch.tensor(gids).long(),'group_kind':'configuration','clip_index':torch.tensor(cis).long(),'files':files,'class_names':cfg['wolfset']['class_names']}
    torch.save(obj,out);print('Wolfset-M4 cache ready',tuple(obj['x'].shape),'recordings',len(set(rids)),'groups',len(set(gids)))

def classwise_group_split(y,group,train_frac,val_frac,seed):
    rng=np.random.default_rng(int(seed));tr=[];va=[];te=[]
    for cls in sorted(set(y.tolist())):
        gs=np.array(sorted(set(group[y==cls].tolist())),dtype=int);rng.shuffle(gs);n=len(gs);nte=max(1,int(round(n*(1-train_frac-val_frac))));nva=max(1,int(round(n*val_frac)))
        if nte+nva>=n:nva=max(1,n-nte-1)
        te.extend(gs[:nte]);va.extend(gs[nte:nte+nva]);tr.extend(gs[nte+nva:])
    return set(map(int,tr)),set(map(int,va)),set(map(int,te))

def build_manifests(cfg):
    for d in ['shipsear','deepship','wolfset']:(ROOT/'manifests'/d).mkdir(parents=True,exist_ok=True)
    so=torch.load(ROOT/'cache'/'shipsear_power_allclips.pt',map_location='cpu',weights_only=False);sy=so['y'].numpy();sr=so['recording_id'].numpy();idx=np.arange(len(sy));tids=set(sum([list(v) for v in cfg['shipsear']['fixed_test_ids'].values()],[]));te=idx[np.isin(sr,list(tids))];pool=idx[~np.isin(sr,list(tids))]
    if len(te)!=int(cfg['shipsear']['expected_test_clips']) or len(pool)!=int(cfg['shipsear']['expected_non_test_clips']):raise RuntimeError('ShipsEar split count mismatch')
    for seed in cfg['seeds']:
        tr,va=train_test_split(pool,test_size=float(cfg['shipsear']['validation_fraction_non_test']),random_state=int(seed),shuffle=True,stratify=sy[pool])
        save_json({'seed':seed,'protocol':'fixed_recording_disjoint_test','train_indices':tr.tolist(),'val_indices':va.tolist(),'test_indices':te.tolist(),'test_recording_ids':sorted(set(map(int,sr[te])))},ROOT/'manifests'/'shipsear'/f'seed{seed}.json')
    do=torch.load(ROOT/'cache'/'deepship_power_allclips.pt',map_location='cpu',weights_only=False);dy=do['y'].numpy();dr=do['recording_id'].numpy();dv=do['vessel_id'].numpy();idx=np.arange(len(dy))
    for seed in cfg['seeds']:
        tg,vg,eg=classwise_group_split(dy,dv,float(cfg['deepship']['train_fraction_vessels']),float(cfg['deepship']['val_fraction_vessels']),seed);tr=idx[np.isin(dv,list(tg))];va=idx[np.isin(dv,list(vg))];te=idx[np.isin(dv,list(eg))]
        if set(dv[tr])&set(dv[va]) or set(dv[tr])&set(dv[te]) or set(dv[va])&set(dv[te]):raise RuntimeError('DeepShip vessel leakage')
        if set(dr[tr])&set(dr[va]) or set(dr[tr])&set(dr[te]) or set(dr[va])&set(dr[te]):raise RuntimeError('DeepShip recording leakage')
        save_json({'seed':seed,'protocol':'vessel_name_disjoint_repeated_holdout','train_indices':tr.tolist(),'val_indices':va.tolist(),'test_indices':te.tolist(),'train_vessel_ids':sorted(tg),'val_vessel_ids':sorted(vg),'test_vessel_ids':sorted(eg),'train_recording_ids':sorted(set(map(int,dr[tr]))),'val_recording_ids':sorted(set(map(int,dr[va]))),'test_recording_ids':sorted(set(map(int,dr[te])))},ROOT/'manifests'/'deepship'/f'seed{seed}.json')
    wo=torch.load(ROOT/'cache'/'wolfset_power_allclips.pt',map_location='cpu',weights_only=False);wy=wo['y'].numpy();wr=wo['recording_id'].numpy();wg=wo['group_id'].numpy();idx=np.arange(len(wy))
    for seed in cfg['seeds']:
        tg,vg,eg=classwise_group_split(wy,wg,float(cfg['wolfset']['train_fraction_groups']),float(cfg['wolfset']['val_fraction_groups']),seed);tr=idx[np.isin(wg,list(tg))];va=idx[np.isin(wg,list(vg))];te=idx[np.isin(wg,list(eg))]
        if set(wg[tr])&set(wg[va]) or set(wg[tr])&set(wg[te]) or set(wg[va])&set(wg[te]):raise RuntimeError('Wolfset configuration leakage')
        if set(wr[tr])&set(wr[va]) or set(wr[tr])&set(wr[te]) or set(wr[va])&set(wr[te]):raise RuntimeError('Wolfset recording leakage')
        save_json({'seed':seed,'protocol':'configuration_disjoint_repeated_holdout','group_kind':'configuration','train_indices':tr.tolist(),'val_indices':va.tolist(),'test_indices':te.tolist(),'train_group_ids':sorted(tg),'val_group_ids':sorted(vg),'test_group_ids':sorted(eg),'train_recording_ids':sorted(set(map(int,wr[tr]))),'val_recording_ids':sorted(set(map(int,wr[va]))),'test_recording_ids':sorted(set(map(int,wr[te])))},ROOT/'manifests'/'wolfset'/f'seed{seed}.json')
    print('Manifests ready for seeds',cfg['seeds'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--force-cache',action='store_true');ap.add_argument('--dataset',choices=['all','shipsear','deepship','wolfset'],default='all');a=ap.parse_args();cfg=load_cfg()
    if a.dataset in ('all','shipsear'):build_shipsear(cfg,a.force_cache)
    if a.dataset in ('all','deepship'):build_deepship(cfg,a.force_cache)
    if a.dataset in ('all','wolfset'):build_wolfset(cfg,a.force_cache)
    if a.dataset=='all':build_manifests(cfg)
    else:
        needed=[ROOT/'cache'/'shipsear_power_allclips.pt',ROOT/'cache'/'deepship_power_allclips.pt',ROOT/'cache'/'wolfset_power_allclips.pt']
        if all(q.exists() for q in needed): build_manifests(cfg)
        else: print(f'{a.dataset} cache built; run --dataset all once all raw datasets are available to generate unified manifests')
if __name__=='__main__':main()
