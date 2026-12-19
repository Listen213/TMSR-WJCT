#!/usr/bin/env python3
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg
from data.wolfset_meta import discover_recordings, parse_name, classify_single_combustion
cfg=load_cfg(ROOT);raw=Path(cfg['paths']['raw_wolfset'])
all_wavs=sorted([p for p in raw.rglob('*') if p.is_file() and p.suffix.lower()=='.wav'])
print('Wolfset raw:',raw)
print('all WAVs=',len(all_wavs),'expected=',cfg['benchmark']['source_expected_wavs_total'])
if len(all_wavs)!=int(cfg['benchmark']['source_expected_wavs_total']):raise SystemExit('SOURCE CONTRACT FAIL: expected exactly 168 WAVs')
for name in ['Wolfset_Index.csv','Wolfset_Index.xlsx']:
 print(name,'=',(raw/name).exists())
df=discover_recordings(raw,main_group='configuration')
print('Wolfset-M4 selected recordings=',len(df),'configuration groups=',df.split_group_id.nunique(),'duration_h=',df.duration_s.sum()/3600)
for c in cfg['benchmark']['class_names']:
 q=df[df['class']==c]
 print(f'{c:14s} recordings={q.recording_id.nunique():3d} groups={q.split_group_id.nunique():3d} duration_h={q.duration_s.sum()/3600:.3f} min_s={q.duration_s.min():.1f} median_s={q.duration_s.median():.1f} >=30s={(q.duration_s>=30).sum()}')
 if q.split_group_id.nunique()<5:raise SystemExit(f'SOURCE CONTRACT FAIL: {c} has <5 configuration groups')
if (df.duration_s<3).any():raise SystemExit('SOURCE CONTRACT FAIL: selected recording shorter than 3 s')
print('selected recordings >=30s=',int((df.duration_s>=30).sum()),'/',len(df))
print('original sample rates:',sorted(df.sample_rate_original.unique().tolist()),'channels:',sorted(df.channels_original.unique().tolist()))
print('MAIN PROTOCOL READY: configuration-disjoint repeated holdout')
print('REPEAT LEAKAGE GUARD: xNN repeats share one base_config split group')
print('WOLFSET-M4 source audit complete.')
