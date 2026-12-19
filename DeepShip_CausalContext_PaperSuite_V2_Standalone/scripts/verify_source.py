#!/usr/bin/env python3
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg
from data.deepship_meta import discover_recordings
cfg=load_cfg(ROOT);df=discover_recordings(cfg['paths']['raw_deepship']);print('DeepShip raw:',cfg['paths']['raw_deepship']);print('recordings total=',len(df),'distinct vessel-name groups=',df.vessel_id.nunique(),'duration_h=',df.duration_s.sum()/3600)
for c in cfg['benchmark']['class_names']:
 q=df[df['class']==c];print(f'{c:14s} recordings={q.recording_id.nunique():3d} vessels={q.vessel_id.nunique():3d} duration_h={q.duration_s.sum()/3600:.2f}')
expected=cfg['benchmark']['expected_recordings_by_class'];counts=df.groupby('class').recording_id.nunique().to_dict()
if counts!=expected: print('WARN recording counts differ from canonical metadata:',counts,'expected=',expected)
else: print('RECORDING COUNT CONTRACT: PASS')
unresolved=df[df.vessel_name_raw.astype(str).str.startswith('UNRESOLVED_')]
if len(unresolved):
 print('WARN unresolved metafile mappings=',len(unresolved));print(unresolved[['class','recording_key','local_id','duration_s']].head(20).to_string(index=False))
else: print('METAFILE VESSEL MAPPING: PASS')
print('DeepShip source audit complete.')
