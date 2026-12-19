from __future__ import annotations
import json, re
from pathlib import Path
import pandas as pd
import soundfile as sf

CLASS_NAMES=['Motor1_4p5HP','Motor2_18HP','Motor3_8HP','Motor4_3p6HP']
CLASS_TO_IDX={c:i for i,c in enumerate(CLASS_NAMES)}
# Official filename: XxxxxxTttNnn[ xNN ].wav
PAT=re.compile(r'^([AE])(\d{5})T(\d{2})N(\d{2})(?:x(\d{2}))?$',re.I)


def parse_name(path: Path):
    m=PAT.match(path.stem)
    if not m:
        return None
    typ=m.group(1).upper(); code=m.group(2); transient=int(m.group(3)); noise=int(m.group(4)); repeat=m.group(5)
    digits=[int(x) for x in code]
    base=f'{typ}{code}T{transient:02d}N{noise:02d}'
    return {'recording_type':typ,'target_code':code,'digits':digits,'transient_code':transient,'noise_code':noise,'repeat':repeat,'base_config':base}


def classify_single_combustion(parsed):
    if parsed is None or parsed['recording_type']!='A': return None
    d=parsed['digits']
    # Main task: exactly one active motor among M1..M4 and electric M5 absent.
    if d[4] != 0: return None
    active=[i for i,x in enumerate(d[:4]) if x!=0]
    if len(active)!=1: return None
    return active[0]


def discover_recordings(raw_root, main_group='configuration', strict_source_count=False):
    root=Path(raw_root)
    if not root.exists(): raise FileNotFoundError(root)
    wavs=sorted([p for p in root.rglob('*') if p.is_file() and p.suffix.lower()=='.wav'], key=lambda p:p.name.lower())
    if strict_source_count and len(wavs)!=168:
        raise RuntimeError(f'Wolfset source WAV count mismatch: got {len(wavs)}, expected 168')
    rows=[]
    for p in wavs:
        meta=parse_name(p)
        cls_idx=classify_single_combustion(meta)
        if cls_idx is None: continue
        info=sf.info(str(p))
        rows.append({
            'recording_key':p.name,
            'class':CLASS_NAMES[cls_idx],
            'label':cls_idx,
            'unit_path':str(p),
            'source_files_json':json.dumps([str(p)]),
            'duration_s':float(info.duration),
            'sample_rate_original':int(info.samplerate),
            'channels_original':int(info.channels),
            'target_code':meta['target_code'],
            'operating_value':meta['digits'][cls_idx],
            'transient_code':meta['transient_code'],
            'noise_code':meta['noise_code'],
            'repeat_suffix':meta['repeat'] or '',
            'base_config':meta['base_config'],
        })
    if not rows: raise RuntimeError('No Wolfset-M4 single-combustion-motor recordings discovered')
    df=pd.DataFrame(rows).sort_values(['label','base_config','recording_key']).reset_index(drop=True)
    df['recording_id']=range(len(df))
    main_group=str(main_group).strip().lower()
    if main_group!='configuration':
        raise ValueError('Wolfset main_group must be configuration')
    # Class-aware base configurations. Same xNN repeat is intentionally bound together.
    keys=sorted(set((int(r.label),str(r.base_config)) for r in df.itertuples(index=False)))
    gmap={k:i for i,k in enumerate(keys)}
    df['split_group_id']=[gmap[(int(r.label),str(r.base_config))] for r in df.itertuples(index=False)]
    df['split_group_kind']='configuration'
    # Compatibility aliases used by shared PaperSuite code. These are NOT vessel IDs.
    df['vessel_id']=df['split_group_id'].astype(int)
    df['group_id']=df['split_group_id'].astype(int)
    return df


def save_recording_table(raw_root,out_csv,main_group='configuration'):
    df=discover_recordings(raw_root,main_group=main_group)
    p=Path(out_csv);p.parent.mkdir(parents=True,exist_ok=True);df.to_csv(p,index=False)
    return df
