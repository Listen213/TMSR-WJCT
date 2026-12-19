from __future__ import annotations
import csv, json, re
from pathlib import Path
from collections import defaultdict
import soundfile as sf
import pandas as pd

CLASS_NAMES=['Cargo','Passengership','Tanker','Tug']
CLASS_TO_IDX={c:i for i,c in enumerate(CLASS_NAMES)}
EXPECTED={'Cargo':110,'Passengership':193,'Tanker':240,'Tug':70}


def _norm_spaces(s:str)->str:
    return re.sub(r'\s+',' ',str(s).strip())


def normalize_vessel_name(s:str)->str:
    s=_norm_spaces(s).upper()
    s=re.sub(r'\s+\d{9}$','',s).strip()  # strip appended MMSI when present
    s=re.sub(r'[^A-Z0-9 ]+',' ',s)
    s=_norm_spaces(s)
    return s or 'UNKNOWN'


def parse_unit_id(name:str):
    p=Path(name); stem=p.stem
    if stem.isdigit(): return int(stem)
    m=re.search(r'-(\d+)$',stem)
    if m:return int(m.group(1))
    m=re.search(r'(\d+)$',stem)
    return int(m.group(1)) if m else None


def parse_date_from_name(name:str):
    m=re.search(r'(20\d{6})',Path(name).stem)
    return m.group(1) if m else None


def load_metafile(class_dir:Path):
    cands=[p for p in class_dir.iterdir() if p.is_file() and 'metafile' in p.name.lower()]
    if not cands: return []
    rows=[]
    with cands[0].open('r',encoding='utf-8',errors='ignore',newline='') as f:
        for raw in csv.reader(f):
            if not raw or not str(raw[0]).strip().lstrip('-').isdigit(): continue
            try: rid=int(str(raw[0]).strip())
            except: continue
            vessel=_norm_spaces(raw[2]) if len(raw)>2 else f'UNKNOWN_{rid}'
            date=_norm_spaces(raw[3]) if len(raw)>3 else ''
            time=_norm_spaces(raw[4]) if len(raw)>4 else ''
            try: duration=float(str(raw[5]).strip()) if len(raw)>5 and str(raw[5]).strip() else None
            except: duration=None
            rows.append({'local_id':rid,'vessel_name_raw':vessel,'vessel_name':normalize_vessel_name(vessel),'date':date,'time':time,'meta_duration_s':duration,'meta_file':str(cands[0])})
    return rows


def _unit_audio_files(unit:Path):
    if unit.is_file() and unit.suffix.lower()=='.wav': return [unit]
    if unit.is_dir(): return sorted([p for p in unit.rglob('*') if p.is_file() and p.suffix.lower()=='.wav'])
    return []


def _duration(files):
    total=0.0
    for p in files:
        try: total+=float(sf.info(str(p)).duration)
        except Exception: pass
    return total


def _choose_meta(unit:Path, candidates, dur):
    uid=parse_unit_id(unit.name); date=parse_date_from_name(unit.name)
    pool=[r for r in candidates if uid is not None and r['local_id']==uid]
    if date:
        q=[r for r in pool if r.get('date')==date]
        if q:
            pool=q
        else:
            # Some distributed DeepShip folder names contain a shortened/truncated
            # trailing numeric token (for example a date plus an incomplete ID).
            # In that case the recording date is more trustworthy than the suffix.
            by_date=[r for r in candidates if r.get('date')==date]
            if by_date: pool=by_date
    if not pool and date:
        pool=[r for r in candidates if r.get('date')==date]
    if not pool: return None
    if len(pool)==1:return pool[0]
    # Duplicate numeric IDs exist in some distributed metafiles. Audio duration is a
    # robust secondary disambiguator when the directory name does not carry a date.
    withdur=[r for r in pool if r.get('meta_duration_s') is not None]
    if withdur:
        return min(withdur,key=lambda r:abs(float(r['meta_duration_s'])-float(dur)))
    return pool[0]


def discover_recordings(raw_root, strict_counts=False):
    root=Path(raw_root)
    if not root.exists(): raise FileNotFoundError(root)
    rows=[]; gid=0
    for cls in CLASS_NAMES:
        d=root/cls
        if not d.exists(): raise FileNotFoundError(d)
        meta=load_metafile(d)
        units=[]
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower()=='.wav': units.append(p)
            elif p.is_dir() and _unit_audio_files(p): units.append(p)
        for unit in units:
            files=_unit_audio_files(unit)
            if not files: continue
            dur=_duration(files)
            mr=_choose_meta(unit,meta,dur)
            uid=parse_unit_id(unit.name)
            date=parse_date_from_name(unit.name)
            if mr:
                vraw=mr['vessel_name_raw']; vname=mr['vessel_name']; mdate=mr.get('date',''); mdur=mr.get('meta_duration_s')
                local_id=mr['local_id']
            else:
                local_id=uid if uid is not None else len(rows)+1
                vraw=f'UNRESOLVED_{cls}_{local_id}_{date or unit.name}'
                vname=normalize_vessel_name(vraw); mdate=date or ''; mdur=None
            rows.append({
                'recording_id':gid,'recording_key':f'{cls}:{unit.name}','class':cls,'label':CLASS_TO_IDX[cls],
                'local_id':int(local_id),'unit_path':str(unit),'source_files_json':json.dumps([str(p) for p in files]),
                'vessel_name_raw':vraw,'vessel_name':vname,'date':mdate,'duration_s':dur,'meta_duration_s':mdur,
            }); gid+=1
    df=pd.DataFrame(rows)
    if df.empty: raise RuntimeError('No DeepShip WAV recording units discovered')
    # Vessel IDs are global but class-aware to avoid accidental same-name collision across labels.
    keys=sorted(set((r['class'],r['vessel_name']) for r in rows))
    vmap={k:i for i,k in enumerate(keys)}
    df['vessel_id']=[vmap[(r['class'],r['vessel_name'])] for r in rows]
    counts=df.groupby('class').recording_id.nunique().to_dict()
    if strict_counts and counts!=EXPECTED:
        raise RuntimeError(f'DeepShip recording counts mismatch: got {counts}, expected {EXPECTED}')
    return df.sort_values(['label','local_id','recording_id']).reset_index(drop=True)


def save_recording_table(raw_root,out_csv):
    df=discover_recordings(raw_root)
    p=Path(out_csv);p.parent.mkdir(parents=True,exist_ok=True);df.to_csv(p,index=False)
    return df
