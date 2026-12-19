from __future__ import annotations
import re
from pathlib import Path
import pandas as pd

OFFICIAL_TEST_IDS = {
    'A': {28, 74, 75, 94},
    'B': {26, 29, 51, 70},
    'C': {8, 10, 12, 14, 54, 62},
    'D': {19, 23, 25},
    'E': {83, 89, 91},
}
EXPECTED_RECORDINGS = {'A':17, 'B':19, 'C':30, 'D':12, 'E':12}
CLASS_TO_IDX = {c:i for i,c in enumerate('ABCDE')}


def recording_id(name: str) -> int:
    m = re.match(r'^(\d+)__', Path(name).name)
    if not m:
        raise ValueError(f'Cannot parse recording id from {name}')
    return int(m.group(1))


def _canon(s):
    s = str(s).strip().lower().replace('_',' ').replace('-',' ')
    return re.sub(r'\s+',' ',s)


def map_class(raw_type: str) -> str:
    s = _canon(raw_type)
    if any(k in s for k in ['noise','background','ambient','natural']): return 'E'
    if any(k in s for k in ['ro ro','roro','ocean liner']): return 'D'
    if 'passenger' in s: return 'C'
    if any(k in s for k in ['fishing','fishboat','fish boat','trawler','mussel','tug','dredger','dredge']): return 'A'
    if any(k in s for k in ['motorboat','motor boat','pilot','sailboat','sail boat','sailing']): return 'B'
    if 'liner' in s: return 'D'
    raise ValueError(f'Unmapped ShipsEar type: {raw_type}')


def load_recording_table(raw_root):
    raw_root = Path(raw_root)
    meta = raw_root/'shipsEarMeta_90.csv'
    if not meta.exists():
        raise FileNotFoundError(meta)
    df = pd.read_csv(meta)
    if 'filename' not in df.columns or 'type' not in df.columns:
        raise ValueError(f'Unexpected metadata columns: {list(df.columns)}')
    rows=[]
    for row in df.itertuples(index=False):
        fn = Path(str(row.filename)).name
        rid = recording_id(fn)
        cls = map_class(row.type)
        wav = raw_root/fn
        if not wav.exists(): raise FileNotFoundError(wav)
        rows.append({
            'recording_id': rid, 'filename': fn, 'path': str(wav),
            'class': cls, 'label': CLASS_TO_IDX[cls],
            'official_test': rid in OFFICIAL_TEST_IDS[cls],
        })
    out = pd.DataFrame(rows).sort_values('recording_id').reset_index(drop=True)
    counts = out.groupby('class').recording_id.nunique().to_dict()
    if counts != EXPECTED_RECORDINGS:
        raise ValueError(f'Class mapping mismatch: got {counts}, expected {EXPECTED_RECORDINGS}')
    if len(out) != 90 or out.recording_id.nunique() != 90:
        raise ValueError('Expected exactly 90 unique ShipsEar recordings')
    return out
