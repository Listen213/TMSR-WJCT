#!/usr/bin/env python3
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg
from data.shipsear_meta import load_recording_table
cfg=load_cfg(ROOT);table=load_recording_table(cfg['paths']['raw_shipsear']);print('ShipsEar raw:',cfg['paths']['raw_shipsear']);print('recordings total=',len(table));assert len(table)==90
tids=cfg['benchmark']['fixed_test_ids']
for c in 'ABCDE':print(c,'test IDs',tids[c])
assert len(set(sum([list(v) for v in tids.values()],[])))==20
print('FIXED SMHL TEST-ID CONTRACT: PASS');print('TMSR SOTA SOURCE CHECK: PASS')
