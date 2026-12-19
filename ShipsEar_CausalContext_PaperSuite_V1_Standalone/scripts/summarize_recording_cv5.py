#!/usr/bin/env python3
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import save_json
from paper_common import save_csv
rows=[]
for fold in range(5):
 p=ROOT/'outputs'/'recording_cv5'/f'fold{fold}'/'eval.json'
 if not p.exists():continue
 o=json.loads(p.read_text());rows.append({'fold':fold,'acc3_pct':100*o['m3']['accuracy'],'f1_3_pct':100*o['m3']['macro_f1'],'acc30_pct':100*o['m30']['accuracy'],'f1_30_pct':100*o['m30']['macro_f1'],'fair_gain_pp':o['gain_pp'],'n_full30':o['n_full30']})
if len(rows)!=5:raise SystemExit(f'need 5 folds, got {len(rows)}')
s={'acc3_mean_pct':np.mean([x['acc3_pct'] for x in rows]),'acc3_std_pct':np.std([x['acc3_pct'] for x in rows],ddof=1),'acc30_mean_pct':np.mean([x['acc30_pct'] for x in rows]),'acc30_std_pct':np.std([x['acc30_pct'] for x in rows],ddof=1),'gain_mean_pp':np.mean([x['fair_gain_pp'] for x in rows]),'gain_std_pp':np.std([x['fair_gain_pp'] for x in rows],ddof=1)};save_csv(ROOT/'paper_tables'/'table_recording_cv5.csv',rows);save_json(s,ROOT/'reports'/'recording_cv5_summary.json');print(s)
