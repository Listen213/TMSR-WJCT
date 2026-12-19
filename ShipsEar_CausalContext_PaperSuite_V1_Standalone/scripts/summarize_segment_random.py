#!/usr/bin/env python3
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,save_json
from paper_common import save_csv
cfg=load_cfg(ROOT);rows=[]
for seed in cfg['segment_random']['seeds']:
 p=ROOT/'outputs'/'segment_random'/f'seed{seed}'/'eval.json'
 if not p.exists():continue
 o=json.loads(p.read_text());m=o['metrics'];rows.append({'seed':seed,'accuracy_pct':100*m['accuracy'],'macro_f1_pct':100*m['macro_f1'],'rb_pct':100*m['recording_balanced_accuracy'],'train_test_recording_overlap':o['recording_overlap']['train_test']})
if not rows:raise SystemExit('no segment-random results')
summary={'n':len(rows),'accuracy_mean_pct':float(np.mean([r['accuracy_pct'] for r in rows])),'accuracy_std_pct':float(np.std([r['accuracy_pct'] for r in rows],ddof=1)),'f1_mean_pct':float(np.mean([r['macro_f1_pct'] for r in rows])),'f1_std_pct':float(np.std([r['macro_f1_pct'] for r in rows],ddof=1)),'warning':'Segment-random is a leakage-prone diagnostic protocol and must never be compared as if equivalent to recording-disjoint official test.'};save_csv(ROOT/'paper_tables'/'table_segment_random_runs.csv',rows);save_json(summary,ROOT/'reports'/'segment_random_summary.json');print(summary)
