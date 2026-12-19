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
 if p.exists():
  o=json.loads(p.read_text());m=o['metrics'];rows.append({'seed':seed,'accuracy_pct':100*m['accuracy'],'macro_f1_pct':100*m['macro_f1'],'recording_balanced_pct':100*m['recording_balanced_accuracy'],'train_test_recording_overlap_count':o['train_test_recording_overlap_count'],'train_test_vessel_overlap_count':o['train_test_vessel_overlap_count']})
summary={'n':len(rows),'accuracy_mean_pct':float(np.mean([r['accuracy_pct'] for r in rows])) if rows else None,'accuracy_std_pct':float(np.std([r['accuracy_pct'] for r in rows],ddof=1)) if len(rows)>1 else 0.0,'f1_mean_pct':float(np.mean([r['macro_f1_pct'] for r in rows])) if rows else None,'f1_std_pct':float(np.std([r['macro_f1_pct'] for r in rows],ddof=1)) if len(rows)>1 else 0.0,'mean_train_test_recording_overlap':float(np.mean([r['train_test_recording_overlap_count'] for r in rows])) if rows else None,'mean_train_test_vessel_overlap':float(np.mean([r['train_test_vessel_overlap_count'] for r in rows])) if rows else None,'warning':'Clip-random is a leakage-prone diagnostic. Do not compare it as if equivalent to vessel-disjoint primary evaluation.'};save_csv(ROOT/'paper_tables'/'table_segment_random_runs.csv',rows);save_json(summary,ROOT/'reports'/'segment_random_summary.json');print(json.dumps(summary,indent=2))
