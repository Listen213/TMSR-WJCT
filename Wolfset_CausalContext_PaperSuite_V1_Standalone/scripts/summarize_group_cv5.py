#!/usr/bin/env python3
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import save_json
from paper_common import save_csv
ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['configuration','recording'],required=True);a=ap.parse_args();rows=[]
for f in range(5):
 p=ROOT/'outputs'/f'{a.kind}_cv5'/f'fold{f}'/'eval.json'
 if not p.exists():continue
 o=json.loads(p.read_text());r={'fold':f,'test3_acc_pct':100*o['test3_allclips']['accuracy'],'test3_f1_pct':100*o['test3_allclips']['macro_f1'],'fair3_acc_pct':100*o['fair3_full30_subset']['accuracy'] if o['fair3_full30_subset'] else None,'fair30_acc_pct':100*o['fair30']['accuracy'] if o['fair30'] else None,'fair30_f1_pct':100*o['fair30']['macro_f1'] if o['fair30'] else None,'gain_pp':100*(o['fair30']['accuracy']-o['fair3_full30_subset']['accuracy']) if o['fair30'] else None,'n_full30':o['n_full30']};rows.append(r)
summary={'kind':a.kind,'folds':len(rows)}
for k in ['test3_acc_pct','test3_f1_pct','fair3_acc_pct','fair30_acc_pct','fair30_f1_pct','gain_pp']:
 v=np.array([r[k] for r in rows if r[k] is not None],float);summary[k]={'mean':float(v.mean()),'std':float(v.std(ddof=1)) if len(v)>1 else 0.0} if len(v) else None
save_csv(ROOT/'paper_tables'/f'table_{a.kind}_cv5.csv',rows);save_json(summary,ROOT/'reports'/f'{a.kind}_cv5_summary.json');print(json.dumps(summary,indent=2))
