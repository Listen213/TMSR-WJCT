#!/usr/bin/env python3
from __future__ import annotations
import sys,json
from pathlib import Path
import numpy as np
from scipy import stats
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from utils import load_cfg,save_json
from paper_common import save_csv

def ms(x):return float(np.mean(x)),float(np.std(x,ddof=1))
def main():
 cfg=load_cfg(ROOT);seeds=list(map(int,cfg['benchmark']['seeds_10']));rows=[];curves={s:[] for s in cfg['reporting']['horizons_seconds']}
 for seed in seeds:
  p=ROOT/'outputs'/f'seed{seed}'/'streaming_official.json'
  if not p.exists():raise FileNotFoundError(p)
  o=json.loads(p.read_text());m3=o['official_3s_encoder'];f=o['full30_same_subset'];m30=f['cummean_30s']
  if m30 is None:raise RuntimeError(f'no full30 contexts seed {seed}')
  row={'seed':seed,'acc3':100*m3['accuracy'],'f1_3':100*m3['macro_f1'],'rb3':100*m3['recording_balanced_accuracy'],
       'acc30':100*m30['accuracy'],'f1_30':100*m30['macro_f1'],'rb30':100*m30['recording_balanced_accuracy'],
       'delta_acc':100*(m30['accuracy']-f['first3s']['accuracy']),'n_full30':f['n_contexts']}
  rows.append(row)
  for sec,mm in f['curve'].items():curves[int(sec)].append(100*mm['accuracy'])
 a3=np.array([r['acc3'] for r in rows]);a30=np.array([r['acc30'] for r in rows]);d=np.array([r['delta_acc'] for r in rows]);f3=np.array([r['f1_3'] for r in rows]);f30=np.array([r['f1_30'] for r in rows])
 t=stats.ttest_rel(a30,a3) # note different sample unit: official all clips vs full30 contexts; keep separate
 # paired fair subset from curve 3s -> 30s
 fair3=np.array(curves[3]);fair30=np.array(curves[30]);td=stats.ttest_rel(fair30,fair3);wd=stats.wilcoxon(fair30,fair3,alternative='greater')
 curve_summary={str(sec):{'mean':ms(v)[0],'std':ms(v)[1]} for sec,v in curves.items() if v}
 summary={
  'seeds':seeds,'n':len(rows),'paper_main_streamer':'cumlogit_mean',
  'official_3s_allclips_accuracy_pct':dict(zip(['mean','std'],ms(a3))),
  'official_3s_allclips_macro_f1_pct':dict(zip(['mean','std'],ms(f3))),
  'full30_same_subset_accuracy_pct':dict(zip(['mean','std'],ms(a30))),
  'full30_same_subset_macro_f1_pct':dict(zip(['mean','std'],ms(f30))),
  'fair_same_subset_delta_30s_minus_3s_pp':dict(zip(['mean','std'],ms(fair30-fair3))),
  'fair_same_subset_positive_runs':int(np.sum(fair30>fair3)),
  'fair_same_subset_paired_t_p':float(td.pvalue),
  'fair_same_subset_wilcoxon_greater_p':float(wd.pvalue),
  'horizon_accuracy_pct':curve_summary,
  'warning':'Do not compare full30 accuracy to SMHL 3s as same-context SOTA. Use numerical cross-context reference only.'
 }
 save_json(summary,ROOT/'reports'/'main_10seed_summary.json');save_csv(ROOT/'paper_tables'/'table_main_10seed_runs.csv',rows)
 save_csv(ROOT/'paper_tables'/'table_context_curve_10seed.csv',[{'seconds':s,'acc_mean_pct':curve_summary[str(s)]['mean'],'acc_std_pct':curve_summary[str(s)]['std']} for s in sorted(curves) if curves[s]])
 print('='*96);print('MAIN SHIPSEAR 10-SEED SUMMARY — fixed seeds 42..51')
 print('Official 3s all-clips Acc = %.2f ± %.2f | F1 = %.2f ± %.2f'%(*ms(a3),*ms(f3)))
 print('Full-30s same-subset CumMean Acc = %.2f ± %.2f | F1 = %.2f ± %.2f'%(*ms(a30),*ms(f30)))
 print('Fair same-subset 30s-3s gain = %.2f ± %.2f pp | positive=%d/%d | paired t p=%.4g | Wilcoxon one-sided p=%.4g'%(*ms(fair30-fair3),np.sum(fair30>fair3),len(rows),td.pvalue,wd.pvalue))
 print('='*96)
if __name__=='__main__':main()
