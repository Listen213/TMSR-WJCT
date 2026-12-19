#!/usr/bin/env python3
from pathlib import Path
import csv,json
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
def readcsv(name):
 p=ROOT/'paper_tables'/name
 if not p.exists():return []
 with p.open(encoding='utf-8') as f:return list(csv.DictReader(f))
# Fig 1: context curve
r=readcsv('table_context_curve_10seed.csv')
if r:
 x=np.array([float(q['seconds']) for q in r]);y=np.array([float(q['acc_mean_pct']) for q in r]);e=np.array([float(q['acc_std_pct']) for q in r]);plt.figure(figsize=(7,4.5));plt.errorbar(x,y,yerr=e,marker='o',capsize=3);plt.axhline(70.31,linestyle='--',linewidth=1,label='SMHL published 3s 70.31');plt.xlabel('Causal observation duration (s)');plt.ylabel('Accuracy (%)');plt.xticks(x);plt.legend();plt.tight_layout();plt.savefig(FIG/'fig_context_curve.png',dpi=220);plt.savefig(FIG/'fig_context_curve.pdf');plt.close()
# Fig 2: aggregation 30s
r=readcsv('table_aggregation_ablation_summary.csv');q=[x for x in r if int(float(x['seconds']))==30]
if q:
 names=[x['method'] for x in q];y=[float(x['acc_mean_pct']) for x in q];e=[float(x['acc_std_pct']) for x in q];plt.figure(figsize=(9,4.8));plt.bar(np.arange(len(names)),y,yerr=e,capsize=3);plt.xticks(np.arange(len(names)),names,rotation=30,ha='right');plt.ylabel('30s Accuracy (%)');plt.tight_layout();plt.savefig(FIG/'fig_aggregation_ablation.png',dpi=220);plt.close()
# Fig 3: noise
r=readcsv('table_noise_summary.csv')
if r:
 plt.figure(figsize=(7,4.5))
 for kind in sorted(set(x['noise'] for x in r)):
  q=sorted([x for x in r if x['noise']==kind],key=lambda z:float(z['snr_db']),reverse=True);plt.plot([float(x['snr_db']) for x in q],[float(x['acc30_mean_pct']) for x in q],marker='o',label=kind)
 plt.xlabel('SNR (dB)');plt.ylabel('30s Accuracy (%)');plt.legend();plt.tight_layout();plt.savefig(FIG/'fig_noise_robustness.png',dpi=220);plt.close()
print('FIGURES READY in',FIG)
