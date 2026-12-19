#!/usr/bin/env python3
from pathlib import Path
import sys,numpy as np,pandas as pd
from scipy import stats
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=ROOT/'paper_tables'/'table_component_ablation_runs.csv'
    if not p.exists():raise SystemExit('Run train_component_ablation.py first')
    df=pd.read_csv(p);metrics=['all3_acc_pct','all3_f1_pct','paired3_acc_pct','acc30_pct','f1_30_pct','gain_pp'];rows=[]
    for v,g in df.groupby('variant'):
        r={'variant':v,'n_seeds':len(g)}
        for m in metrics:r[m+'_mean']=g[m].mean();r[m+'_std']=g[m].std(ddof=1) if len(g)>1 else 0.0
        rows.append(r)
    sm=pd.DataFrame(rows);sm.to_csv(ROOT/'paper_tables'/'table_component_ablation_summary.csv',index=False)
    paired=[];base='context_full'
    if base in set(df.variant):
        b=df[df.variant==base].set_index('seed')
        for v in sorted(set(df.variant)-{base}):
            q=df[df.variant==v].set_index('seed');ids=sorted(set(b.index)&set(q.index))
            for m in ['all3_acc_pct','acc30_pct','f1_30_pct']:
                d=(q.loc[ids,m]-b.loc[ids,m]).to_numpy(float);tt=stats.ttest_rel(q.loc[ids,m],b.loc[ids,m]).pvalue if len(ids)>=2 else np.nan
                paired.append({'variant_vs_context_full':v,'metric':m,'n':len(ids),'mean_diff_pp':d.mean() if len(d) else np.nan,'std_diff_pp':d.std(ddof=1) if len(d)>1 else 0.0,'paired_t_p':tt})
    pd.DataFrame(paired).to_csv(ROOT/'paper_tables'/'table_component_ablation_paired.csv',index=False)
    lines=['# WJCT component attribution ablation','',f'Seeds present: {sorted(df.seed.unique().tolist())}.','', 'The fair baseline `context_full` uses the same context-window sampler and validation rule as all other trainable variants.','']
    lines+=['|Variant|N|3s Acc|30s Acc|30s F1|Context gain|','|---|---:|---:|---:|---:|---:|']
    for _,r in sm.sort_values('variant').iterrows():lines.append(f"|{r.variant}|{int(r.n_seeds)}|{r.all3_acc_pct_mean:.2f}±{r.all3_acc_pct_std:.2f}|{r.acc30_pct_mean:.2f}±{r.acc30_pct_std:.2f}|{r.f1_30_pct_mean:.2f}±{r.f1_30_pct_std:.2f}|{r.gain_pp_mean:.2f}±{r.gain_pp_std:.2f}|")
    (ROOT/'reports'/'COMPONENT_ABLATION_REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
if __name__=='__main__':main()
