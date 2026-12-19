#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from scipy.stats import ttest_rel,wilcoxon
from scripts.common import load_cfg,load_json,save_json

def get_wjct(dataset,p):
    o=load_json(p)
    m3=o['official_3s_encoder'] if dataset=='shipsear' else o['test_clips_3s'];m30=o['full30_same_subset']['cummean_30s'];f3=o['full30_same_subset']['first3s']
    return m3,f3,m30

def flat(prefix,m):
    if m is None:return {prefix+'accuracy':np.nan,prefix+'macro_f1':np.nan}
    return {prefix+'accuracy':float(m['accuracy']),prefix+'macro_f1':float(m['macro_f1'])}

def paired_stats(x,y,reps,seed):
    x=np.asarray(x,float);y=np.asarray(y,float);d=y-x;rng=np.random.default_rng(seed);boots=np.asarray([rng.choice(d,size=len(d),replace=True).mean() for _ in range(reps)])
    try:w=wilcoxon(y,x,zero_method='wilcox',alternative='two-sided')
    except Exception:w=type('O',(),{'statistic':np.nan,'pvalue':np.nan})()
    t=ttest_rel(y,x,nan_policy='omit');sd=np.std(d,ddof=1);dz=float(np.mean(d)/sd) if sd>0 else (float('inf') if np.mean(d)>0 else 0.0)
    return {'n':len(d),'ce_mean':float(np.mean(x)),'wjct_mean':float(np.mean(y)),'mean_diff_pp':float(100*np.mean(d)),'std_diff_pp':float(100*np.std(d,ddof=1)),'ci95_low_pp':float(100*np.quantile(boots,.025)),'ci95_high_pp':float(100*np.quantile(boots,.975)),'wins_wjct':int((d>0).sum()),'ties':int((d==0).sum()),'wins_ce':int((d<0).sum()),'paired_t_p':float(t.pvalue),'wilcoxon_p':float(w.pvalue),'cohen_dz':dz}

def main():
    cfg=load_cfg();rows=[];stats=[];seeds=cfg['experiments']['wjct_vs_ce']['seeds'];reps=int(cfg['statistics']['bootstrap_replicates']);bs=int(cfg['statistics']['seed'])
    for ds,spec in cfg['source_projects'].items():
      root=Path(spec['root'])
      for seed in seeds:
        cp=ROOT/'outputs'/'ce_multiseed'/ds/f'seed{seed}'/'eval.json';wp=root/spec['wjct_eval_pattern'].format(seed=seed)
        if not cp.exists() or not wp.exists():print('MISSING',ds,seed,cp if not cp.exists() else wp);continue
        ce=load_json(cp);w3,wf3,w30=get_wjct(ds,wp);row={'dataset':ds,'seed':seed}
        row.update(flat('ce_all3_',ce['all_test_3s']));row.update(flat('ce_ctx3_',ce['full30_same_subset']['first3s']));row.update(flat('ce_30_',ce['full30_same_subset']['cummean_30s']))
        row.update(flat('wjct_all3_',w3));row.update(flat('wjct_ctx3_',wf3));row.update(flat('wjct_30_',w30));rows.append(row)
      dd=[r for r in rows if r['dataset']==ds]
      for key,label in [('all3_accuracy','3s_accuracy'),('all3_macro_f1','3s_macro_f1'),('30_accuracy','30s_accuracy'),('30_macro_f1','30s_macro_f1')]:
        x=[r['ce_'+key] for r in dd];y=[r['wjct_'+key] for r in dd]
        if len(x)>=2:
            st=paired_stats(x,y,reps,bs+len(stats));st.update({'dataset':ds,'metric':label});stats.append(st)
    pd.DataFrame(rows).to_csv(ROOT/'paper_tables'/'table_wjct_vs_ce_10seed_runs.csv',index=False);pd.DataFrame(stats).to_csv(ROOT/'paper_tables'/'table_wjct_vs_ce_paired_stats.csv',index=False);save_json({'paired_statistics':stats},ROOT/'reports'/'wjct_vs_ce_paired.json')
    print(pd.DataFrame(stats).to_string(index=False))
if __name__=='__main__':main()
