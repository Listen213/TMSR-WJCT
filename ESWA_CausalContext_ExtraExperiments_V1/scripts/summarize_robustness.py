#!/usr/bin/env python3
from __future__ import annotations
import argparse,sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import wilcoxon,ttest_rel
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.robustness_common import load_robust_cfg
from scripts.common import load_json

CONDS=[
 ('feature_missing.clean_3s','3s_clean','3s'),
 ('feature_missing.feature_drop_1q','3s_feature_drop_25pct','3s'),
 ('feature_missing.feature_drop_2q','3s_feature_drop_50pct','3s'),
 ('stream_missing.clean_30s','30s_clean','30s'),
 ('stream_missing.drop_1_chunks','30s_drop_1_chunk','30s'),
 ('stream_missing.drop_2_chunks','30s_drop_2_chunks','30s'),
 ('stream_missing.drop_3_chunks','30s_drop_3_chunks','30s'),
]

def dig(o,path):
    x=o
    for k in path.split('.'):x=x[k]
    return x

def paired(x,y,reps,seed):
    x=np.asarray(x,float);y=np.asarray(y,float);d=y-x;rng=np.random.default_rng(seed);boots=np.asarray([rng.choice(d,size=len(d),replace=True).mean() for _ in range(reps)])
    try:w=wilcoxon(y,x,zero_method='wilcox')
    except Exception:w=type('O',(),{'pvalue':np.nan})()
    t=ttest_rel(y,x,nan_policy='omit');sd=np.std(d,ddof=1)
    return {'n':len(d),'ce_mean':float(np.mean(x)),'wjct_mean':float(np.mean(y)),'delta_wjct_minus_ce_pp':float(100*np.mean(d)),
            'ci95_low_pp':float(100*np.quantile(boots,.025)),'ci95_high_pp':float(100*np.quantile(boots,.975)),
            'wins_wjct':int((d>0).sum()),'ties':int((d==0).sum()),'wins_ce':int((d<0).sum()),'paired_t_p':float(t.pvalue),'wilcoxon_p':float(w.pvalue),
            'cohen_dz':float(np.mean(d)/sd) if sd>0 else 0.0}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['core','full'],default='core');a=ap.parse_args();rc=load_robust_cfg();seeds=list(rc['seeds'][a.mode]);reps=int(rc['statistics']['bootstrap_replicates']);bs=int(rc['statistics']['seed'])
    runs=[];stats=[];degrad=[]
    for ds in ('shipsear','deepship','wolfset'):
      for seed in seeds:
        cp=ROOT/'outputs'/'wjct_robustness'/ds/f'seed{seed}'/'ce.json';wp=ROOT/'outputs'/'wjct_robustness'/ds/f'seed{seed}'/'wjct.json'
        if not(cp.exists() and wp.exists()):print('MISSING',ds,seed);continue
        ce=load_json(cp);wj=load_json(wp)
        row={'dataset':ds,'seed':seed}
        for path,label,fam in CONDS:
            cm=dig(ce,path);wm=dig(wj,path);row[f'ce_{label}_acc']=float(cm['accuracy']);row[f'wjct_{label}_acc']=float(wm['accuracy']);row[f'ce_{label}_f1']=float(cm['macro_f1']);row[f'wjct_{label}_f1']=float(wm['macro_f1'])
            if 'strict_robust_accuracy' in cm:row[f'ce_{label}_strict']=float(cm['strict_robust_accuracy']);row[f'wjct_{label}_strict']=float(wm['strict_robust_accuracy'])
        runs.append(row)
      dd=[r for r in runs if r['dataset']==ds]
      if not dd:continue
      for path,label,fam in CONDS:
        for met in ('acc','f1'):
            x=[r[f'ce_{label}_{met}'] for r in dd];y=[r[f'wjct_{label}_{met}'] for r in dd];st=paired(x,y,reps,bs+len(stats));st.update({'dataset':ds,'condition':label,'metric':'accuracy' if met=='acc' else 'macro_f1'});stats.append(st)
        if 'clean' not in label:
            clean='3s_clean' if fam=='3s' else '30s_clean'
            ce_deg=np.asarray([r[f'ce_{label}_acc']-r[f'ce_{clean}_acc'] for r in dd]);wj_deg=np.asarray([r[f'wjct_{label}_acc']-r[f'wjct_{clean}_acc'] for r in dd])
            adv=wj_deg-ce_deg
            try:p=float(wilcoxon(adv,zero_method='wilcox').pvalue)
            except Exception:p=float('nan')
            rng=np.random.default_rng(bs+777+len(degrad));boots=np.asarray([rng.choice(adv,size=len(adv),replace=True).mean() for _ in range(reps)])
            degrad.append({'dataset':ds,'condition':label,'n':len(adv),'ce_degradation_pp':float(100*ce_deg.mean()),'wjct_degradation_pp':float(100*wj_deg.mean()),
                           'robustness_advantage_pp':float(100*adv.mean()),'ci95_low_pp':float(100*np.quantile(boots,.025)),'ci95_high_pp':float(100*np.quantile(boots,.975)),'wilcoxon_p':p,
                           'interpretation':'positive advantage means WJCT loses less accuracy under corruption after subtracting its own clean baseline'})
    pt=ROOT/'paper_tables';pt.mkdir(exist_ok=True);rp=ROOT/'reports';rp.mkdir(exist_ok=True)
    pd.DataFrame(runs).to_csv(pt/f'table_wjct_robustness_{a.mode}_runs.csv',index=False);pd.DataFrame(stats).to_csv(pt/f'table_wjct_robustness_{a.mode}_paired.csv',index=False);pd.DataFrame(degrad).to_csv(pt/f'table_wjct_robustness_{a.mode}_degradation.csv',index=False)
    lines=['# WJCT Mechanism-Aligned Robustness Report','',f'Mode: **{a.mode}**; seeds requested: {seeds}.','',
           'Positive robustness advantage means WJCT degrades less than CE relative to each method’s own clean baseline. This is the preferred mechanism-level claim; raw corrupted accuracy alone can be confounded by clean-accuracy differences.','',
           '## Accuracy under corruption','']
    sdf=pd.DataFrame([x for x in stats if x['metric']=='accuracy'])
    if len(sdf):
        lines+=['|Dataset|Condition|CE|WJCT|Δ WJCT-CE (pp)|95% CI|W/T/L|Wilcoxon p|','|---|---|---:|---:|---:|---:|---:|---:|']
        for _,r in sdf.iterrows():lines.append(f"|{r.dataset}|{r.condition}|{100*r.ce_mean:.2f}%|{100*r.wjct_mean:.2f}%|{r.delta_wjct_minus_ce_pp:.2f}|[{r.ci95_low_pp:.2f}, {r.ci95_high_pp:.2f}]|{int(r.wins_wjct)}/{int(r.ties)}/{int(r.wins_ce)}|{r.wilcoxon_p:.4g}|")
    lines+=['','## Degradation-controlled robustness advantage','']
    ddf=pd.DataFrame(degrad)
    if len(ddf):
        lines+=['|Dataset|Condition|CE degradation|WJCT degradation|Advantage (pp)|95% CI|Wilcoxon p|','|---|---|---:|---:|---:|---:|---:|']
        for _,r in ddf.iterrows():lines.append(f"|{r.dataset}|{r.condition}|{r.ce_degradation_pp:.2f}|{r.wjct_degradation_pp:.2f}|{r.robustness_advantage_pp:.2f}|[{r.ci95_low_pp:.2f}, {r.ci95_high_pp:.2f}]|{r.wilcoxon_p:.4g}|")
    lines+=['','## Claim guardrail','','- Do not claim universal robustness from a positive mean alone. Report confidence intervals and paired tests.','- The 25%/50% feature-drop tests are the closest mechanistic match to WJCT because they remove temporal quarters after the shared backbone.','- Whole-chunk drop at 30 s tests the separate causal evidence-accumulation behavior and should not be described as identical to the training perturbation.']
    (rp/f'WJCT_ROBUSTNESS_{a.mode.upper()}_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(sdf.to_string(index=False));print('\nDEGRADATION CONTROLLED\n',ddf.to_string(index=False));print('\nREPORT',rp/f'WJCT_ROBUSTNESS_{a.mode.upper()}_REPORT.md')
if __name__=='__main__':main()
