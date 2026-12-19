#!/usr/bin/env python3
from __future__ import annotations
import json, math, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import ttest_rel, wilcoxon, t as student_t
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg


def collect(pattern):
    rows=[]
    for p in sorted(ROOT.glob(pattern)):
        try:
            d=json.loads(p.read_text());r=d.get('row',{}).copy();r['_file']=str(p);rows.append(r)
        except Exception as e:print('WARN',p,e)
    return pd.DataFrame(rows)


def mean_std(x):
    x=pd.to_numeric(x,errors='coerce').dropna().to_numpy(float)
    return (float(np.mean(x)),float(np.std(x,ddof=1)) if len(x)>1 else 0.0,len(x)) if len(x) else (float('nan'),float('nan'),0)


def holm(pvals):
    p=np.asarray(pvals,float);adj=np.full(len(p),np.nan);valid=np.where(np.isfinite(p))[0]
    if not len(valid):return adj
    q=p[valid];order=np.argsort(q);running=0.0;m=len(q)
    for rank,pos in enumerate(order):
        v=min(1.0,(m-rank)*q[pos]);running=max(running,v);adj[valid[pos]]=running
    return adj


def paired_stats(a,b,confidence=.95):
    a=np.asarray(a,float);b=np.asarray(b,float);mask=np.isfinite(a)&np.isfinite(b);a=a[mask];b=b[mask];d=a-b;n=len(d)
    tm=float(ttest_rel(a,b).pvalue) if n>1 else float('nan')
    try:wp=float(wilcoxon(a,b,zero_method='wilcox').pvalue) if n>1 and np.any(d!=0) else float('nan')
    except Exception:wp=float('nan')
    sd=float(d.std(ddof=1)) if n>1 else 0.0;dz=float(d.mean()/(sd+1e-12)) if n>1 else float('nan')
    if n>1:
        half=float(student_t.ppf((1+confidence)/2,n-1)*sd/math.sqrt(n));lo=float(d.mean()-half);hi=float(d.mean()+half)
    else:lo=hi=float('nan')
    return {'n':n,'delta_mean':float(d.mean()) if n else float('nan'),'delta_std':sd,'delta_ci_low':lo,'delta_ci_high':hi,'t_p':tm,'wilcoxon_p':wp,'cohen_dz':dz,'wins':int((d>0).sum()),'ties':int((d==0).sum()),'losses':int((d<0).sum())}


def component_tables(cfg):
    df=collect('outputs/component_ablation/seed*/*/eval.json')
    if df.empty:return None
    df=df.sort_values(['variant','seed']);df.to_csv(ROOT/'paper_tables'/'table_component_ablation_10seed_runs.csv',index=False)
    metrics=['all3_acc_pct','all3_f1_pct','paired3_acc_pct','paired3_f1_pct','acc30_pct','f1_30_pct','gain_pp','train_seconds','peak_train_gpu_mb'];rows=[]
    for v,g in df.groupby('variant'):
        r={'variant':v,'n_seeds':len(g)}
        for m in metrics:
            mu,sd,n=mean_std(g[m]);r[m+'_mean']=mu;r[m+'_std']=sd
        rows.append(r)
    pd.DataFrame(rows).to_csv(ROOT/'paper_tables'/'table_component_ablation_10seed_summary.csv',index=False)
    base=df[df.variant=='context_full'].set_index('seed');tests=[]
    for v in ['full_bag','mean_jk_bag','worst_jk_bag']:
        q=df[df.variant==v].set_index('seed');common=sorted(set(base.index)&set(q.index))
        for m in ['all3_acc_pct','all3_f1_pct','acc30_pct','f1_30_pct']:
            if common:tests.append({'comparison':f'{v}-context_full','endpoint':m,**paired_stats(q.loc[common,m],base.loc[common,m],float(cfg['statistics']['confidence']))})
    if tests:
        adj=holm([r['t_p'] for r in tests])
        for r,p in zip(tests,adj):r['holm_t_p']=p
        pd.DataFrame(tests).to_csv(ROOT/'paper_tables'/'table_component_ablation_10seed_paired.csv',index=False)
    return df


def modern_tables(cfg,component):
    df=collect('outputs/modern_baselines/*/*/seed*/eval.json')
    if component is not None and not component.empty:
        t=component[component.variant=='worst_jk_bag'].copy();t['dataset']='shipsear';t['model']='tmsr_wjct';df=pd.concat([df,t],ignore_index=True,sort=False)
    ref=collect('outputs/reference_tmsr/*/seed*/eval.json')
    if not ref.empty:df=pd.concat([df,ref],ignore_index=True,sort=False)
    if df.empty:return None
    # Dedupe by dataset/model/seed, preferring rows with real eval files in this suite.
    df=df.sort_values(['dataset','model','seed']).drop_duplicates(['dataset','model','seed'],keep='last');df.to_csv(ROOT/'paper_tables'/'table_modern_same_protocol_runs.csv',index=False)
    mets=['all3_acc_pct','all3_f1_pct','paired3_acc_pct','paired3_f1_pct','acc30_pct','f1_30_pct','gain_pp'];rows=[]
    for (d,m),g in df.groupby(['dataset','model']):
        r={'dataset':d,'model':m,'n_seeds':len(g),'params_mean':float(pd.to_numeric(g.get('params',pd.Series(dtype=float)),errors='coerce').mean())}
        for x in mets:
            mu,sd,n=mean_std(g[x]);r[x+'_mean']=mu;r[x+'_std']=sd
        rows.append(r)
    sm=pd.DataFrame(rows);sm.to_csv(ROOT/'paper_tables'/'table_modern_same_protocol_summary.csv',index=False)
    tests=[]
    for d in sorted(df.dataset.dropna().unique()):
        tref=df[(df.dataset==d)&(df.model=='tmsr_wjct')].set_index('seed')
        if tref.empty:continue
        for m in ['uatfsn_reimpl','lhknet_reimpl']:
            q=df[(df.dataset==d)&(df.model==m)].set_index('seed');common=sorted(set(tref.index)&set(q.index))
            if len(common)<2:continue
            for ep in cfg['statistics']['endpoints']:
                tests.append({'dataset':d,'comparison':f'tmsr_wjct-{m}','endpoint':ep,**paired_stats(tref.loc[common,ep],q.loc[common,ep],float(cfg['statistics']['confidence']))})
    if tests:
        adj=holm([r['t_p'] for r in tests])
        for r,p in zip(tests,adj):r['holm_t_p']=p
        pd.DataFrame(tests).to_csv(ROOT/'paper_tables'/'table_modern_baseline_paired_stats.csv',index=False)
    trs=[]
    pats=['outputs/modern_baselines/*/*/seed*/eval.json','outputs/component_ablation/seed*/worst_jk_bag/eval.json','outputs/reference_tmsr/*/seed*/eval.json']
    for pat in pats:
        for p in sorted(ROOT.glob(pat)):
            d=json.loads(p.read_text());r=d['row'];dataset=r.get('dataset','shipsear');model=r.get('model','tmsr_wjct')
            if r.get('variant')=='worst_jk_bag':dataset='shipsear';model='tmsr_wjct'
            for q in d['eval'].get('trajectory',[]):trs.append({'dataset':dataset,'model':model,'seed':r['seed'],'seconds':q['seconds'],'acc_pct':100*q['accuracy'],'macro_f1_pct':100*q['macro_f1']})
    if trs:
        td=pd.DataFrame(trs).drop_duplicates(['dataset','model','seed','seconds']);td.to_csv(ROOT/'paper_tables'/'table_context_trajectory_modern_runs.csv',index=False)
        agg=td.groupby(['dataset','model','seconds']).agg(acc_mean=('acc_pct','mean'),acc_std=('acc_pct','std'),f1_mean=('macro_f1_pct','mean'),f1_std=('macro_f1_pct','std'),n=('seed','count')).reset_index();agg.to_csv(ROOT/'paper_tables'/'table_context_trajectory_modern_summary.csv',index=False)
    # Training resource summary for the recent reimplementations.
    mr=df[df.model.isin(['uatfsn_reimpl','lhknet_reimpl'])].copy();cost=[]
    if not mr.empty:
        for (d,m),g in mr.groupby(['dataset','model']):
            cost.append({'dataset':d,'model':m,'n':len(g),'train_seconds_mean':pd.to_numeric(g.train_seconds,errors='coerce').mean(),'train_seconds_std':pd.to_numeric(g.train_seconds,errors='coerce').std(),'peak_train_gpu_mb_mean':pd.to_numeric(g.peak_train_gpu_mb,errors='coerce').mean(),'best_epoch_mean':pd.to_numeric(g.best_epoch,errors='coerce').mean()})
        pd.DataFrame(cost).to_csv(ROOT/'paper_tables'/'table_modern_training_cost.csv',index=False)
    return df


def training_cost():
    df=collect('outputs/training_cost_audit/seed*/*/eval.json')
    if df.empty:return
    rows=[]
    for v,g in df.groupby('variant'):
        rows.append({'variant':v,'n':len(g),'train_seconds_mean':pd.to_numeric(g.train_seconds,errors='coerce').mean(),'train_seconds_std':pd.to_numeric(g.train_seconds,errors='coerce').std(),'peak_gpu_mb_mean':pd.to_numeric(g.peak_train_gpu_mb,errors='coerce').mean(),'best_epoch_mean':pd.to_numeric(g.best_epoch,errors='coerce').mean()})
    pd.DataFrame(rows).to_csv(ROOT/'paper_tables'/'table_training_cost_audit.csv',index=False)


def master_baseline_table(modern):
    oldp=ROOT/'existing_results'/'eswa_extra'/'table_same_protocol_baseline_summary_nomobilenet.csv'
    rows=[]
    if oldp.exists():
        old=pd.read_csv(oldp)
        for _,r in old.iterrows():
            rows.append({'dataset':r.dataset,'model':r.model,'source':'existing controlled baseline','n_seeds':r.n_seeds,'params':r.params,'macs_m':r.approx_macs_3s/1e6,'all3_acc_mean_pct':100*r.acc_3s_mean,'all3_acc_std_pct':100*r.acc_3s_std,'all3_f1_mean_pct':100*r.f1_3s_mean,'all3_f1_std_pct':100*r.f1_3s_std,'acc30_mean_pct':100*r.acc_30s_mean,'acc30_std_pct':100*r.acc_30s_std,'f1_30_mean_pct':100*r.f1_30s_mean,'f1_30_std_pct':100*r.f1_30s_std,'gain_mean_pp':r.context_gain_pp_mean,'gain_std_pp':r.context_gain_pp_std})
    if modern is not None and not modern.empty:
        for (d,m),g in modern[modern.model.isin(['uatfsn_reimpl','lhknet_reimpl'])].groupby(['dataset','model']):
            rows.append({'dataset':d,'model':m,'source':'new paper-guided reimplementation','n_seeds':len(g),'params':pd.to_numeric(g.params,errors='coerce').mean(),'macs_m':np.nan,'all3_acc_mean_pct':pd.to_numeric(g.all3_acc_pct,errors='coerce').mean(),'all3_acc_std_pct':pd.to_numeric(g.all3_acc_pct,errors='coerce').std(),'all3_f1_mean_pct':pd.to_numeric(g.all3_f1_pct,errors='coerce').mean(),'all3_f1_std_pct':pd.to_numeric(g.all3_f1_pct,errors='coerce').std(),'acc30_mean_pct':pd.to_numeric(g.acc30_pct,errors='coerce').mean(),'acc30_std_pct':pd.to_numeric(g.acc30_pct,errors='coerce').std(),'f1_30_mean_pct':pd.to_numeric(g.f1_30_pct,errors='coerce').mean(),'f1_30_std_pct':pd.to_numeric(g.f1_30_pct,errors='coerce').std(),'gain_mean_pp':pd.to_numeric(g.gain_pp,errors='coerce').mean(),'gain_std_pp':pd.to_numeric(g.gain_pp,errors='coerce').std()})
    if rows:
        df=pd.DataFrame(rows).sort_values(['dataset','model']);df.to_csv(ROOT/'paper_tables'/'table_same_protocol_master.csv',index=False)


def snapshot_index():
    rows=[];dst=ROOT/'paper_tables'/'existing';dst.mkdir(parents=True,exist_ok=True)
    for p in sorted((ROOT/'existing_results').rglob('*.csv')):
        rel=p.relative_to(ROOT/'existing_results');name='__'.join(rel.parts);target=dst/name;shutil.copy2(p,target);rows.append({'source':str(rel),'copied_to':str(target.relative_to(ROOT))})
    pd.DataFrame(rows).to_csv(ROOT/'paper_tables'/'existing_results_index.csv',index=False)


def latex_snippets():
    out=ROOT/'reports'/'LATEX_TABLE_SNIPPETS.md';parts=['# Auto-generated manuscript insertion guide\n']
    names=['table_same_protocol_master.csv','table_component_ablation_10seed_summary.csv','table_component_ablation_10seed_paired.csv','table_modern_same_protocol_summary.csv','table_modern_baseline_paired_stats.csv','table_training_cost_audit.csv','table_modern_training_cost.csv','table_hardware_benchmark.csv','table_calibration_summary.csv']
    for fn in names:
        p=ROOT/'paper_tables'/fn
        if p.exists():
            df=pd.read_csv(p);parts+=['\n## '+fn+'\n','```text\n'+df.to_string(index=False)+'\n```\n']
    out.write_text('\n'.join(parts),encoding='utf-8')


def main():
    cfg=load_cfg();(ROOT/'paper_tables').mkdir(exist_ok=True);(ROOT/'reports').mkdir(exist_ok=True);snapshot_index();comp=component_tables(cfg);modern=modern_tables(cfg,comp);training_cost();master_baseline_table(modern);latex_snippets();print('FINAL SUMMARY READY:',ROOT/'paper_tables')
if __name__=='__main__':main()
