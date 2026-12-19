#!/usr/bin/env python3
from pathlib import Path
import pandas as pd,numpy as np
ROOT=Path(__file__).resolve().parents[1]

def get(rel1,rel2):
    p=ROOT/rel1
    return p if p.exists() else ROOT/rel2

def main():
    br=get('paper_tables/reused/eswa_extra/table_same_protocol_baseline_runs_nomobilenet.csv','existing_results/eswa_extra/table_same_protocol_baseline_runs_nomobilenet.csv')
    df=pd.read_csv(br);rows=[]
    for (ds,m),g in df.groupby(['dataset','model']):
        rows.append({'dataset':ds,'model':m,'n_seeds':len(g),'params':int(g.params.iloc[0]),'macs_m':g.approx_macs_3s.iloc[0]/1e6,
                     'all_test_3s_acc_mean':100*g.acc_3s.mean(),'all_test_3s_acc_std':100*g.acc_3s.std(ddof=1),
                     'paired_first3s_acc_mean':100*g.ctx_acc_3s.mean(),'paired_first3s_acc_std':100*g.ctx_acc_3s.std(ddof=1),
                     'paired_30s_acc_mean':100*g.acc_30s.mean(),'paired_30s_acc_std':100*g.acc_30s.std(ddof=1),
                     'paired_30s_f1_mean':100*g.f1_30s.mean(),'paired_30s_f1_std':100*g.f1_30s.std(ddof=1),
                     'paired_gain_pp_mean':g.gain_30_minus_ctx3_pp.mean(),'paired_gain_pp_std':g.gain_30_minus_ctx3_pp.std(ddof=1)})
    pd.DataFrame(rows).to_csv(ROOT/'paper_tables'/'table2_reviewer_safe.csv',index=False)
    # Aggregation 30-s comparison: reuse existing summaries, no inference.
    agg=[];ctx=[];offs=[];cv=[]
    for ds in ['shipsear','deepship','wolfset']:
        live=ROOT/'paper_tables'/'reused'/ds; snap=ROOT/'existing_results'/ds
        def pick(fn):
            a=live/fn; return a if a.exists() else snap/fn
        p=pick('table_aggregation_ablation_summary.csv')
        if p.exists():
            q=pd.read_csv(p);q=q[q.seconds==30].copy();q.insert(0,'dataset',ds);agg.append(q)
        p=pick('table_context_curve_10seed.csv')
        if p.exists():q=pd.read_csv(p);q.insert(0,'dataset',ds);ctx.append(q)
        p=pick('table_start_offset_summary.csv')
        if p.exists():q=pd.read_csv(p);q.insert(0,'dataset',ds);offs.append(q)
        for fn in ['table_recording_cv5.csv','table_vessel_cv5.csv','table_configuration_cv5.csv']:
            p=pick(fn)
            if p.exists():q=pd.read_csv(p);q.insert(0,'dataset',ds);cv.append(q);break
    if agg:pd.concat(agg,ignore_index=True).to_csv(ROOT/'paper_tables'/'table_aggregation_30s_existing.csv',index=False)
    if ctx:pd.concat(ctx,ignore_index=True).to_csv(ROOT/'paper_tables'/'table_context_curve_existing.csv',index=False)
    if offs:pd.concat(offs,ignore_index=True).to_csv(ROOT/'paper_tables'/'table_start_offset_existing.csv',index=False)
    if cv:pd.concat(cv,ignore_index=True,sort=False).to_csv(ROOT/'paper_tables'/'table_group_cv5_existing.csv',index=False)
    print('Built reviewer-safe tables without retraining.')
if __name__=='__main__':main()
