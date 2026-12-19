#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts.common import load_cfg,load_json

KEEP_MODELS={'resnet18','efficientnet_b0','crnn','tmsr_ce','tmsr_wjct'}

def main():
    cfg=load_cfg(); rows=[]
    for p in sorted((ROOT/'outputs'/'baselines').glob('*/*/seed*/eval.json')):
        o=load_json(p); name=o.get('model','')
        if name not in KEEP_MODELS or name=='tmsr_wjct':
            continue
        m3=o['all_test_3s']; m30=o['full30_same_subset']['cummean_30s']; f3=o['full30_same_subset']['first3s']
        rows.append({
            'dataset':o['dataset'],'model':name,'seed':o['seed'],'training':o.get('training','ce_only'),
            'params':o.get('params',np.nan),'approx_macs_3s':o.get('approx_macs_3s',np.nan),
            'latency_ms_batch1':o.get('latency_ms_batch1',np.nan),
            'acc_3s':m3['accuracy'],'f1_3s':m3['macro_f1'],
            'ctx_acc_3s':f3['accuracy'] if f3 else np.nan,
            'acc_30s':m30['accuracy'] if m30 else np.nan,'f1_30s':m30['macro_f1'] if m30 else np.nan,
            'gain_30_minus_ctx3_pp':100*((m30['accuracy']-f3['accuracy']) if (m30 and f3) else np.nan)
        })

    # Always add completed WJCT 10-seed results from source projects.
    for ds,spec in cfg['source_projects'].items():
        root=Path(spec['root'])
        for seed in cfg['experiments']['same_protocol_baselines']['full_seeds']:
            p=root/spec['wjct_eval_pattern'].format(seed=seed)
            if not p.exists():
                continue
            o=load_json(p)
            m3=o['official_3s_encoder'] if ds=='shipsear' else o['test_clips_3s']
            f3=o['full30_same_subset']['first3s']; m30=o['full30_same_subset']['cummean_30s']
            rows.append({
                'dataset':ds,'model':'tmsr_wjct','seed':seed,'training':'wjct',
                'params':o.get('encoder_params',np.nan),'approx_macs_3s':o.get('per3s_encoder_macs',np.nan),
                'latency_ms_batch1':np.nan,
                'acc_3s':m3['accuracy'],'f1_3s':m3['macro_f1'],
                'ctx_acc_3s':f3['accuracy'] if f3 else np.nan,
                'acc_30s':m30['accuracy'] if m30 else np.nan,'f1_30s':m30['macro_f1'] if m30 else np.nan,
                'gain_30_minus_ctx3_pp':100*((m30['accuracy']-f3['accuracy']) if (m30 and f3) else np.nan)
            })

    df=pd.DataFrame(rows)
    out_runs=ROOT/'paper_tables'/'table_same_protocol_baseline_runs_nomobilenet.csv'
    df.to_csv(out_runs,index=False)
    if df.empty:
        print('No baseline rows found'); return
    agg=[]
    for (ds,m),g in df.groupby(['dataset','model']):
        agg.append({
            'dataset':ds,'model':m,'n_seeds':len(g),
            'params':float(g['params'].dropna().median()) if g['params'].notna().any() else np.nan,
            'approx_macs_3s':float(g['approx_macs_3s'].dropna().median()) if g['approx_macs_3s'].notna().any() else np.nan,
            'latency_ms_batch1':float(g['latency_ms_batch1'].dropna().median()) if g['latency_ms_batch1'].notna().any() else np.nan,
            'acc_3s_mean':g.acc_3s.mean(),'acc_3s_std':g.acc_3s.std(ddof=1) if len(g)>1 else 0.,
            'f1_3s_mean':g.f1_3s.mean(),'f1_3s_std':g.f1_3s.std(ddof=1) if len(g)>1 else 0.,
            'acc_30s_mean':g.acc_30s.mean(),'acc_30s_std':g.acc_30s.std(ddof=1) if len(g)>1 else 0.,
            'f1_30s_mean':g.f1_30s.mean(),'f1_30s_std':g.f1_30s.std(ddof=1) if len(g)>1 else 0.,
            'context_gain_pp_mean':g.gain_30_minus_ctx3_pp.mean(),
            'context_gain_pp_std':g.gain_30_minus_ctx3_pp.std(ddof=1) if len(g)>1 else 0.
        })
    s=pd.DataFrame(agg).sort_values(['dataset','acc_30s_mean'],ascending=[True,False])
    out_sum=ROOT/'paper_tables'/'table_same_protocol_baseline_summary_nomobilenet.csv'
    s.to_csv(out_sum,index=False)
    print(s.to_string(index=False))
    print('SAVED',out_sum)

if __name__=='__main__': main()
