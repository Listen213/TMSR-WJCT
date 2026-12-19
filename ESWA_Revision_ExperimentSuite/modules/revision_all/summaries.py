"""Consolidate per-seed results, without treating contexts as independent seeds."""
from pathlib import Path
import csv
import numpy as np
from collections import defaultdict
from modules.r1_m1.core import paired,holm
from .protocol import save_csv

def read(p):
    if not p.exists():return []
    with open(p,encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def group(rows,keys):
    d=defaultdict(list)
    for r in rows:d[tuple(r[k] for k in keys)].append(r)
    return d
def summarize_values(rows,keys,metrics,out):
    rr=[]
    for k,v in sorted(group(rows,keys).items()):
        for metric in metrics:
            x=[float(r[metric]) for r in v if r.get(metric) not in ("",None)]
            if x:
                rr.append({**dict(zip(keys,k)),"metric":metric,"n":len(x),"mean":float(np.mean(x)),"std":float(np.std(x,ddof=1)) if len(x)>1 else None,"median":float(np.median(x)),"min":min(x),"max":max(x)})
    if rr:save_csv(out,rr)
def summarize(tab):
    tab=Path(tab)
    pos=read(tab/"position_by_seed.csv");r=[]
    for k,rows in sorted(group(pos,["dataset","protocol","model","seed"]).items()):
        q={(x["rule"],int(x["seconds"])):x for x in rows}
        if len(q)!=20:continue
        for m in ("accuracy","macro_f1"):
            first=float(q["current_chunk",3][m]);last=float(q["current_chunk",30][m]);agg=float(q["cumulative_prefix",30][m])
            r.append({**dict(zip(["dataset","protocol","model","seed"],k)),"metric":m,"first3_pct":100*first,"final_chunk_pct":100*last,"cumulative30_pct":100*agg,"position_effect_pp":100*(last-first),"aggregation_over_final_pp":100*(agg-last),"total_gain_pp":100*(agg-first)})
    if r:
        save_csv(tab/"position_decomposition_seed.csv",r);stats=[]
        for k,rr in sorted(group(r,["dataset","protocol","model","metric"]).items()):
            for m in ("position_effect_pp","aggregation_over_final_pp","total_gain_pp"):
                stats.append({**dict(zip(["dataset","protocol","model","metric"],k)),"effect":m,**paired([float(x[m]) for x in rr])})
        save_csv(tab/"position_decomposition_paired.csv",holm(stats))
    gru=read(tab/"learned_aggregator_trajectory.csv");pairs=[]
    for k,rows in sorted(group(gru,["dataset","protocol","seconds"]).items()):
        by=group(rows,["seed"]);valid=[{r["aggregator"]:r for r in rs} for rs in by.values()]
        valid=[v for v in valid if set(v)=={"mean","gru"}]
        if valid:
            for m in ("accuracy","macro_f1"):
                pairs.append({**dict(zip(["dataset","protocol","seconds"],k)),"metric":m,**paired([100*(float(x["gru"][m])-float(x["mean"][m])) for x in valid])})
    if pairs:save_csv(tab/"learned_aggregator_paired.csv",holm(pairs))
    summarize_values(gru,["dataset","protocol","aggregator","seconds"],["accuracy","macro_f1","extra_parameters"],tab/"learned_aggregator_summary.csv")
    cal=read(tab/"calibration_by_seed.csv")
    summarize_values(cal,["dataset","protocol","model","split","calibration","seconds"],["ece","nll","brier","accuracy"],tab/"calibration_summary.csv")
    ps=[]
    for k,rows in sorted(group(cal,["dataset","protocol","model","split","seconds"]).items()):
        pairs0=[{r["calibration"]:r for r in rs} for rs in group(rows,["seed"]).values()]
        pairs0=[v for v in pairs0 if set(v)=={"raw","temperature"}]
        if pairs0:
            for m in ("ece","nll","brier"):
                ps.append({**dict(zip(["dataset","protocol","model","split","seconds"],k)),"metric":m,"effect":"temperature_minus_raw",**paired([float(v["temperature"][m])-float(v["raw"][m]) for v in pairs0])})
    if ps:save_csv(tab/"calibration_paired.csv",holm(ps))
    sel=read(tab/"early_exit_selected.csv")
    summarize_values(sel,["dataset","protocol","model","split","rule"],["accuracy","macro_f1","mean_seconds","early_fraction","threshold"],tab/"early_exit_selected_summary.csv")
    f=read(tab/"feature_deletion_metrics.csv")
    summarize_values(f,["model","protocol","condition","quarter"],["accuracy","macro_f1","strict_all_masks_accuracy","accuracy_change_pp"],tab/"feature_deletion_summary.csv")
    f=read(tab/"feature_deletion_agreement.csv")
    summarize_values(f,["model","protocol","comparison"],["prediction_agreement","mean_js_divergence","worst_quarter_agreement","mean_absolute_true_class_probability_diff"],tab/"feature_deletion_agreement_summary.csv")
    cv=read(tab/"cv5_strict_results.csv")
    summarize_values(cv,["cell"],["accuracy3","macro_f1_3","accuracy30","macro_f1_30"],tab/"cv5_strict_summary.csv")
    cp=[]
    for m in ("accuracy3","macro_f1_3","accuracy30","macro_f1_30"):
        pairs0=[{r["cell"]:r for r in rs} for rs in group(cv,["fold"]).values()]
        pairs0=[v for v in pairs0 if set(v)=={"ce","wjct"}]
        if pairs0:cp.append({"metric":m,"contrast":"wjct_minus_ce_pp",**paired([100*(float(v["wjct"][m])-float(v["ce"][m])) for v in pairs0])})
    if cp:save_csv(tab/"cv5_strict_paired.csv",holm(cp))
    wolf=[x for x in pos if x["dataset"]=="wolfset" and x["rule"]=="cumulative_prefix" and x["seconds"] in ("3","30")]
    summarize_values(wolf,["protocol","model","seconds"],["accuracy","macro_f1"],tab/"wolfset_median_range.csv")
