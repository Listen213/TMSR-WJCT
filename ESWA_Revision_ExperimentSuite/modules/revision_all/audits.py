from __future__ import annotations
from pathlib import Path
import csv,json,shutil,re
import numpy as np
from modules.r1_m1.core import paired,holm,save_json,metric,manifest_sha
from .protocol import save_csv,mmsi_from_row,assert_partition

def historical_pairs(refs,output):
    rows=[];effects=[]
    for d,spec in refs["datasets"].items():
        for s,r in spec["seeds"].items():
            for ep in ("all3","first","last"):
                for k in ("accuracy","macro_f1"):
                    a=100*r["ce"][ep][k];b=100*r["wjct"][ep][k]
                    rows.append({"dataset":d,"seed":int(s),"endpoint":ep,"metric":k,"CE_pct":a,"WJCT_pct":b,"difference_pp":b-a,"source":"original manuscript archived endpoints"})
        for ep in ("all3","first","last"):
            for k in ("accuracy","macro_f1"):
                rr=[r["difference_pp"] for r in rows if r["dataset"]==d and r["endpoint"]==ep and r["metric"]==k]
                effects.append({"dataset":d,"endpoint":ep,"metric":k,**paired(rr)})
    save_csv(output/"original_WJCT_CE_paired_seed.csv",rows);save_csv(output/"original_WJCT_CE_paired_stats.csv",holm(effects))

def strict_summary(evlist,out,expected_seeds):
    rows=[];table=[];effects=[];factor=[];checks=[]
    allcells=sorted(set(e["cell"] for e in evlist))
    lookup={(e["seed"],e["cell"]):e for e in evlist}
    for e in evlist:
        for choice,res in (("validation_selected",e["result"]),("fixed_final_step",e["audit"]["final_fixed_step_metrics"])):
            for metric_name in ("accuracy","macro_f1"):
                for ep in ("all3","first","last","gain"):
                    x=100*(res["last"][metric_name]-res["first"][metric_name]) if ep=="gain" else 100*res[ep][metric_name]
                    rows.append({"seed":e["seed"],"cell":e["cell"],"checkpoint":choice,"metric":metric_name,"endpoint":ep,"value_pct_or_pp":x,"params":e["audit"]["params"],"best_epoch":e["audit"]["best_epoch"],"actual_updates":e["audit"]["actual_optimizer_steps"]})
    if not rows:return
    save_csv(out/"strict_seed_results.csv",rows)
    keys=sorted(set((r["cell"],r["checkpoint"],r["metric"],r["endpoint"]) for r in rows))
    for cell,ch,met,ep in keys:
        xs=[r["value_pct_or_pp"] for r in rows if (r["cell"],r["checkpoint"],r["metric"],r["endpoint"])==(cell,ch,met,ep)]
        table.append({"cell":cell,"checkpoint":ch,"metric":met,"endpoint":ep,"n":len(xs),"mean":float(np.mean(xs)),"std":float(np.std(xs,ddof=1)) if len(xs)>1 else None,
                      "median":float(np.median(xs))})
    save_csv(out/"strict_summary.csv",table)
    pairs=[("wjct","ce"),("wjct","context_full"),("wjct","full_bag"),("wjct","full_worst"),("wjct","mean_jk_bag"),("wjct","head_mean"),("wjct","head_stats"),("uatfsn_full_bag","uatfsn_context_full"),("crnn_full_bag","crnn_context_full")]
    pairs += [("wjct",b) for b in ("crnn_ce","uatfsn_ce","lhk","resnet18","efficientnet_b0")]
    val={(r["seed"],r["cell"],r["checkpoint"],r["metric"],r["endpoint"]):r["value_pct_or_pp"] for r in rows}
    c4=("context_full","full_worst","full_bag","wjct")
    for s in expected_seeds:
        if not all((s,x) in lookup for x in c4):continue
        audits=[lookup[s,x]["audit"] for x in c4]
        check={"seed":s,"same_init":len(set(a["initial_state_sha256"] for a in audits))==1,"same_sampler":len(set(a["sample_schedule_sha256"] for a in audits))==1,"same_updates":len(set(a["actual_optimizer_steps"] for a in audits))==1,
               "same_manifest":len(set(lookup[s,x]["manifest_sha256"] for x in c4))==1}
        checks.append(check)
        if not all(v for k,v in check.items() if k!="seed"):raise RuntimeError(f"Factorial control failed: {check}")
    if checks:save_csv(out/"factorial_matched_budget_audit.csv",checks)
    for ch in ("validation_selected","fixed_final_step"):
        for met in ("accuracy","macro_f1"):
            for ep in ("all3","first","last","gain"):
                for a,b in pairs:
                    seeds=[s for s in expected_seeds if (s,a,ch,met,ep) in val and (s,b,ch,met,ep) in val]
                    if seeds:effects.append({"A":a,"B":b,"checkpoint":ch,"metric":met,"endpoint":ep,**paired([val[s,a,ch,met,ep]-val[s,b,ch,met,ep] for s in seeds])})
                for s in expected_seeds:
                    if all((s,c,ch,met,ep) in val for c in c4):
                        a,b,c,d=[val[s,k,ch,met,ep] for k in c4]
                        factor.append({"seed":s,"checkpoint":ch,"metric":met,"endpoint":ep,"interaction_pp":d-b-c+a,"worst_no_bag_pp":b-a,"worst_with_bag_pp":d-c,"bag_no_worst_pp":c-a,"bag_with_worst_pp":d-b})
    if effects:save_csv(out/"strict_paired_effects.csv",holm(effects))
    if factor:
        save_csv(out/"factorial_interaction_seed.csv",factor);stats=[]
        for ch,met,ep in sorted(set((r["checkpoint"],r["metric"],r["endpoint"]) for r in factor)):
            sel=[r for r in factor if (r["checkpoint"],r["metric"],r["endpoint"])==(ch,met,ep)]
            for k in ("interaction_pp","worst_no_bag_pp","worst_with_bag_pp","bag_no_worst_pp","bag_with_worst_pp"):
                stats.append({"checkpoint":ch,"metric":met,"endpoint":ep,"effect":k,**paired([r[k] for r in sel])})
        save_csv(out/"factorial_interaction_stats.csv",holm(stats))

def audit_mmsi(bundle,source_root,seeds,out):
    table=Path(source_root)/"cache/recording_table.csv"
    if not table.is_file():raise FileNotFoundError(table)
    with table.open(encoding="utf-8-sig",newline="") as f:rr=list(csv.DictReader(f))
    key={};details=[]
    for row in rr:
        rid=int(row["recording_id"]);mid,conflict=mmsi_from_row(row)
        name=str(row.get("vessel_name","")).strip().upper()
        if name.startswith(("UNRESOLVED","UNKNOWN")):name=""
        key[rid]=(mid,name,row.get("class",""))
        details.append({"recording_id":rid,"class":row.get("class"),"normalized_name":name,"raw_name":row.get("vessel_name_raw"),"mmsi_suffix_or_explicit":mid,"conflicting_mmsi":conflict})
    if not set(bundle.rid.tolist())<=set(key):raise RuntimeError("Recording table does not cover cached records")
    save_csv(out/"deepship_mmsi_recording_metadata.csv",details)
    rows=[];overlaps=[]
    for s in seeds:
        tr,va,te,sp,mh=bundle.split(s)
        recs={k:set(x.rid.tolist()) for k,x in (("train",tr),("val",va),("test",te))}
        for split,ids in recs.items():
            rows.append({"seed":s,"split":split,"recordings":len(ids),"mmsi_known_recordings":sum(key[r][0] is not None for r in ids),"normalized_name_known_recordings":sum(bool(key[r][1]) for r in ids)})
        for a,b in (("train","val"),("train","test"),("val","test")):
            for i,kind in ((0,"mmsi"),(1,"normalized_name_ignoring_class")):
                vaa={key[r][i] for r in recs[a] if key[r][i]};vbb={key[r][i] for r in recs[b] if key[r][i]}
                hit=sorted(vaa&vbb)
                overlaps.append({"seed":s,"split_pair":a+"-"+b,"identifier":kind,"n_overlapping":len(hit),"identifiers":";".join(hit)})
    save_csv(out/"deepship_mmsi_coverage.csv",rows);save_csv(out/"deepship_identifier_overlap.csv",overlaps)
    save_json(out/"deepship_mmsi_limitations.json",{"coverage_note":"Only explicit MMSI column in matched recording table or nine-digit suffix of vessel_name_raw; not inferred from class, filenames or dates. Missing IDs remain unknown. Name normalization ignores class for this audit, unlike original class-aware group IDs.","metadata_file":str(table),"n_records":len(rr),"mmsi_known":sum(x[0] is not None for x in key.values())})

def class_mapping(bundle,raw_root,out):
    p=Path(raw_root)/"shipsEarMeta_90.csv"
    if not p.exists():raise FileNotFoundError(p)
    with p.open(encoding="utf-8-sig",newline="") as f:rr=list(csv.DictReader(f))
    rows=[]
    for r in rr:
        rid=int(Path(r["filename"]).name.split("__")[0]);labs=np.unique(bundle.y[bundle.rid==rid]);assert len(labs)==1
        rows.append({"recording_id":rid,"raw_type":r["type"],"implemented_class":"ABCDE"[int(labs[0])],"test_recording":rid in __import__("modules.revision_all.protocol",fromlist=["FIXED"]).FIXED})
    if len(rows)!=90:raise RuntimeError("ShipsEar metadata count not 90")
    save_csv(out/"shipsear_class_mapping.csv",rows)
    counts=[]
    for typ,cl in sorted(set((r["raw_type"],r["implemented_class"]) for r in rows)):
        sel=[r for r in rows if (r["raw_type"],r["implemented_class"])==(typ,cl)]
        counts.append({"raw_type":typ,"implemented_class":cl,"recordings":len(sel),"test_recordings":sum(r["test_recording"] for r in sel)})
    save_csv(out/"shipsear_class_mapping_summary.csv",counts)

def wolfset_split_rows(bundle,te,z,nc,seed):
    pred=z.argmax(1);groups=bundle.group[te.indices];rows=[]
    for g in sorted(set(groups.tolist())):
        idx=np.flatnonzero(groups==g)
        rows.append({"seed":seed,"group":int(g),"n_recordings":len(set(te.rid[idx].tolist())),"label_ids":";".join(map(str,sorted(set(te.y[idx].tolist())))),**metric(te.y[idx],pred[idx],nc)})
    return rows
