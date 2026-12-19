from __future__ import annotations
import argparse
import gc
from pathlib import Path
import json
import os
import sys
import numpy as np
from .core import ROOT,FROZEN,read_json,save_json,check_ref,matches,METRICS,HORIZONS,evaluate_logits,contexts,array_sha,manifest_sha
from .paths import config,source,make_plan,project
from . import report

def status_line(s):
    print(s,flush=True)


def atomic_npz(path,**data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**data);tmp.replace(path)


def trajectory_phase(cfg,refs,plan,seeds,ds,device,out,tables,figs,workers):
    import torch
    from .runtime import DatasetBundle, NCLASSES, infer, from_npz, load_model, train
    data={};audit=[]
    batch=int(cfg["runtime"]["eval_batch_size"])
    for d in ds:
        spec=refs["datasets"][d];bundle=DatasetBundle(source(cfg,d),d,spec)
        data[d]={}
        for row in [r for r in plan if r["dataset"]==d]:
            s=row["seed"];r=spec["seeds"][str(s)]
            tr,va,te,sp,mh=bundle.split(s)
            nc=NCLASSES[d];g=contexts(te.rid,te.ci)
            context_hash=array_sha(te.indices[g],te.y[g[:,0]],te.rid[g],te.ci[g])
            if len(g)!=r["wjct"]["n_contexts"]:raise RuntimeError("Frozen full-context count mismatch")
            seed_dir=out/"trajectory"/d/f"seed{s}"
            # Old WJCT logits are sufficient; infer only if absent.
            # If a saved cache is stale, stop instead of using wrong test clips.
            if row["wjct_npz"]:
                z=from_npz(row["wjct_npz"],te,nc);wp=row["wjct_npz"];wa="reused_original_logits"
            else:
                wp=row["wjct_checkpoint"];model=load_model(wp,d,s,device);z=infer(model,te,device,batch,workers);del model;wa="reused_weight"
            we,ws=evaluate_logits(z,te.y,te.rid,te.ci,te.indices,nc)
            check_ref(we,r["wjct"],("all3","first","last"),f"{d}/seed{s}/WJCT")
            for t in HORIZONS:
                if any(abs(we["trajectory"][str(t)][m]-r["wjct"]["trajectory"][str(t)][m])>1e-8 for m in METRICS):
                    raise RuntimeError(f"Frozen WJCT trajectory drift: {d}/seed{s}/{t}s. Check weights/cache.")
            atomic_npz(seed_dir/"wjct_predictions.npz",**ws)
            # CE selection is predeclared per dataset; never pick based on favorable test performance.
            cp=row["ce_checkpoint"];training_audit=None
            if cp:
                model=load_model(cp,d,s,device);ca="reused_weight"
            else:
                cp=seed_dir/"retrained_ce"/"model.pth"
                model,training_audit=train(d,s,"ce_only",tr,va,spec,device,cp,mh);ca="retrained_or_resumed_missing_weight"
            # Resume inference results only if sample/weight metadata and fingerprints agree.
            # Inference is inexpensive; deliberately recompute from weights (no stochastic training).
            z=infer(model,te,device,batch,workers);del model
            ce,cs=evaluate_logits(z,te.y,te.rid,te.ci,te.indices,nc)
            if ce["context_id_sha256"]!=we["context_id_sha256"] or ce["context_id_sha256"]!=context_hash:
                raise RuntimeError("CE/WJCT context identity mismatch")
            if row["ce_cohort"]=="original":
                check_ref(ce,r["ce"],("all3","first","last"),f"{d}/seed{s}/original CE")
            elif row["ce_checkpoint"]:
                try:
                    check_ref(ce,r["robustness_ce"],("all3","last"),f"{d}/seed{s}/robustness CE")
                except RuntimeError:
                    # Exact successful replay archived in the reported full run; never relax the
                    # sample/manifest checks or label it as an original-CE endpoint match.
                    replay=read_json(ROOT/"references/robustness_replay_seed50.json")
                    verified=(d==replay["dataset"] and s==replay["seed"] and mh==replay["manifest_sha256"]
                              and row["ce_cohort"]==replay["cohort"]
                              and ce["context_id_sha256"]==replay["ce"]["context_id_sha256"]
                              and matches(ce,replay["ce"],("all3","last")))
                    if not verified: raise
                    status_line("[ARCHIVED REPLAY] DeepShip seed50 robustness CE: exact recorded replay verified")
            same=matches(ce,r["ce"],("all3","first","last"))
            atomic_npz(seed_dir/"ce_predictions.npz",**cs)
            ev={"dataset":d,"seed":s,"manifest_sha256":mh,"cohort":row["ce_cohort"],"ce":ce,"wjct":we,
                "ce_provenance":str(cp),"wjct_provenance":wp,"ce_action":ca,"wjct_action":wa,
                "ce_metrics_match_original_endpoints":same,"training_audit":training_audit,"split_audit":sp}
            save_json(seed_dir/"eval.json",ev)
            data[d][s]={"ce":ce,"wjct":we,"cohort":row["ce_cohort"]}
            audit.append({"dataset":d,"seed":s,"cohort":row["ce_cohort"],"ce_action":ca,"wjct_action":wa,
                          "ce_checkpoint":str(cp),"wjct_source":wp,"ce_matches_original_endpoints":same,
                          "manifest_sha256":mh,"context_sha256":context_hash,**sp})
            status_line(f"[TRAJECTORY] {d} seed{s}: CE {100*ce['first']['accuracy']:.2f}->{100*ce['last']['accuracy']:.2f}, WJCT {100*we['first']['accuracy']:.2f}->{100*we['last']['accuracy']:.2f}; original CE endpoints match={same}")
            if torch.cuda.is_available():torch.cuda.empty_cache()
        del bundle,tr,va,te;gc.collect()
    report.save_csv(audit,tables,"trajectory_provenance_audit.csv")
    return report.trajectories(data,tables,figs)


def factorial_phase(cfg,refs,seeds,device,out,tables,figs,mode,workers):
    import torch
    from .runtime import DatasetBundle,NCLASSES,train,infer
    d="shipsear"; spec=refs["datasets"][d];bundle=DatasetBundle(source(cfg,d),d,spec)
    records={};audits=[]
    for s in seeds:
        tr,va,te,sp,mh=bundle.split(s)
        g=contexts(te.rid,te.ci);context_hash=array_sha(te.indices[g],te.y[g[:,0]],te.rid[g],te.ci[g])
        # Archived official 10-seed component rows are the exact Table 11 evidence.
        # In fresh mode, train all four factor cells with the same initialization and sampler.
        old=refs["components"][str(s)]
        records[s]={}
        if mode=="reuse":
            # If the previous final experiment manifest is still present, verify its
            # exact index ordering before using its frozen result rows.
            final_mf=project(cfg,"final_project")/"manifests"/"shipsear"/f"seed{s}.json"
            if final_mf.is_file():
                if manifest_sha(read_json(final_mf))!=mh:
                    raise RuntimeError(f"Final component manifest differs from original: {final_mf}; run --factorial fresh in a new tag.")
                manifest_check="final_manifest_matches"
            else:
                manifest_check="final_manifest_unavailable; archived published rows"
            check_ref(old["worst_jk_bag"],spec["seeds"][str(s)]["wjct"],("all3","first","last"),f"archived Table 11 WJCT/seed{s}")
            for v in ("context_full","full_bag","worst_jk_bag","mean_jk_bag"):
                r=dict(old[v])
                if r["n_contexts"]!=len(g):raise RuntimeError("Archived component test context count mismatch")
                r["provenance"]="frozen_final_reviewer_archive:"+r["provenance"]
                records[s][v]=r
                audits.append({"seed":s,"variant":v,"action":"reuse_archived_eval","manifest_sha256":mh,
                               "n_contexts":len(g),"best_epoch":r.get("best_epoch"),"provenance":r["provenance"],
                               "init_identity":"not independently verified; inherited prior experiment","component_manifest_check":manifest_check})
            todo=["full_worst"]
        else:
            todo=["context_full","full_bag","full_worst","worst_jk_bag"]
        for v in todo:
            p=out/"factorial"/mode/f"seed{s}"/v
            model,training_audit=train(d,s,v,tr,va,spec,device,p/"model.pth",mh)
            z=infer(model,te,device,int(cfg["runtime"]["eval_batch_size"]),workers);del model
            r,preds=evaluate_logits(z,te.y,te.rid,te.ci,te.indices,NCLASSES[d])
            if r["context_id_sha256"]!=context_hash:raise RuntimeError("Context identity mismatch")
            r["provenance"]=str(p/"model.pth");records[s][v]=r
            atomic_npz(p/"predictions.npz",**preds)
            save_json(p/"eval.json",{"result":r,"training_audit":training_audit,"split_audit":sp,"manifest_sha256":mh})
            audits.append({"seed":s,"variant":v,"action":"trained_or_resumed_new","manifest_sha256":mh,"n_contexts":len(g),
                           "context_sha256":context_hash,"best_epoch":training_audit["best_epoch"],
                           "actual_optimizer_steps":training_audit["actual_optimizer_steps"],
                           "max_optimizer_steps":training_audit["max_optimizer_steps"],"provenance":r["provenance"],
                           "init_identity":"seed reset before constructor",**(training_audit["sampler"] or {})})
            status_line(f"[FACTORIAL] seed{s} {v}: matched 30s Acc={100*r['last']['accuracy']:.2f}%, F1={100*r['last']['macro_f1']:.2f}%")
            if torch.cuda.is_available():torch.cuda.empty_cache()
    report.save_csv(audits,tables,"factorial_provenance_audit.csv")
    stats=report.factorial(records,tables,figs)
    save_json(out/"factorial"/mode/"complete.json",{"mode":mode,"seeds":seeds,"cells":{str(s):list(c) for s,c in records.items()}})
    return stats


def main():
    parser=argparse.ArgumentParser(description="Reviewer 1 comment 1, read-only source reuse")
    parser.add_argument("--phase",choices=["inventory","historical","trajectory","factorial","all"],default="all")
    parser.add_argument("--base",default=os.environ.get("AUTODL_ROOT"),help="Parent directory of existing projects")
    parser.add_argument("--datasets",nargs="+",choices=["shipsear","deepship","wolfset"])
    parser.add_argument("--seeds",nargs="+",type=int)
    parser.add_argument("--device",choices=["cuda","cpu"],default=None)
    parser.add_argument("--ce-cohort",choices=["auto","original","robustness"],default="auto")
    parser.add_argument("--train-missing-ce",action="store_true",help="Allow scratch CE only for missing robustness checkpoints")
    parser.add_argument("--factorial",choices=["reuse","fresh"],default="reuse",help="reuse 3 original factor cells + train Full+Worst; fresh trains 4 matched cells")
    parser.add_argument("--run-tag",default="official10",help="Separate output folder; different options must use unique tags")
    a=parser.parse_args()
    if not a.run_tag or not all(x.isalnum() or x in "_-" for x in a.run_tag):parser.error("run-tag: letters/digits/underscore/hyphen only")
    cfg=config(a.base);refs=read_json(FROZEN)
    ds=a.datasets or cfg["datasets"];seeds=a.seeds or cfg["seeds"]
    if len(set(ds))!=len(ds) or len(set(seeds))!=len(seeds) or not set(seeds)<=set(cfg["seeds"]):
        parser.error("Use unique datasets and seeds among 42–51")
    seeds=sorted(seeds)
    if a.run_tag=="official10" and (seeds!=cfg["seeds"] or ds!=cfg["datasets"]):
        parser.error("For subsets/smoke runs choose a distinct --run-tag, e.g. smoke48")
    out=ROOT/"outputs/r1_m1"/a.run_tag; tables=ROOT/"paper_tables/r1_m1"/a.run_tag
    figs=ROOT/"figures/r1_m1"/a.run_tag; reports=ROOT/"reports/r1_m1"/a.run_tag
    for p in (out,tables,figs,reports):p.mkdir(parents=True,exist_ok=True)
    plan=make_plan(cfg,ds,seeds,a.ce_cohort,a.train_missing_ce)
    save_json(reports/"inventory.json",plan);report.save_csv(plan,tables,"inventory.csv")
    status_line(f"R1-M1: phase={a.phase}; datasets={ds}; seeds={seeds}; factorial={a.factorial}")
    for r in plan:status_line(f"[INVENTORY] {r['dataset']} seed{r['seed']} CE={r['ce_action']} ({r['ce_cohort']}); WJCT={r['wjct_action']}")
    if a.phase=="inventory":return
    hist=report.historical(refs,ds,seeds,tables)
    for r in hist:
        status_line(f"[ARCHIVED GAINS] {r['dataset']} {r['metric']}: CE={r['ce_gain_mean_pp']:+.3f} pp; WJCT={r['wjct_gain_mean_pp']:+.3f} pp; difference={r['mean']:+.3f} pp")
    if a.phase=="historical":return
    # Guard existing output provenance against accidental mixing.
    run_cfg={"base":cfg["base"],"datasets":ds,"seeds":seeds,"ce_cohort":a.ce_cohort,
             "factorial":a.factorial,"allow_train_ce":a.train_missing_ce}
    config_path=out/"run_config.json"
    if config_path.exists() and read_json(config_path)!=run_cfg:
        raise RuntimeError(f"Different configuration already recorded in {out}; use another --run-tag.")
    if a.phase in ("trajectory","all"):
        miss=[r for r in plan if r["ce_action"]=="MISSING" or r["wjct_action"]=="MISSING" or not Path(r["manifest"]).is_file() or not Path(r["cache"]).is_file()]
        if miss:
            save_json(reports/"missing_inputs.json",miss)
            raise SystemExit(f"{len(miss)} seed/dataset inputs missing. Inspect inventory/missing_inputs.json. Restore source paths or explicitly permit --train-missing-ce if only CE absent. No training performed.")
    if a.phase in ("factorial","all") and "shipsear" not in ds:
        parser.error("The Table 11 factorial is ShipsEar; include shipsear or run --phase trajectory for other datasets")
    save_json(config_path,run_cfg)
    import torch
    torch.set_num_threads(int(cfg["runtime"]["cpu_threads"]))
    requested=a.device or cfg["runtime"]["device"]
    if requested=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not available. Activate original AutoDL PyTorch environment or pass --device cpu deliberately.")
    device=torch.device(requested)
    torch.backends.cudnn.deterministic=False
    # Same non-deterministic backend setting as the original recipe.
    workers=int(cfg["runtime"]["num_workers"])
    result={"historical":hist,"seeds":seeds,"datasets":ds,"factorial_mode":a.factorial,
            "scope_note":"Historical endpoints and new checkpoint trajectories are separate; the old sampler is preserved for parity."}
    if a.phase in ("trajectory","all"):
        result["trajectory"]=trajectory_phase(cfg,refs,plan,seeds,ds,device,out,tables,figs,workers)
    if a.phase in ("factorial","all"):
        result["factorial"]=factorial_phase(cfg,refs,seeds,device,out,tables,figs,a.factorial,workers)
    save_json(reports/("summary_"+a.phase+".json"),result)
    status_line(f"COMPLETE R1-M1 {a.phase}; tables={tables}; figures={figs}; reports={reports}")
if __name__=="__main__":main()
