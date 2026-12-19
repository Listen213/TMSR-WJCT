from __future__ import annotations
import argparse,sys,os,traceback,json,csv,shutil
from pathlib import Path
import numpy as np
from modules.r1_m1.core import ROOT,FROZEN,read_json,save_json,manifest_sha,metric,paired,holm
from modules.r1_m1.paths import config,source,wjct_weight,wjct_npz,robustness_ce
from .protocol import VERSION,strict_manifest,assert_partition,save_csv

TASKS=("strict","cv5","audit","position","feature","calibration","gru","hardware")
DEFAULT_CELLS=("ce","context_full","full_worst","full_bag","wjct","mean_jk_bag","head_mean","head_stats","uatfsn_ce","crnn_ce","crnn_context_full","crnn_full_bag","lhk")
EXTENDED=("uatfsn_context_full","uatfsn_full_bag","resnet18","efficientnet_b0")
DATASETS=("shipsear","deepship","wolfset")
def read_rows(p):
    with open(p,encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

class Jobs:
    def __init__(self,report):
        self.path=report/"jobs.json";self.states=read_json(self.path) if self.path.exists() else {}
    def run(self,key,sentinel,fn,always=False):
        sentinel=Path(sentinel)
        if not always and self.states.get(key,{}).get("state")=="done" and sentinel.exists():
            print("[DONE REUSED]",key,flush=True);return True
        print("[JOB]",key,flush=True)
        try:
            fn()
            if not sentinel.exists():raise RuntimeError(f"Missing completion evidence: {sentinel}")
            self.states[key]={"state":"done","artifact":str(sentinel.relative_to(ROOT))};ok=True
        except Exception as e:
            self.states[key]={"state":"failed","error":repr(e),"traceback":traceback.format_exc()};print("[JOB FAILED]",key,flush=True);traceback.print_exc();ok=False
        save_json(self.path,self.states);return ok

def main():
    p=argparse.ArgumentParser(description="ESWA all visible reviewer experiments; never overwrite R1-M1")
    p.add_argument("--base",default=os.getenv("AUTODL_ROOT"));p.add_argument("--run-tag",default="revision_v1")
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS));p.add_argument("--seeds",nargs="+",type=int,default=list(range(42,52)))
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda");p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--gru-epochs",type=int,default=40);p.add_argument("--extended-baselines",action="store_true")
    p.add_argument("--inventory",action="store_true");p.add_argument("--raw-shipsear")
    a=p.parse_args();seeds=sorted(set(a.seeds));cells=list(DEFAULT_CELLS)+(list(EXTENDED) if a.extended_baselines else [])
    if len(seeds)!=len(a.seeds) or not set(seeds)<=set(range(42,52)) or min(a.epochs,a.gru_epochs)<1:p.error("Invalid seeds/epochs")
    if not a.run_tag or not all(c.isalnum() or c in "_-" for c in a.run_tag):p.error("Invalid tag")
    if a.run_tag=="revision_v1" and (seeds!=list(range(42,52)) or a.epochs!=100 or a.gru_epochs!=40):p.error("Use a separate --run-tag for smoke/subset runs")
    cfg=config(a.base);refs=read_json(FROZEN);raw=Path(a.raw_shipsear or Path(cfg["base"])/"ShipsEar")
    out=ROOT/"outputs/revision_all"/a.run_tag;tab=ROOT/"paper_tables/revision_all"/a.run_tag;rep=ROOT/"reports/revision_all"/a.run_tag
    for x in (out,tab,rep):x.mkdir(parents=True,exist_ok=True)
    inv=[]
    cache_names={"shipsear":"official_power_allclips.pt","deepship":"deepship_power_allclips.pt","wolfset":"wolfset_power_allclips.pt"}
    for d in DATASETS:
        for s in seeds:
            cache=source(cfg,d)/"cache"/cache_names[d];man=source(cfg,d)/"manifests"/f"seed{s}.json"
            ce=robustness_ce(cfg,d,s);w=wjct_weight(cfg,d,s);z=wjct_npz(cfg,d,s)
            inv.append({"dataset":d,"seed":s,"cache":str(cache),"cache_exists":cache.is_file(),"manifest_exists":man.is_file(),"CE_robustness":str(ce) if ce else None,"WJCT_checkpoint":str(w) if w else None,"WJCT_logits":str(z) if z else None})
    save_json(rep/"inventory.json",inv)
    print("INVENTORY:",len(inv),"dataset/seed rows; strict training cells",len(cells)*len(seeds),"CV5 fits",10,"GRU fits",3*len(seeds),flush=True)
    for r in inv:
        if not all((r["cache_exists"],r["manifest_exists"],r["CE_robustness"],r["WJCT_checkpoint"])):print("MISSING",r,flush=True)
    print("Raw ShipsEar metadata",raw/"shipsEarMeta_90.csv",(raw/"shipsEarMeta_90.csv").exists(),flush=True)
    for fold in range(5):
        mf=source(cfg,"shipsear")/"manifests"/f"recording_cv5_fold{fold}.json"
        print("CV5 manifest",fold,mf.is_file(),mf,flush=True)
    print("DeepShip recording table",(source(cfg,"deepship")/"cache/recording_table.csv").is_file(),flush=True)
    if a.inventory:return
    run_cfg={"version":VERSION,"base":cfg["base"],"raw_shipsear":str(raw),"seeds":seeds,"cells":cells,"epochs":a.epochs,"gru_epochs":a.gru_epochs,"device":a.device}
    cp=rep/"run_config.json"
    if cp.exists() and read_json(cp)!=run_cfg:raise RuntimeError("Different experiment config: use a new --run-tag")
    save_json(cp,run_cfg)
    if set(a.tasks)==set(TASKS):(rep/"complete.json").unlink(missing_ok=True)
    import torch
    from modules.r1_m1.runtime import DatasetBundle,NCLASSES,load_model,from_npz,infer
    from .train import train_cell,partitions,load_strict
    from .analysis import position_rows,calibration_cell,gru_cell,make_wave_cache,feature_cell,permutation_cell
    from .audits import strict_summary,historical_pairs,audit_mmsi,class_mapping,wolfset_split_rows
    from .hardware import bench
    torch.set_num_threads(4)
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA not available")
    device=torch.device(a.device);torch.backends.cudnn.benchmark=False
    jobs=Jobs(rep);requested=set(a.tasks);expected=[];batch=128
    # Each leaf has its own completion marker; failed jobs are logged and independent jobs continue.
    def dispatch(task,key,path,fn,always=False):
        if task not in requested:return
        expected.append(key);jobs.run(key,path,fn,always)
    def strict_path(s,c):return out/"strict"/f"seed{s}"/c
    # Historical evidence is copied separately, never mixed with strict protocol.
    def archive():
        dest=tab/"historical_archive";dest.mkdir(parents=True,exist_ok=True)
        for f in (ROOT/"references/revision_archive").glob("*.csv"):shutil.copy2(f,dest/f.name)
        historical_pairs(refs,dest)
        save_json(rep/"archive_complete.json",{"note":"Frozen source archive, original protocols; not new results"})
    dispatch("audit","historical_archive",rep/"archive_complete.json",archive)
    ship_needed=bool(requested & {"strict","cv5","audit","position","feature","calibration","gru"})
    for d in DATASETS:
        if not ship_needed:break
        if d!="shipsear" and not (requested & {"audit","position","calibration","gru"}):continue
        print("[DATASET]",d,flush=True)
        try:bundle=DatasetBundle(source(cfg,d),d,refs["datasets"][d])
        except Exception:
            print("[DATASET FAILED]",d,flush=True);traceback.print_exc()
            # Register explicit dependency failure, prevent false COMPLETE.
            key=f"dataset/{d}";expected.append(key);jobs.states[key]={"state":"failed","traceback":traceback.format_exc()};save_json(jobs.path,jobs.states);continue
        if jobs.states.get(f"dataset/{d}",{}).get("state")=="failed":
            jobs.states.pop(f"dataset/{d}");save_json(jobs.path,jobs.states)
        nc=NCLASSES[d];manifests={}
        if d=="shipsear":
            for s in seeds:
                _,_,te,_,_=bundle.split(s)
                m=strict_manifest(bundle.rid,bundle.y,s,te.indices)
                mp=out/"manifests"/f"fixed20_seed{s}.json"
                if mp.exists() and manifest_sha(read_json(mp))!=manifest_sha(m):raise RuntimeError("Strict manifest changed")
                save_json(mp,m);manifests[s]=m
            save_csv(tab/"strict_split_audit.csv",[{"seed":s,"manifest_sha256":manifest_sha(m),**assert_partition(m,bundle.rid,bundle.y)} for s,m in manifests.items()])
            dispatch("audit","shipsear_class_mapping",tab/"shipsear_class_mapping_summary.csv",lambda:class_mapping(bundle,raw,tab))
            if "strict" in requested:
                for s,m in manifests.items():
                    for c in cells:
                        f=strict_path(s,c)
                        dispatch("strict",f"strict/{s}/{c}",f/"eval.json",lambda s=s,m=m,c=c,f=f:train_cell(bundle,m,s,c,device,f,a.epochs,eval_batch=batch))
            # Retain original fold manifests, change training sampler to strict contiguous;
            # train CE and WJCT per fold once; no fold-test-based selection.
            if "cv5" in requested:
                for fold in range(5):
                    for c in ("ce","wjct"):
                        f=out/"cv5"/f"fold{fold}"/c
                        def cvjob(fold=fold,c=c,f=f):
                            m=read_json(source(cfg,d)/"manifests"/f"recording_cv5_fold{fold}.json");assert_partition(m,bundle.rid,bundle.y)
                            m["protocol"]="recording_cv5_strict";save_json(out/"manifests"/f"cv5_fold{fold}.json",m)
                            train_cell(bundle,m,4200+fold,c,device,f,a.epochs,eval_batch=batch)
                        dispatch("cv5",f"cv5/{fold}/{c}",f/"eval.json",cvjob)
            # raw perturbation cache, exact same fixed-test global IDs.
            wave=None
            if "feature" in requested:
                try:
                    _,_,te=partitions(bundle,manifests[seeds[0]])
                    wave=make_wave_cache(bundle,te,raw,device,out/"private_cache"/"shipsear_wave_masks.pt")
                    if jobs.states.get("feature/wave_cache",{}).get("state")=="failed":
                        jobs.states.pop("feature/wave_cache");save_json(jobs.path,jobs.states)
                except Exception:
                    key="feature/wave_cache";expected.append(key);jobs.states[key]={"state":"failed","traceback":traceback.format_exc()};save_json(jobs.path,jobs.states);traceback.print_exc()
        elif d=="deepship":
            dispatch("audit","deepship_mmsi",tab/"deepship_mmsi_limitations.json",lambda:audit_mmsi(bundle,source(cfg,d),seeds,tab))
        for s in seeds:
            tr0,va0,te0,_,_=bundle.split(s)
            # Original-cohort position evidence uses frozen WJCT logits when available.
            if "position" in requested or ("audit" in requested and d=="wolfset"):
                def old_position():
                    zpath=wjct_npz(cfg,d,s)
                    if zpath:z=from_npz(zpath,te0,nc)
                    else:
                        w=wjct_weight(cfg,d,s)
                        if not w:raise FileNotFoundError("WJCT checkpoint/logits")
                        model=load_model(w,d,s,device);z=infer(model,te0,device,batch);del model
                    rows=position_rows(z,te0,nc,d,s,"original","wjct")
                    cp=robustness_ce(cfg,d,s)
                    if not cp:raise FileNotFoundError(f"Missing original robustness CE {d}/{s}")
                    model=load_model(cp,d,s,device);q=infer(model,te0,device,batch);del model
                    rows+=position_rows(q,te0,nc,d,s,"original_robustness_CE","ce")
                    if d=="wolfset":save_csv(out/"wolfset_groups"/f"seed{s}.csv",wolfset_split_rows(bundle,te0,z,nc,s))
                    save_csv(out/"position"/d/f"seed{s}_original.csv",rows)
                task="position" if "position" in requested else "audit"
                dispatch(task,f"position/{d}/{s}/original",out/"position"/d/f"seed{s}_original.csv",old_position)
            if d=="shipsear":
                tr,va,te=partitions(bundle,manifests[s]);prot="fixed20_recording_disjoint"
            else:tr,va,te=tr0,va0,te0;prot="original_group_disjoint"
            def getmodel(name):
                if d=="shipsear":
                    pth=strict_path(s,name)/"model.pth"
                    if not pth.exists():raise FileNotFoundError(f"Strict {name} prerequisite: {pth}")
                    model,cp=load_strict(pth,device)
                    if cp["signature"]["manifest_sha256"]!=manifest_sha(manifests[s]):raise RuntimeError("Strict checkpoint manifest mismatch")
                    return model
                pth=robustness_ce(cfg,d,s) if name=="ce" else wjct_weight(cfg,d,s)
                if not pth:raise FileNotFoundError(f"Missing existing {d}/{s}/{name} checkpoint")
                return load_model(pth,d,s,device).eval()
            if d=="shipsear" and "position" in requested:
                def newpos():
                    rows=[]
                    for name in ("ce","wjct"):
                        model=getmodel(name);z=infer(model,te,device,batch);del model
                        rows+=position_rows(z,te,nc,d,s,prot,name)
                    save_csv(out/"position"/d/f"seed{s}_strict.csv",rows)
                dispatch("position",f"position/{d}/{s}/strict",out/"position"/d/f"seed{s}_strict.csv",newpos)
            for name in ("ce","wjct"):
                calp=out/"calibration"/d/f"seed{s}"/name
                def caljob(name=name,calp=calp):
                    model=getmodel(name)
                    calibration_cell(model,va,te,nc,device,calp,s,d,prot+("_robustness_CE" if d!="shipsear" and name=="ce" else ""),name,batch)
                dispatch("calibration",f"calibration/{d}/{s}/{name}",calp/"complete.json",caljob)
                if d=="shipsear":
                    fp=out/"feature"/f"seed{s}"/name
                    def fj(name=name,fp=fp):
                        if wave is None:raise RuntimeError("Waveform cache prerequisite failed")
                        model=getmodel(name);feature_cell(model,te,wave,device,fp,s,name,batch)
                        if name=="wjct":permutation_cell(model,te,device,s,fp/"permutation.json")
                    dispatch("feature",f"feature/{s}/{name}",fp/"complete.json",fj)
            gp=out/"gru"/d/f"seed{s}"
            def gj():
                model=getmodel("wjct");gru_cell(model,tr,va,te,nc,device,gp,d,s,prot,batch,a.gru_epochs)
            dispatch("gru",f"gru/{d}/{s}",gp/"complete.json",gj)
            if torch.cuda.is_available():torch.cuda.empty_cache()
        del bundle,tr0,va0,te0,tr,va,te
        if d=="shipsear":wave=None
        import gc;gc.collect()
    dispatch("hardware","hardware_autodl",rep/"hardware_autodl"/"complete.json",lambda:bench(rep/"hardware_autodl",["cpu","cuda"] if a.device=="cuda" else ["cpu"],"AutoDL_host_not_embedded"))
    # Rebuild consolidated files on every run, including partial results.
    ev=[read_json(f) for f in sorted((out/"strict").glob("seed*/*/eval.json"))]
    strict_summary(ev,tab,seeds)
    cv=[]
    for f in sorted((out/"cv5").glob("fold*/*/eval.json")):
        e=read_json(f);r=e["result"]
        cv.append({"fold":e["seed"]-4200,"cell":e["cell"],"accuracy3":r["all3"]["accuracy"],"macro_f1_3":r["all3"]["macro_f1"],"accuracy30":r["last"]["accuracy"],"macro_f1_30":r["last"]["macro_f1"],"n_contexts":r["n_contexts"],"params":e["audit"]["params"]})
    if cv:save_csv(tab/"cv5_strict_results.csv",cv)
    for dest,pattern in (("position_by_seed","position/*/*.csv"),("calibration_by_seed","calibration/*/seed*/*/calibration.csv"),("early_exit_curves","calibration/*/seed*/*/early_exit_curve.csv"),("early_exit_selected","calibration/*/seed*/*/selected_policy.csv"),("feature_deletion_metrics","feature/seed*/*/metrics.csv"),("feature_deletion_agreement","feature/seed*/*/agreement.csv"),("learned_aggregator_trajectory","gru/*/seed*/trajectory.csv"),("wolfset_group_results","wolfset_groups/*.csv")):
        rr=[r for f in sorted(out.glob(pattern)) for r in read_rows(f)]
        if rr:save_csv(tab/(dest+".csv"),rr)
    # Summaries, paired contrasts and completion status.
    from .summaries import summarize
    summarize(tab)
    failed=[k for k in expected if jobs.states.get(k,{}).get("state")!="done"]
    report={"requested_tasks":sorted(requested),"expected_jobs_this_invocation":len(expected),"failed_jobs":failed,"n_done_total":sum(x["state"]=="done" for x in jobs.states.values()),
            "full_required":"Run all tasks with official seeds and epochs; no full-completion claim for selected/smoke invocation.",
            "low_power_external_pending":True,"reviewer1_comment7_truncated":True}
    save_json(rep/"last_run.json",report)
    if not failed and requested==set(TASKS) and seeds==list(range(42,52)) and a.epochs==100 and a.gru_epochs==40:
        save_json(rep/"complete.json",{**report,"all_automated_tasks_completed":True,"run_config":run_cfg})
        print("COMPLETE REVISION ALL",a.run_tag,flush=True)
    elif failed:
        print("INCOMPLETE",len(failed),failed,flush=True);sys.exit(1)
    else:print("SELECTED TASKS COMPLETE; full marker not written",flush=True)
if __name__=="__main__":main()
