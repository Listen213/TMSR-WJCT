from pathlib import Path
from .core import ROOT
import yaml


def config(base=None):
    c=yaml.safe_load((ROOT/"config.yaml").read_text())
    c["base"]=str(Path(base or c["autodl_root"]).expanduser().resolve())
    return c


def project(c,key):
    return Path(c["base"])/c[key]


def source(c,d):
    return Path(c["base"])/c["source_projects"][d]


def first(paths):
    return next((p for p in paths if p.is_file()),None)


def original_ce(c,d,s):
    e=project(c,"extra_project")/"outputs"
    return first([e/f"ce_multiseed/{d}/seed{s}/{n}" for n in ("model.pth","best.pth")]+
                 [e/f"baselines/{d}/tmsr_ce/seed{s}/{n}" for n in ("model.pth","best.pth")])


def robustness_ce(c,d,s):
    return first([project(c,"extra_project")/f"outputs/robustness_models/ce/{d}/seed{s}"/n for n in ("model.pth","best.pth")])


def wjct_npz(c,d,s):
    return first([source(c,d)/f"outputs/seed{s}"/("official_eval_cache.npz" if d=="shipsear" else "main_eval_cache.npz")])


def wjct_weight(c,d,s):
    main=source(c,d)/f"outputs/seed{s}/encoder_wjct"
    final=project(c,"final_project")/"outputs"
    copied=(final/f"component_ablation/seed{s}/worst_jk_bag" if d=="shipsear" else final/f"reference_tmsr/{d}/seed{s}")
    return first([main/n for n in ("model.pth","best.pth")]+[copied/n for n in ("model.pth","best.pth")])


def make_plan(c,ds,seeds,cohort,allow_train):
    rows=[]
    for d in ds:
        originals={s:original_ce(c,d,s) for s in seeds}
        robust={s:robustness_ce(c,d,s) for s in seeds}
        selected="original" if cohort=="original" or (cohort=="auto" and all(originals.values())) else "robustness"
        paths=originals if selected=="original" else robust
        label="original" if selected=="original" else ("robustness_checkpoint_cohort" if all(paths.values()) else "robustness_plus_missing_retrained")
        for s in seeds:
            npz=wjct_npz(c,d,s);ckp=wjct_weight(c,d,s)
            ce=paths[s];can_train=selected!="original" and allow_train
            rows.append({"dataset":d,"seed":s,"ce_cohort":label,"ce_checkpoint":str(ce) if ce else None,
                         "ce_action":"infer" if ce else ("train_missing_ce" if can_train else "MISSING"),
                         "wjct_npz":str(npz) if npz else None,"wjct_checkpoint":str(ckp) if ckp else None,
                         "wjct_action":"reuse_logits" if npz else ("infer" if ckp else "MISSING"),
                         "cache":str(source(c,d)/"cache"/{"shipsear":"official_power_allclips.pt","deepship":"deepship_power_allclips.pt","wolfset":"wolfset_power_allclips.pt"}[d]),
                         "manifest":str(source(c,d)/f"manifests/seed{s}.json")})
    return rows
