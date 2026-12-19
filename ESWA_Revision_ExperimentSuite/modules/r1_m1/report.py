"""Produce tables/figures solely from observed, archived or freshly evaluated data."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from .core import ROOT, METRICS, HORIZONS, summary, paired, holm

def save_csv(rows,out,name):
    p=Path(out)/name; p.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(p,index=False,encoding="utf-8-sig")
    return p


def endpoint(record,which,metric):
    if which=="gain":return 100*(record["last"][metric]-record["first"][metric])
    return 100*record[which][metric]


def pair_reports(data,out,stem):
    """data: dataset -> seed -> CE/WJCT results; matched by the exact seed key."""
    runs=[];results=[]
    for d,seedmap in data.items():
        for seed,pair in sorted(seedmap.items()):
            ce,wj=pair["ce"],pair["wjct"]
            if ce["n_contexts"]!=wj["n_contexts"]:raise RuntimeError("Different context count")
            if "context_id_sha256" in ce and ce["context_id_sha256"]!=wj["context_id_sha256"]:raise RuntimeError("Different context keys")
            for met in METRICS:
                c=endpoint(ce,"gain",met);w=endpoint(wj,"gain",met)
                runs.append({"dataset":d,"seed":seed,"metric":met,"n_contexts":ce["n_contexts"],"ce_first3_pct":endpoint(ce,"first",met),
                             "ce_30_pct":endpoint(ce,"last",met),"ce_gain_pp":c,"wjct_first3_pct":endpoint(wj,"first",met),
                             "wjct_30_pct":endpoint(wj,"last",met),"wjct_gain_pp":w,"gain_difference_wjct_minus_ce_pp":w-c,
                             "ce_cohort":pair["cohort"],"context_id_sha256":ce.get("context_id_sha256","archive_count_only")})
        for met in METRICS:
            part=[r for r in runs if r["dataset"]==d and r["metric"]==met]
            cg=[r["ce_gain_pp"] for r in part];wg=[r["wjct_gain_pp"] for r in part]
            row={"dataset":d,"metric":met,"ce_cohort":part[0]["ce_cohort"],
                 "ce_gain_mean_pp":summary(cg)["mean"],"ce_gain_std_pp":summary(cg)["std"],
                 "wjct_gain_mean_pp":summary(wg)["mean"],"wjct_gain_std_pp":summary(wg)["std"]}
            row.update(paired(np.asarray(wg)-np.asarray(cg)));results.append(row)
    holm(results)
    save_csv(runs,out,stem+"_seed_pairs.csv");save_csv(results,out,stem+"_paired_gain_stats.csv")
    return results


def historical(refs,datasets,seeds,out):
    data={d:{s:{"ce":refs["datasets"][d]["seeds"][str(s)]["ce"],
                    "wjct":refs["datasets"][d]["seeds"][str(s)]["wjct"],
                    "cohort":"original_manuscript_archive_endpoints"} for s in seeds} for d in datasets}
    return pair_reports(data,out,"historical")


def trajectories(data,out,figure_dir):
    rows=[];summaries=[];contrast=[]
    for d,ds in data.items():
        for seed,pair in sorted(ds.items()):
            for name in ("ce","wjct"):
                r=pair[name]
                for t in HORIZONS:
                    for met in METRICS:
                        rows.append({"dataset":d,"seed":seed,"model":name,"seconds":t,"metric":met,
                                     "value_pct":100*r["trajectory"][str(t)][met],"n_contexts":r["n_contexts"],
                                     "context_id_sha256":r["context_id_sha256"],"ce_cohort":pair["cohort"]})
        for name in ("ce","wjct"):
            for t in HORIZONS:
                for met in METRICS:
                    x=[r["value_pct"] for r in rows if r["dataset"]==d and r["model"]==name and r["seconds"]==t and r["metric"]==met]
                    summaries.append({"dataset":d,"model":name,"seconds":t,"metric":met,**summary(x)})
        # Direct paired endpoint differences as well as difference in gain.
        for met in METRICS:
            for t in HORIZONS:
                delta=[100*(pair["wjct"]["trajectory"][str(t)][met]-pair["ce"]["trajectory"][str(t)][met]) for pair in ds.values()]
                contrast.append({"dataset":d,"metric":met,"seconds":t,**paired(delta)})
    holm(contrast)
    save_csv(rows,out,"trajectory_seed_runs.csv");save_csv(summaries,out,"trajectory_summary.csv");save_csv(contrast,out,"trajectory_paired_horizon_differences.csv")
    stats=pair_reports(data,out,"trajectory")
    # Distinct figure per dataset, both accuracy and Macro-F1.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    fd=Path(figure_dir);fd.mkdir(parents=True,exist_ok=True)
    titles={"shipsear":"ShipsEar","deepship":"DeepShip","wolfset":"Wolfset-M4"}
    for d in data:
        fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
        for ax,met in zip(axes,METRICS):
            for name,label,color,marker in [("ce","TMSR-CE","#52667a","o"),("wjct","TMSR-WJCT","#176a61","s")]:
                seq=[r for r in summaries if r["dataset"]==d and r["metric"]==met and r["model"]==name]
                ax.errorbar([r["seconds"] for r in seq],[r["mean"] for r in seq],
                            yerr=[r["std"] or 0 for r in seq],marker=marker,ms=3.5,capsize=2,color=color,label=label,lw=1.7)
            ax.set(xlabel="Observation time (s)",ylabel=("Accuracy (%)" if met=="accuracy" else "Macro-F1 (%)"))
            ax.set_xticks(HORIZONS);ax.grid(axis="y",alpha=.22);ax.legend(frameon=False)
        cohort=next(iter(data[d].values()))["cohort"]
        cohort_label={"original":"Original CE checkpoints","robustness_checkpoint_cohort":"CE robustness checkpoint re-evaluation","robustness_plus_missing_retrained":"CE same-recipe mixed rerun"}[cohort]
        fig.suptitle(titles[d]+" — matched 30-s contexts (mean ± SD)\n"+cohort_label,fontsize=11)
        for suffix in ("pdf","png"):fig.savefig(fd/f"fig_r1_m1_{d}_trajectory.{suffix}",dpi=300)
        plt.close(fig)
    return stats


def factorial(records,out,figure_dir):
    """2×2 interaction on matched seed/endpoint. Difference-in-differences:
    (Full+Worst+Bag − Full+Worst) − (Full+Bag − Context-Full).
    Additional mean-JK+Bag is reported if available but not included in the interaction.
    """
    runs=[];means=[];interactions=[];tests=[]
    factors={"context_full":(0,0),"full_worst":(1,0),"full_bag":(0,1),"worst_jk_bag":(1,1),"mean_jk_bag":(None,1)}
    for seed,cells in sorted(records.items()):
        if not all(v in cells for v in ("context_full","full_worst","full_bag","worst_jk_bag")):raise RuntimeError("Incomplete factorial cells")
        if len({r["n_contexts"] for r in cells.values()})!=1:raise RuntimeError("Factorial context count mismatch")
        for v,r in cells.items():
            for met in METRICS:
                for ep in ("all3","first","last","gain"):
                    w,b=factors[v]
                    runs.append({"seed":seed,"variant":v,"worst":w,"bag":b,"metric":met,"endpoint":ep,
                                 "value":endpoint(r,ep,met),"unit":"pp" if ep=="gain" else "%","n_contexts":r["n_contexts"],"provenance":r.get("provenance","")})
        for met in METRICS:
            for ep in ("all3","first","last","gain"):
                a,b,c,d=(endpoint(cells[v],ep,met) for v in ("context_full","full_worst","full_bag","worst_jk_bag"))
                interactions.append({"seed":seed,"metric":met,"endpoint":ep,"context_full":a,"full_worst":b,"full_bag":c,"wjct":d,
                                     "worst_no_bag_pp":b-a,"worst_with_bag_pp":d-c,
                                     "bag_no_worst_pp":c-a,"bag_with_worst_pp":d-b,
                                     "interaction_pp":d-b-c+a})
    for v in factors:
        for met in METRICS:
            for ep in ("all3","first","last","gain"):
                vals=[r["value"] for r in runs if r["variant"]==v and r["metric"]==met and r["endpoint"]==ep]
                if vals:means.append({"variant":v,"metric":met,"endpoint":ep,**summary(vals)})
    for met in METRICS:
        for ep in ("all3","first","last","gain"):
            part=[r for r in interactions if r["metric"]==met and r["endpoint"]==ep]
            for effect in ("interaction_pp","worst_no_bag_pp","worst_with_bag_pp","bag_no_worst_pp","bag_with_worst_pp"):
                tests.append({"metric":met,"endpoint":ep,"effect":effect,**paired([r[effect] for r in part])})
    holm(tests)
    save_csv(runs,out,"factorial_seed_runs.csv");save_csv(means,out,"factorial_summary.csv")
    save_csv(interactions,out,"factorial_interaction_by_seed.csv");save_csv(tests,out,"factorial_paired_effects.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fd=Path(figure_dir);fd.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    for ax,met in zip(axes,METRICS):
        for label,vs,color in [("No bag",["context_full","full_worst"],"#52667a"),("Bag",["full_bag","worst_jk_bag"],"#176a61")]:
            m=[next(r for r in means if r["variant"]==v and r["metric"]==met and r["endpoint"]=="last") for v in vs]
            ax.errorbar([0,1],[r["mean"] for r in m],yerr=[r["std"] or 0 for r in m],marker="o",capsize=3,label=label,color=color)
        ax.set_xticks([0,1],["No worst view","Worst view"]);ax.set_ylabel("30-s "+("accuracy (%)" if met=="accuracy" else "Macro-F1 (%)"))
        ax.grid(axis="y",alpha=.22);ax.legend(frameon=False)
    fig.suptitle("ShipsEar — factorial interaction (mean ± SD)")
    for ext in ("pdf","png"):fig.savefig(fd/f"fig_r1_m1_factorial.{ext}",dpi=300)
    plt.close(fig)
    return tests
