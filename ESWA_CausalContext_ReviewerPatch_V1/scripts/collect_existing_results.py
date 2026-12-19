#!/usr/bin/env python3
from pathlib import Path
import os,shutil,sys,json,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg

def cp(src,dst):
    src=Path(src);dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
    if src.exists():shutil.copy2(src,dst);return True
    return False

def main():
    c=load_cfg();sr=c['source_projects'];envmap={'shipsear_root':'SHIPSEAR_MAIN_ROOT','deepship_root':'DEEPSHIP_MAIN_ROOT','wolfset_root':'WOLFSET_MAIN_ROOT','eswa_extra_root':'ESWA_EXTRA_ROOT','noise_final_root':'SHIPSEAR_NOISE_ROOT'}; roots={k:Path(os.getenv(envmap[k],v)) for k,v in sr.items()};idx=[]
    datasets=[('shipsear',roots['shipsear_root']),('deepship',roots['deepship_root']),('wolfset',roots['wolfset_root'])]
    for ds,r in datasets:
        files=['table_aggregation_ablation_summary.csv','table_context_curve_10seed.csv','table_start_offset_summary.csv','table_training_ablation_seed48.csv']
        cv={'shipsear':'table_recording_cv5.csv','deepship':'table_vessel_cv5.csv','wolfset':'table_configuration_cv5.csv'}[ds];files.append(cv)
        for fn in files:
            ok=cp(r/'paper_tables'/fn,ROOT/'paper_tables'/'reused'/ds/fn);idx.append({'dataset':ds,'artifact':fn,'source':str(r/'paper_tables'/fn),'copied':ok})
    ex=roots['eswa_extra_root']
    for fn in ['table_same_protocol_baseline_runs_nomobilenet.csv','table_same_protocol_baseline_summary_nomobilenet.csv','table_wjct_vs_ce_paired_stats.csv']:
        ok=cp(ex/'paper_tables'/fn,ROOT/'paper_tables'/'reused'/'eswa_extra'/fn);idx.append({'dataset':'all','artifact':fn,'source':str(ex/'paper_tables'/fn),'copied':ok})
    nr=roots['noise_final_root']
    for fn in ['table_noise_paired_statistics.csv','table_noise_degradation_summary.csv','table_noise_retention_vs_clean_summary.csv']:
        ok=cp(nr/'paper_tables'/fn,ROOT/'paper_tables'/'reused'/'noise'/fn);idx.append({'dataset':'shipsear','artifact':fn,'source':str(nr/'paper_tables'/fn),'copied':ok})
    cp(nr/'reports'/'final_noise_analysis_report.md',ROOT/'reports'/'REUSED_NOISE_REPORT.md')
    pd.DataFrame(idx).to_csv(ROOT/'reports'/'reused_artifact_index.csv',index=False);print(pd.DataFrame(idx).to_string(index=False))
if __name__=='__main__':main()
