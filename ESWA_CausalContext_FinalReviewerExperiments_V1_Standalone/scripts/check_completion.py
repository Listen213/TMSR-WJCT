#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1]

def count(pattern): return len(list(ROOT.glob(pattern)))

def main():
    expected={
      'component_eval_json':('outputs/component_ablation/seed*/*/eval.json',40),
      'modern_eval_json':('outputs/modern_baselines/*/*/seed*/eval.json',60),
      'reference_eval_json':('outputs/reference_tmsr/*/seed*/eval.json',20),
      'training_cost_eval_json':('outputs/training_cost_audit/seed*/*/eval.json',4),
    }
    required=[
      'paper_tables/table_protocol_audit.csv','paper_tables/table_same_protocol_master.csv',
      'paper_tables/table_modern_same_protocol_summary.csv','paper_tables/table_modern_baseline_paired_stats.csv',
      'paper_tables/table_component_ablation_10seed_summary.csv','paper_tables/table_component_ablation_10seed_paired.csv',
      'paper_tables/table_context_trajectory_modern_summary.csv','paper_tables/table_training_cost_audit.csv',
      'paper_tables/table_modern_training_cost.csv','paper_tables/table_hardware_benchmark.csv',
      'paper_tables/table_calibration_summary.csv','paper_tables/existing_results_index.csv',
      'reports/hardware_info.json','reports/LATEX_TABLE_SNIPPETS.md']
    report={'counts':{},'missing_files':[],'ok':True}
    for k,(pat,n) in expected.items():
        c=count(pat);report['counts'][k]={'got':c,'expected':n,'ok':c==n};report['ok'] &= (c==n)
    for f in required:
        if not (ROOT/f).exists():report['missing_files'].append(f);report['ok']=False
    out=ROOT/'reports'/'FINAL_COMPLETION_AUDIT.json';out.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    if not report['ok']:raise SystemExit('FINAL SUITE INCOMPLETE: inspect reports/FINAL_COMPLETION_AUDIT.json')
    print('FINAL SUITE COMPLETION AUDIT PASS')
if __name__=='__main__':main()
