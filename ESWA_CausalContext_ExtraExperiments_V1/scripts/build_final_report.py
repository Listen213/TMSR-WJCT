#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import pandas as pd

def pct(x):return 'NA' if pd.isna(x) else f'{100*x:.2f}%'
def num(x,d=2):return 'NA' if pd.isna(x) else f'{x:.{d}f}'

def main():
    w=ROOT/'paper_tables'/'table_wjct_vs_ce_paired_stats.csv';b=ROOT/'paper_tables'/'table_same_protocol_baseline_summary.csv';lines=['# ESWA Supplementary Experiments Report','', 'This report is generated only from exact-protocol experiments and the completed source-project WJCT results.','']
    if w.exists():
        df=pd.read_csv(w);lines+=['## 1. Multi-seed WJCT vs ordinary CE','', '|Dataset|Metric|CE mean|WJCT mean|Δ (pp)|95% CI (pp)|W/T/L|Wilcoxon p|Cohen dz|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for _,r in df.iterrows():lines.append(f"|{r.dataset}|{r.metric}|{pct(r.ce_mean)}|{pct(r.wjct_mean)}|{r.mean_diff_pp:.2f}|[{r.ci95_low_pp:.2f}, {r.ci95_high_pp:.2f}]|{int(r.wins_wjct)}/{int(r.ties)}/{int(r.wins_ce)}|{r.wilcoxon_p:.4g}|{r.cohen_dz:.2f}|")
        lines+=['','Interpretation guardrail: a positive mean difference alone is not called universal improvement; consistency, confidence interval, and paired tests must be reported together.','']
    if b.exists():
        df=pd.read_csv(b);lines+=['## 2. Same-protocol baseline comparison','', '|Dataset|Model|Seeds|Params|3s Acc|30s Acc|30s F1|Context gain (pp)|','|---|---|---:|---:|---:|---:|---:|---:|']
        for _,r in df.iterrows():lines.append(f"|{r.dataset}|{r.model}|{int(r.n_seeds)}|{int(r.params) if pd.notna(r.params) else 'NA'}|{pct(r.acc_3s_mean)}|{pct(r.acc_30s_mean)}|{pct(r.f1_30s_mean)}|{r.context_gain_pp_mean:.2f}|")
        lines+=['','All standard baselines use the same source cache, the exact same manifest for each seed, the same frontend, no pretrained weights, AdamW, early stopping on the validation split, and the same causal cumulative-logit mean for the 30-s comparison.','']
    lines+=['## 3. Paper-use checklist','','- Main comparison table: use `paper_tables/table_same_protocol_baseline_summary.csv`.','- WJCT stability claim: use `paper_tables/table_wjct_vs_ce_paired_stats.csv`.','- Keep cross-paper numbers separate from these exact-protocol comparisons.','- Do not call WJCT universally superior if DeepShip or any other dataset shows a negative/uncertain paired effect.','- If only the core 3-seed baseline run is available, label it explicitly as 3-seed; for the final submission prefer `run_full.sh`.','']
    (ROOT/'reports'/'ESWA_SUPPLEMENT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines))
if __name__=='__main__':main()
