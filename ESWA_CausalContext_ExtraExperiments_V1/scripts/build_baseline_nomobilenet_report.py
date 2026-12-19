#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'paper_tables'/'table_same_protocol_baseline_summary_nomobilenet.csv'
if not p.exists():
    raise FileNotFoundError(p)
df=pd.read_csv(p)
lines=['# Same-protocol Full Baseline Report (MobileNetV3-Small excluded)','',
       'MobileNetV3-Small is excluded from the primary baseline table because the core run showed training-collapse behavior under the common scratch-training recipe. Existing MobileNet results are left untouched on disk and may be reported separately as a failed-common-recipe diagnostic, not as a primary fair baseline.','',
       '## Main 10-seed comparison','',
       '|Dataset|Model|Seeds|Params|3s Acc mean±std|30s Acc mean±std|30s F1 mean±std|Context gain pp|','|---|---|---:|---:|---:|---:|---:|---:|']
for _,r in df.iterrows():
    lines.append(f"|{r.dataset}|{r.model}|{int(r.n_seeds)}|{int(r.params) if pd.notna(r.params) else ''}|{100*r.acc_3s_mean:.2f}±{100*r.acc_3s_std:.2f}|{100*r.acc_30s_mean:.2f}±{100*r.acc_30s_std:.2f}|{100*r.f1_30s_mean:.2f}±{100*r.f1_30s_std:.2f}|{r.context_gain_pp_mean:.2f}|")
lines += ['', '## Claim guardrails','',
          '- Compare methods only under the exact same dataset protocol and frontend.',
          '- Do not claim universal superiority if a larger baseline wins on Wolfset.',
          '- Emphasize the accuracy-efficiency trade-off of TMSR and the causal context gain.',
          '- Keep MobileNetV3-Small out of the primary table unless it is separately retuned and revalidated under a documented recipe.']
out=ROOT/'reports'/'BASELINE_FULL_NOMOBILENET_REPORT.md';out.write_text('\n'.join(lines),encoding='utf-8')
print('REPORT',out)
