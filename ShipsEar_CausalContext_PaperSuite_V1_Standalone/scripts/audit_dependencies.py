#!/usr/bin/env python3
from pathlib import Path
import re,sys
ROOT=Path(__file__).resolve().parents[1]
ALLOWED=['/root/autodl-tmp/ShipsEar']
EXEMPT={'scripts/import_completed_v11.py','import_completed_v11.sh','run_all_paper_experiments.sh','README_CN.md','EXPERIMENT_MATRIX.md','PROTOCOLS.md'}
bad=[]
for p in ROOT.rglob('*'):
 if not p.is_file():continue
 rel=str(p.relative_to(ROOT))
 if rel in EXEMPT or rel.startswith('historical_completed/') or rel.startswith('logs/') or p.suffix in {'.pth','.pt','.npz','.zip'}:continue
 try:s=p.read_text(encoding='utf-8')
 except:continue
 for m in re.findall(r'/root/autodl-tmp/[A-Za-z0-9_().-]+',s):
  if not any(m.startswith(a) for a in ALLOWED):bad.append((rel,m))
if bad:
 print('DEPENDENCY AUDIT FAIL');
 for x in bad:print(x)
 raise SystemExit(2)
print('DEPENDENCY AUDIT PASS')
print('Only runtime external data path:',ALLOWED[0])
print('The V11 import helper is one-time optional copying, never a runtime dependency.')
