#!/usr/bin/env python3
from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[1]
allowed='/root/autodl-tmp/DeepShip';bad=[]
# Only executable/config source files are audited. Generated logs/reports are provenance, not dependencies.
for p in ROOT.rglob('*'):
 if not p.is_file() or p.suffix.lower() not in {'.py','.sh','.yaml','.yml','.md','.txt'}:continue
 if any(x in p.parts for x in ['outputs','cache','reports','paper_tables','figures','logs']):continue
 try:s=p.read_text(encoding='utf-8',errors='ignore')
 except:continue
 for m in re.findall(r'/root/autodl-tmp/[A-Za-z0-9_./() -]+',s):
  q=m.rstrip("'\"` ,.;:)\n\t")
  if not q.startswith(allowed):bad.append((str(p.relative_to(ROOT)),q))
if bad:
 print('DEPENDENCY AUDIT FAIL');[print(x) for x in bad];raise SystemExit(2)
print('DEPENDENCY AUDIT PASS');print('Only runtime external data path:',allowed)
