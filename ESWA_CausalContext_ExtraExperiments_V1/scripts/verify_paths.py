#!/usr/bin/env python3
from __future__ import annotations
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg

def main():
    cfg=load_cfg();ok=True
    for ds,s in cfg['source_projects'].items():
        r=Path(s['root']);print(f'[{ds}] root:',r,'OK' if r.is_dir() else 'MISSING');ok &= r.is_dir()
        c=r/s['cache'];print('  cache:',c,'OK' if c.is_file() else 'MISSING');ok &= c.is_file()
        for seed in cfg['seeds']['full_10']:
            m=r/s['manifest_pattern'].format(seed=seed);w=r/s['wjct_eval_pattern'].format(seed=seed)
            if not m.is_file():print('  MISSING manifest',m);ok=False
            if not w.is_file():print('  MISSING WJCT eval',w);ok=False
    if not ok:raise SystemExit('PATH AUDIT FAILED: keep this new project under /root/autodl-tmp and verify the three source-project paths in config.yaml.')
    print('PATH AUDIT PASS: caches + exact manifests + completed WJCT result JSONs are reusable.')
if __name__=='__main__':main()
