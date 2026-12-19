#!/usr/bin/env python3
from pathlib import Path
import json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg,host_info

def main():
    cfg=load_cfg();r={'hardware':host_info(),'raw_paths':{},'optional_imports':{},'disk_free_gb':shutil.disk_usage(ROOT).free/(1024**3)};ok=True
    for k in ['raw_shipsear','raw_deepship','raw_wolfset']:
        p=Path(cfg['paths'][k]);r['raw_paths'][k]={'path':str(p),'exists':p.exists()};ok &= p.exists()
    for k,p0 in cfg['optional_imports'].items():
        p=Path(p0);r['optional_imports'][k]={'path':str(p),'exists':p.exists()}
    (ROOT/'reports').mkdir(exist_ok=True);(ROOT/'reports'/'PREFLIGHT.json').write_text(json.dumps(r,indent=2),encoding='utf-8');print(json.dumps(r,indent=2))
    if not ok:raise SystemExit('Missing one or more raw dataset roots. Edit config.yaml paths before running.')
    print('PREFLIGHT PASS')
if __name__=='__main__':main()
