#!/usr/bin/env python3
from __future__ import annotations
import argparse, shutil, json, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SEEDS=list(range(42,52))

def cp_file(src:Path,dst:Path):
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dst)

def cp_tree(src:Path,dst:Path):
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(src,dst,symlinks=False)

def main():
    ap=argparse.ArgumentParser(description='One-time copy of completed V11 artifacts into standalone PaperSuite.')
    ap.add_argument('--source',required=True,help='Path to old SEMA_TMSR_SMHL_SOTA_ShipsEar_V11_Standalone')
    ap.add_argument('--overwrite',action='store_true')
    a=ap.parse_args(); src=Path(a.source).resolve()
    if not src.exists(): raise FileNotFoundError(src)
    imported=[]; missing=[]
    for seed in SEEDS:
        old_seed=src/'outputs'/f'seed{seed}'
        new_seed=ROOT/'outputs'/f'seed{seed}'
        required=[old_seed/'encoder_wjct'/'model.pth',old_seed/'sema'/'stream_model.pth',old_seed/'streaming_official.json']
        if not all(x.exists() for x in required):
            missing.append(seed); continue
        if new_seed.exists() and not a.overwrite:
            imported.append({'seed':seed,'status':'already_present'}); continue
        cp_tree(old_seed,new_seed)
        mf=src/'manifests'/f'seed{seed}.json'
        if mf.exists(): cp_file(mf,ROOT/'manifests'/mf.name)
        for pat in [f'seed{seed}_clean10.log',f'seed{seed}.log',f'seed{seed}_rerun.log']:
            lp=src/pat
            if lp.exists(): cp_file(lp,ROOT/'logs'/f'v11_{pat}')
        imported.append({'seed':seed,'status':'copied'})
    prov={'source':str(src),'imported':imported,'missing_seeds':missing,
          'note':'This is a one-time byte copy only. No symlinks are created and PaperSuite has no runtime dependency on the old project.'}
    (ROOT/'historical_completed'/'v11_import_provenance.json').write_text(json.dumps(prov,indent=2),encoding='utf-8')
    print(json.dumps(prov,indent=2))
    print('IMPORT PASS' if not missing else 'IMPORT PARTIAL: missing seeds will be retrained by run_all_paper_experiments.sh')

if __name__=='__main__': main()
