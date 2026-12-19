#!/usr/bin/env python3
"""Optional one-time COPY of already-trained checkpoints into this standalone project.
No symlinks are created. After copying, source projects may be removed.
"""
from __future__ import annotations
import shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg

def cp(src,dst):
    if not src.exists():return False
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);print('COPIED',src,'->',dst);return True

def main():
    cfg=load_cfg();old=Path(cfg['optional_imports']['shipsear_paper_suite_root']);deep=Path(cfg['optional_imports']['deepship_paper_suite_root']);wolf=Path(cfg['optional_imports']['wolfset_paper_suite_root']);patch=Path(cfg['optional_imports']['reviewer_patch_root']);n=0
    for seed in cfg['seeds']:
        dst=ROOT/'outputs'/'component_ablation'/f'seed{seed}'/'worst_jk_bag'/'model.pth'
        for cand in [old/'outputs'/f'seed{seed}'/'encoder_wjct'/'model.pth',old/'outputs'/f'seed{seed}'/'encoder_wjct'/'best.pth']:
            if cp(cand,dst):n+=1;break

    for seed in cfg['seeds']:
        dst=ROOT/'outputs'/'reference_tmsr'/'deepship'/f'seed{seed}'/'model.pth'
        for cand in [deep/'outputs'/f'seed{seed}'/'encoder_wjct'/'model.pth',deep/'outputs'/f'seed{seed}'/'encoder_wjct'/'best.pth']:
            if cp(cand,dst):n+=1;break
    for seed in cfg['seeds']:
        dst=ROOT/'outputs'/'reference_tmsr'/'wolfset'/f'seed{seed}'/'model.pth'
        for cand in [wolf/'outputs'/f'seed{seed}'/'encoder_wjct'/'model.pth',wolf/'outputs'/f'seed{seed}'/'encoder_wjct'/'best.pth']:
            if cp(cand,dst):n+=1;break
    # Copy any completed fair component checkpoints from the previous reviewer patch.
    for seed in cfg['seeds']:
        for v in cfg['context_training']['variants']:
            src=patch/'outputs'/'component_ablation'/f'seed{seed}'/v/'model.pth';dst=ROOT/'outputs'/'component_ablation'/f'seed{seed}'/v/'model.pth'
            if not dst.exists() and cp(src,dst):n+=1
    print('Imported checkpoint count:',n)
if __name__=='__main__':main()
