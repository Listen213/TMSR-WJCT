#!/usr/bin/env python3
from pathlib import Path
import os,sys,pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.common import load_cfg

def mark(p):return 'OK' if Path(p).exists() else 'MISSING'
def main():
    c=load_cfg();sr=c['source_projects'];sp=c['shipsear_inputs'];seeds=c['training']['core_seeds'];rows=[]
    envmap={'shipsear_root':'SHIPSEAR_MAIN_ROOT','deepship_root':'DEEPSHIP_MAIN_ROOT','wolfset_root':'WOLFSET_MAIN_ROOT','eswa_extra_root':'ESWA_EXTRA_ROOT','noise_final_root':'SHIPSEAR_NOISE_ROOT'}; roots={k:Path(os.getenv(envmap[k],v)) for k,v in sr.items()}
    checks=[('ShipsEar source project',roots['shipsear_root']),('DeepShip source project',roots['deepship_root']),('Wolfset source project',roots['wolfset_root']),('ESWA extra project',roots['eswa_extra_root']),('Noise final project',roots['noise_final_root'])]
    for name,p in checks: rows.append({'item':name,'path':str(p),'status':mark(p),'action':'reuse; never retrain'})
    sh=roots['shipsear_root'];ex=roots['eswa_extra_root']
    for s in seeds:
        w=sh/sp['wjct_checkpoint_pattern_rel'].format(seed=s); ce=ex/sp['ce_checkpoint_pattern_from_extra'].format(seed=s)
        rows += [
            {'item':f'WJCT seed{s}','path':str(w),'status':mark(w),'action':'reuse for worst_jk_bag'},
            {'item':f'CE seed{s}','path':str(ce),'status':mark(ce),'action':'reference only; no retraining'},
        ]
    cb=sh/sp['cbjs_seed48_checkpoint_rel'];rows.append({'item':'Full+Bag seed48','path':str(cb),'status':mark(cb),'action':'reuse if present; otherwise train only this missing seed'})
    out=ROOT/'reports'/'server_reuse_inventory.csv';pd.DataFrame(rows).to_csv(out,index=False)
    print(pd.DataFrame(rows).to_string(index=False));print('\nSaved:',out)
    print('\nMinimal new training in core mode: context_full x3, full_bag x2 (seed48 reused if present), mean_jk_bag x3. worst_jk_bag x0 if main WJCT checkpoints exist.')
if __name__=='__main__':main()
