#!/usr/bin/env python3
"""Set data and neighboring project paths without changing experiment settings."""
from pathlib import Path
import argparse
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--data-root",type=Path,default=None,help="Directory containing ShipsEar, DeepShip and Wolfset")
a=p.parse_args()
root=Path(__file__).resolve().parent
data=(a.data_root or root).expanduser().resolve()
old="/root/autodl-tmp"
for path in root.glob("*/**/*"):
    if not path.is_file() or path.suffix not in {".yaml",".yml",".py",".sh"} or "results" in path.relative_to(root).parts: continue
    s=path.read_text(encoding="utf-8")
    if old not in s: continue
    for name in ("ShipsEar","DeepShip","Wolfset"):
        s=s.replace(old+"/"+name+"\n",str(data/name)+"\n")
        for end in ('"', "'", " ", ")"):
            s=s.replace(old+"/"+name+end,str(data/name)+end)
    s=s.replace(old,str(root))
    path.write_text(s,encoding="utf-8")
print("Project root:",root)
print("Raw data root:",data)
print("Configured source paths. Review the dataset paths in each config.yaml.")
