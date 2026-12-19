#!/usr/bin/env python3
from pathlib import Path
import torch, sys
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'cache'/'deepship_power_allclips.pt'
if not p.exists(): raise SystemExit(f'CACHE MISSING: {p}')
o=torch.load(p,map_location='cpu',weights_only=False); x=o['x']
finite=torch.isfinite(x)
print(f'CACHE shape={tuple(x.shape)} dtype={x.dtype} clips={len(o["y"])}')
print(f'FINITE={bool(finite.all())} nonfinite={int((~finite).sum())}')
if not bool(finite.all()): raise SystemExit(2)
xf=x.float(); print(f'min={float(xf.min()):.6g} max={float(xf.max()):.6g} mean={float(xf.mean()):.6g} std={float(xf.std()):.6g}')
print('CACHE VALIDATION PASS')
