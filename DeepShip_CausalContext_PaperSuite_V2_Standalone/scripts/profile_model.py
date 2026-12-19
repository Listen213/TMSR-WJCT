#!/usr/bin/env python3
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg
from models.tmsr_net import build_tmsr,build_sema,count_params,count_trainable,neural_macs,gate_macs,state_bytes
cfg=load_cfg(ROOT);e=build_tmsr(cfg);s=build_sema(cfg,e).freeze_encoder();ep=count_params(e);sp=count_params(s);em=neural_macs(e);print(f'DEEPSHIP MAIN PROFILE encoderParams={ep:,} per-new-3s MACs={em/1e6:.3f}M classes={cfg["model"]["num_classes"]}');print(f'PARAMETER-FREE CUMMEAN state: {cfg["model"]["num_classes"]} logit sums + count ≈ {(cfg["model"]["num_classes"]+1)*4} bytes fp32');print(f'SEMA ABLATION totalParams={sp:,} gateTrainable={count_trainable(s):,} gateMACs={gate_macs(s)/1e6:.4f}M state={state_bytes(s)} bytes')
