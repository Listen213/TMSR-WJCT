#!/usr/bin/env python3
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from utils import load_cfg
from models.tmsr_net import build_tmsr,build_sema,count_params,count_trainable,neural_macs,gate_macs,state_bytes

def main():
 cfg=load_cfg(ROOT);e=build_tmsr(cfg);s=build_sema(cfg,e).freeze_encoder();smhl=int(cfg['benchmark']['paper_reference']['smhl_params']);ep=count_params(e);sp=count_params(s);em=neural_macs(e);print(f'MAIN PROFILE encoderParams={ep:,} compression_vs_SMHL={smhl/ep:.1f}x per-new-3s MACs={em/1e6:.3f}M');print(f'PARAMETER-FREE CUMMEAN state: 5 logit sums + count ≈ 24 bytes fp32');print(f'SEMA ABLATION totalParams={sp:,} gateTrainable={count_trainable(s):,} gateMACs={gate_macs(s)/1e6:.4f}M state={state_bytes(s)} bytes')
if __name__=='__main__':main()
