#!/usr/bin/env python3
from pathlib import Path
from common import load_cfg, resolved_paths, read_csv, rows_complete, safe_exists

def main():
    cfg = load_cfg()
    p = resolved_paths(cfg)
    main_root, extra_root = p["shipsear_project"], p["extra_project"]
    print("=== Noise robustness path audit ===")
    print("Main project:", main_root, "exists=", safe_exists(main_root))
    print("Extra project:", extra_root, "exists=", safe_exists(extra_root))
    main_table = main_root / "paper_tables" / "table_noise_all_runs.csv"
    bundled = p["bundled_wjct_runs"]
    rows = read_csv(main_table) if safe_exists(main_table) else read_csv(bundled)
    print("WJCT result table:", main_table if safe_exists(main_table) else bundled)
    print("WJCT rows:", len(rows), "complete=", rows_complete(rows, cfg))
    seeds = cfg["experiment"]["seeds"]
    wjct = [main_root / "outputs" / f"seed{s}" / "encoder_wjct" / "model.pth" for s in seeds]
    ce = [extra_root / "outputs" / "robustness_models" / "ce" / "shipsear" / f"seed{s}" / "model.pth" for s in seeds]
    print("WJCT checkpoints:", sum(safe_exists(q) for q in wjct), "/", len(wjct))
    print("TMSR-CE checkpoints:", sum(safe_exists(q) for q in ce), "/", len(ce))
    noise_dir = main_root / "cache" / "noise"
    cache_names = [f"{n}_snr{s}.pt" for n in cfg["experiment"]["noise_types"] for s in cfg["experiment"]["snr_db"]]
    print("Noise caches:", sum(safe_exists(noise_dir/n) for n in cache_names), "/", len(cache_names))
    if not rows_complete(rows, cfg):
        print("NOTE: WJCT table is incomplete; the runner will infer only missing seeds if checkpoints/caches exist.")
    if sum(safe_exists(q) for q in ce) < len(ce):
        print("NOTE: Missing TMSR-CE weights will NOT be retrained. Available seeds will be evaluated; missing seeds are reported.")
    print("Audit finished. This script does not train or modify any model.")

if __name__ == "__main__":
    main()
