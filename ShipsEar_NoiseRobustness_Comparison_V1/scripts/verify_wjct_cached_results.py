#!/usr/bin/env python3
"""Re-evaluate one fixed WJCT seed and compare it with the cached 10-seed table.

This is a reproducibility spot-check, not training. It catches stale result tables,
frontend mismatches, or an evaluation protocol drift before final figures are used.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from common import load_cfg, resolved_paths, read_csv, write_json
from run_noise_comparison import checkpoint_for, evaluate_seed, normalize_wjct_rows


def main():
    cfg = load_cfg()
    paths = resolved_paths(cfg)
    main_root, extra_root = paths["shipsear_project"], paths["extra_project"]
    source_table = main_root / "paper_tables" / "table_noise_all_runs.csv"
    if not source_table.exists():
        source_table = paths["bundled_wjct_runs"]
    table = normalize_wjct_rows(read_csv(source_table))
    seed = 42
    expected = {(str(r["noise"]), int(r["snr_db"])): r for r in table if int(r["seed"]) == seed}
    if len(expected) != 12:
        raise RuntimeError(f"WJCT seed {seed} should have 12 cached noise conditions, found {len(expected)} in {source_table}")
    ck = checkpoint_for("TMSR-WJCT", seed, main_root, extra_root)
    if not ck.exists():
        raise FileNotFoundError(ck)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    actual_rows = evaluate_seed("TMSR-WJCT", seed, ck, main_root, cfg, device)
    metrics_to_check = ("acc3_pct", "f1_3_pct", "acc30_pct", "f1_30_pct", "n_full30")
    tolerance_pp = 0.03
    comparisons = []
    errors = []
    for actual in actual_rows:
        key = (str(actual["noise"]), int(actual["snr_db"]))
        ref = expected.get(key)
        if ref is None:
            errors.append({"condition": key, "error": "missing_cached_condition"})
            continue
        for metric in metrics_to_check:
            if metric not in ref or ref[metric] in (None, ""):
                errors.append({"condition": key, "metric": metric, "error": "missing_cached_metric"})
                continue
            av, rv = float(actual[metric]), float(ref[metric])
            diff = abs(av-rv)
            limit = 0 if metric == "n_full30" else tolerance_pp
            ok = diff <= limit
            comparisons.append({"seed": seed, "noise": key[0], "snr_db": key[1], "metric": metric,
                                "cached_value": rv, "recomputed_value": av, "absolute_difference": diff,
                                "tolerance": limit, "status": "PASS" if ok else "FAIL"})
            if not ok:
                errors.append({"condition": key, "metric": metric, "cached": rv, "recomputed": av,
                               "absolute_difference": diff, "tolerance": limit})
    result = {
        "status": "PASS" if not errors else "FAIL",
        "source_table": str(source_table), "checkpoint": str(ck), "seed": seed,
        "conditions_checked": len(actual_rows), "metric_comparisons": len(comparisons),
        "tolerance_percentage_points": tolerance_pp,
        "comparisons": comparisons, "errors": errors,
        "note": "Seed 42 was re-evaluated using the exact WJCT checkpoint and cached noisy features. No training was performed. A FAIL means the cached WJCT table must be investigated before reporting final results."
    }
    write_json(ROOT / "reports" / "wjct_cached_result_consistency.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(2)

if __name__ == "__main__":
    main()
