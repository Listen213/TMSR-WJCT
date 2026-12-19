#!/usr/bin/env python3
from __future__ import annotations
import argparse, os, subprocess, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from common import (load_cfg, resolved_paths, read_csv, write_csv, write_json,
                    log1p_z, full_contiguous_contexts, metrics, seed_is_complete,
                    rows_complete, safe_exists)
from models.tmsr_net import build_tmsr

def checkpoint_for(model_name, seed, main_root, extra_root):
    if model_name == "TMSR-WJCT":
        return main_root / "outputs" / f"seed{seed}" / "encoder_wjct" / "model.pth"
    if model_name == "TMSR-CE":
        return extra_root / "outputs" / "robustness_models" / "ce" / "shipsear" / f"seed{seed}" / "model.pth"
    raise ValueError(model_name)

def read_checkpoint(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    if not isinstance(state, dict):
        raise RuntimeError(f"Unsupported checkpoint format: {path}")
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    return state

def ensure_noise_caches(main_root, cfg):
    exp = cfg["experiment"]
    noise_dir = main_root / "cache" / "noise"
    required = [noise_dir / f"{n}_snr{s}.pt"
                for n in exp["noise_types"] for s in exp["snr_db"]]
    missing = [p for p in required if not safe_exists(p)]
    if not missing:
        return True
    builder = main_root / "scripts" / "build_noisy_test_caches.py"
    raw_root = Path(os.getenv("SHIPSEAR_RAW_ROOT", cfg["paths"]["raw_shipsear"]))
    if not safe_exists(builder):
        print("[WARN] Missing noise caches and source cache-builder:", builder)
        return False
    if not safe_exists(raw_root):
        print("[WARN] Missing noise caches and raw ShipsEar data:", raw_root)
        return False
    print(f"[INFO] {len(missing)} noise caches missing; rebuilding only missing cache conditions (no model training).")
    try:
        subprocess.run([sys.executable, str(builder)], cwd=str(main_root), check=True)
    except Exception as exc:
        print("[WARN] Noise-cache rebuild failed:", repr(exc))
        return False
    return all(p.exists() for p in required)

def evaluate_seed(model_name, seed, checkpoint, main_root, cfg, device):
    source_cfg_path = main_root / "config.yaml"
    model_cfg = cfg["experiment"]["model"]
    eps = float(cfg["experiment"]["epsilon"])
    batch_size = int(cfg["experiment"]["batch_size"])
    if safe_exists(source_cfg_path):
        try:
            import yaml
            source_cfg = yaml.safe_load(source_cfg_path.read_text(encoding="utf-8"))
            model_cfg = source_cfg.get("model", model_cfg)
            eps = float(source_cfg.get("frontend", {}).get("eps", eps))
        except Exception as exc:
            print("[WARN] Could not read source model config; using bundled config:", repr(exc))
    model = build_tmsr(model_cfg)
    state = read_checkpoint(checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    noise_dir = main_root / "cache" / "noise"
    exp = cfg["experiment"]
    out_rows = []
    with torch.no_grad():
        for noise in exp["noise_types"]:
            for snr in exp["snr_db"]:
                cache_path = noise_dir / f"{noise}_snr{snr}.pt"
                if not cache_path.exists():
                    raise FileNotFoundError(cache_path)
                obj = torch.load(cache_path, map_location="cpu", weights_only=False)
                x = log1p_z(obj["x"], eps)
                y = obj["y"].cpu().numpy().astype(int)
                rid = obj["recording_id"].cpu().numpy().astype(int)
                ci = obj["clip_index"].cpu().numpy().astype(int)
                parts = []
                for j in range(0, len(x), batch_size):
                    parts.append(model(x[j:j+batch_size].float().to(device)).cpu().numpy())
                z = np.concatenate(parts, axis=0)
                m3 = metrics(y, z.argmax(axis=1))
                contexts = full_contiguous_contexts(rid, ci, k=int(exp["context_chunks"]),
                                                    stride=int(exp["context_chunks"]))
                if not contexts:
                    raise RuntimeError(f"No full {exp['context_chunks']}-chunk contexts in {cache_path}")
                Z = np.stack([z[q] for q in contexts], axis=0)
                Y = np.asarray([y[q[0]] for q in contexts], dtype=int)
                pred30 = Z.mean(axis=1).argmax(axis=1)
                pred_first = Z[:, 0].argmax(axis=1)
                m30 = metrics(Y, pred30)
                mfirst = metrics(Y, pred_first)
                out_rows.append({
                    "seed": int(seed), "model": model_name, "noise": noise, "snr_db": int(snr),
                    "acc3_pct": 100.0*m3["accuracy"], "f1_3_pct": 100.0*m3["macro_f1"],
                    "fair3_pct": 100.0*mfirst["accuracy"], "fair3_f1_pct": 100.0*mfirst["macro_f1"],
                    "acc30_pct": 100.0*m30["accuracy"], "f1_30_pct": 100.0*m30["macro_f1"],
                    "gain_pp": 100.0*(m30["accuracy"]-mfirst["accuracy"]),
                    "n_full30": int(len(contexts))
                })
                print(f"[EVAL] {model_name} seed={seed} {noise:9s} SNR={snr:2d} dB | "
                      f"3s={100*m3['accuracy']:.2f}% 30s={100*m30['accuracy']:.2f}% n30={len(contexts)}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_rows

def normalize_wjct_rows(rows):
    out = []
    for r in rows:
        if "seed" not in r or "noise" not in r or "snr_db" not in r:
            continue
        q = dict(r)
        q["seed"] = int(float(q["seed"]))
        q["noise"] = str(q["noise"])
        q["snr_db"] = int(float(q["snr_db"]))
        q["model"] = "TMSR-WJCT"
        for k in ("acc3_pct", "f1_3_pct", "acc30_pct", "f1_30_pct", "gain_pp"):
            if k in q:
                q[k] = float(q[k])
        if "fair3_pct" not in q:
            q["fair3_pct"] = ""
        if "fair3_f1_pct" not in q:
            q["fair3_f1_pct"] = ""
        if "n_full30" in q:
            q["n_full30"] = int(float(q["n_full30"]))
        out.append(q)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true", help="Do not run any inference; reuse bundled/source results only.")
    ap.add_argument("--force-inference", action="store_true", help="Re-run inference for available checkpoints; never trains.")
    a = ap.parse_args()

    cfg = load_cfg()
    paths = resolved_paths(cfg)
    main_root, extra_root = paths["shipsear_project"], paths["extra_project"]
    out_dir = paths["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    device_req = cfg.get("runtime", {}).get("device", "cuda")
    device = torch.device("cuda:0" if str(device_req).startswith("cuda") and torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in cfg["experiment"]["seeds"]]

    # 1) Reuse the already completed WJCT noise experiment whenever possible.
    source_table = main_root / "paper_tables" / "table_noise_all_runs.csv"
    bundled_table = paths["bundled_wjct_runs"]
    if safe_exists(source_table):
        wjct_rows = normalize_wjct_rows(read_csv(source_table))
        print("[REUSE] WJCT noise table:", source_table, "rows=", len(wjct_rows))
    else:
        wjct_rows = normalize_wjct_rows(read_csv(bundled_table))
        print("[REUSE] bundled WJCT noise table:", bundled_table, "rows=", len(wjct_rows))

    # If WJCT rows are missing, evaluate only seeds without a complete set of 12 conditions.
    if not a.plot_only:
        if not rows_complete(wjct_rows, cfg) or a.force_inference:
            if ensure_noise_caches(main_root, cfg):
                for seed in seeds:
                    if a.force_inference or not seed_is_complete(wjct_rows, seed, cfg):
                        ck = checkpoint_for("TMSR-WJCT", seed, main_root, extra_root)
                        if not safe_exists(ck):
                            print("[WARN] WJCT checkpoint missing; skip seed", seed, ck)
                            continue
                        new = evaluate_seed("TMSR-WJCT", seed, ck, main_root, cfg, device)
                        wjct_rows = [r for r in wjct_rows if int(r["seed"]) != seed] + new
                        write_csv(out_dir / "tmsr_wjct_noise_all_runs.csv", wjct_rows)
            else:
                print("[WARN] Cannot complete missing WJCT rows because noise caches are unavailable.")
    write_csv(out_dir / "tmsr_wjct_noise_all_runs.csv", wjct_rows)

    # 2) CE-only model: reuse any completed local inference output, otherwise evaluate
    #    the already-trained CE checkpoint. No training occurs in this project.
    ce_path = out_dir / "tmsr_ce_noise_all_runs.csv"
    ce_rows = read_csv(ce_path)
    if not a.plot_only:
        if a.force_inference:
            ce_rows = []
        for seed in seeds:
            if not a.force_inference and seed_is_complete(ce_rows, seed, cfg):
                print("[REUSE] TMSR-CE noise rows already complete for seed", seed)
                continue
            ck = checkpoint_for("TMSR-CE", seed, main_root, extra_root)
            if not safe_exists(ck):
                print("[WARN] TMSR-CE checkpoint missing; NOT retraining; skip seed", seed, ck)
                continue
            if not ensure_noise_caches(main_root, cfg):
                print("[WARN] Noise caches unavailable; skip TMSR-CE seed", seed)
                continue
            ce_rows = [r for r in ce_rows if int(float(r["seed"])) != seed]
            ce_rows.extend(evaluate_seed("TMSR-CE", seed, ck, main_root, cfg, device))
            write_csv(ce_path, ce_rows)

    # 3) Merge model results; WJCT existing table remains the source of truth.
    combined = []
    for r in wjct_rows:
        q = dict(r)
        q["model"] = "TMSR-WJCT"
        combined.append(q)
    for r in ce_rows:
        q = dict(r)
        if "model" not in q or not q["model"]:
            q["model"] = "TMSR-CE"
        combined.append(q)
    # Deduplicate by (model, seed, noise, SNR), keeping the last row.
    unique = {}
    for r in combined:
        key = (str(r["model"]), int(float(r["seed"])), str(r["noise"]), int(float(r["snr_db"])))
        unique[key] = r
    combined = list(unique.values())
    combined.sort(key=lambda r: (str(r["model"]), str(r["noise"]), int(float(r["snr_db"])), int(float(r["seed"]))))
    write_csv(out_dir / "noise_comparison_all_runs.csv", combined)

    summary = []
    for model_name in sorted(set(str(r["model"]) for r in combined)):
        for noise in cfg["experiment"]["noise_types"]:
            for snr in cfg["experiment"]["snr_db"]:
                q = [r for r in combined if str(r["model"]) == model_name and str(r["noise"]) == noise
                     and int(float(r["snr_db"])) == int(snr)]
                if not q:
                    continue
                def vals(key):
                    return np.asarray([float(r[key]) for r in q if r.get(key, "") not in ("", None)], dtype=float)
                acc, f1 = vals("acc30_pct"), vals("f1_30_pct")
                summary.append({
                    "model": model_name, "noise": noise, "snr_db": int(snr), "n_seeds": int(len(q)),
                    "acc30_mean_pct": float(acc.mean()) if len(acc) else "",
                    "acc30_std_pct": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
                    "f1_30_mean_pct": float(f1.mean()) if len(f1) else "",
                    "f1_30_std_pct": float(f1.std(ddof=1)) if len(f1) > 1 else 0.0,
                    "acc3_mean_pct": float(vals("acc3_pct").mean()) if len(vals("acc3_pct")) else "",
                    "acc3_std_pct": float(vals("acc3_pct").std(ddof=1)) if len(vals("acc3_pct")) > 1 else 0.0,
                })
    write_csv(paths["table_dir"] / "table_noise_comparison_summary.csv", summary)
    write_json(paths["report_dir"] / "noise_comparison_run_summary.json", {
        "main_project_root": str(main_root), "extra_project_root": str(extra_root),
        "device": str(device), "seeds_requested": seeds,
        "wjct_rows": len(wjct_rows), "ce_rows": len(ce_rows), "combined_rows": len(combined),
        "models_in_combined_results": sorted(set(str(r["model"]) for r in combined)),
        "note": "No model training is performed. Existing WJCT results are reused; TMSR-CE is evaluated only from existing checkpoints."
    })
    print("[DONE] Combined rows:", len(combined))
    print("[DONE] Models:", sorted(set(str(r["model"]) for r in combined)))
    print("[DONE] Summary:", paths["table_dir"] / "table_noise_comparison_summary.csv")

if __name__ == "__main__":
    main()
