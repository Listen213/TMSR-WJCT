#!/usr/bin/env python3
"""Evaluate the exact robustness checkpoints on the clean official ShipsEar test subset.

This performs forward inference only. It never trains or updates a model.
The clean cache is built locally under this project using the same waveform
preprocessing and Log-Mel frontend as the source noise-cache builder.
"""
from __future__ import annotations
import argparse, math, os, sys
from pathlib import Path
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from common import load_cfg, resolved_paths, log1p_z, full_contiguous_contexts, metrics, read_csv, write_csv, write_json
from models.tmsr_net import build_tmsr


def resample_mono(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if x.ndim == 2:
        x = x.mean(axis=1)
    if int(orig_sr) == int(target_sr):
        return np.asarray(x, dtype=np.float32)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(orig_sr), int(target_sr))
    return np.asarray(resample_poly(x, int(target_sr)//g, int(orig_sr)//g), dtype=np.float32)


def source_cfg_and_table(main_root: Path, raw_root: Path):
    cfg_path = main_root / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Main project config not found: {cfg_path}")
    src_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    # Import the exact metadata/class mapping used by the main project.
    if str(main_root) not in sys.path:
        sys.path.insert(0, str(main_root))
    try:
        from data.shipsear_meta import load_recording_table
    except Exception as exc:
        raise RuntimeError(f"Cannot import data.shipsear_meta from {main_root}: {exc}") from exc
    table = load_recording_table(raw_root)
    return src_cfg, table


def build_clean_cache(cache_path: Path, main_root: Path, raw_root: Path, force: bool = False):
    if cache_path.exists() and not force:
        obj = torch.load(cache_path, map_location="cpu", weights_only=False)
        required = {"x", "y", "recording_id", "clip_index", "global_index"}
        if required.issubset(obj) and len(obj["y"]) > 0:
            print(f"[REUSE] clean cache: {cache_path} shape={tuple(obj['x'].shape)}")
            return obj
        print("[WARN] Existing clean cache has an unexpected schema; rebuilding it.")

    try:
        import soundfile as sf
        import torchaudio
    except Exception as exc:
        raise RuntimeError("Clean cache building requires soundfile and torchaudio in the server environment.") from exc

    src_cfg, table = source_cfg_and_table(main_root, raw_root)
    p = src_cfg["profile"]
    sr = int(p["sample_rate"])
    clip_seconds = float(p["clip_seconds"])
    n_samples = int(round(sr * clip_seconds))
    test_ids = set(int(v) for vals in src_cfg["benchmark"]["fixed_test_ids"].values() for v in vals)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_fft=int(p["n_fft"]),
        win_length=int(p["win_length"]),
        hop_length=int(p["hop_length"]),
        n_mels=int(p["n_mels"]),
        power=float(p["power"]),
        center=bool(p["center"]),
        norm=None,
        mel_scale=str(p["mel_scale"]),
    ).to(device)

    xs, ys, rids, cis, gidxs = [], [], [], [], []
    global_index = 0
    for rec in table.itertuples(index=False):
        wav, orig_sr = sf.read(str(rec.path), dtype="float32", always_2d=False)
        wav = resample_mono(wav, int(orig_sr), sr)
        nclip = int(math.floor(len(wav) / n_samples))
        rid = int(rec.recording_id)
        if rid not in test_ids:
            global_index += nclip
            continue
        for ci in range(nclip):
            chunk = wav[ci*n_samples:(ci+1)*n_samples].astype(np.float32, copy=False)
            if bool(p.get("waveform_zscore", False)):
                chunk = (chunk - chunk.mean()) / (chunk.std() + 1e-8)
            with torch.no_grad():
                # Same shape/order as the source project's noisy cache builder: [1, n_mels, frames].
                feat = mel(torch.from_numpy(chunk[None, :]).to(device)).unsqueeze(1).cpu().float()[0]
            xs.append(feat)
            ys.append(int(rec.label))
            rids.append(rid)
            cis.append(int(ci))
            gidxs.append(int(global_index))
            global_index += 1

    expected = int(src_cfg["benchmark"]["expected_test_clips"])
    if len(ys) != expected:
        raise RuntimeError(f"Clean test cache has {len(ys)} clips; source config expects {expected}.")
    obj = {
        "x": torch.stack(xs).float(),
        "y": torch.tensor(ys, dtype=torch.long),
        "recording_id": torch.tensor(rids, dtype=torch.long),
        "clip_index": torch.tensor(cis, dtype=torch.long),
        "global_index": torch.tensor(gidxs, dtype=torch.long),
        "noise_type": "clean",
        "snr_db": None,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, cache_path)
    print(f"[BUILD] clean cache: {cache_path} shape={tuple(obj['x'].shape)} device={device}")
    return obj


def checkpoint_for(model_name: str, seed: int, main_root: Path, extra_root: Path) -> Path:
    if model_name == "TMSR-WJCT":
        return main_root / "outputs" / f"seed{seed}" / "encoder_wjct" / "model.pth"
    if model_name == "TMSR-CE":
        return extra_root / "outputs" / "robustness_models" / "ce" / "shipsear" / f"seed{seed}" / "model.pth"
    raise ValueError(model_name)


def load_state(path: Path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    state = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    if not isinstance(state, dict):
        raise RuntimeError(f"Unsupported checkpoint format: {path}")
    if state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}
    return state


def evaluate(model_name, seed, checkpoint, cache_obj, main_root, local_cfg, device):
    src_cfg = yaml.safe_load((main_root / "config.yaml").read_text(encoding="utf-8"))
    model = build_tmsr(src_cfg["model"])
    model.load_state_dict(load_state(checkpoint), strict=True)
    model.to(device).eval()
    eps = float(src_cfg.get("frontend", {}).get("eps", local_cfg["experiment"]["epsilon"]))
    batch_size = int(src_cfg.get("profile", {}).get("batch_size", local_cfg["experiment"]["batch_size"]))
    x = log1p_z(cache_obj["x"], eps)
    y = cache_obj["y"].cpu().numpy().astype(int)
    rid = cache_obj["recording_id"].cpu().numpy().astype(int)
    ci = cache_obj["clip_index"].cpu().numpy().astype(int)
    logits = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            logits.append(model(x[start:start+batch_size].float().to(device)).cpu().numpy())
    z = np.concatenate(logits, axis=0)
    m3 = metrics(y, z.argmax(axis=1))
    contexts = full_contiguous_contexts(rid, ci, k=int(local_cfg["experiment"]["context_chunks"]),
                                        stride=int(local_cfg["experiment"]["context_chunks"]))
    if not contexts:
        raise RuntimeError("No complete clean 30-s contexts found.")
    Z = np.stack([z[q] for q in contexts], axis=0)
    Y = np.asarray([y[q[0]] for q in contexts], dtype=int)
    m30 = metrics(Y, Z.mean(axis=1).argmax(axis=1))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "seed": int(seed), "model": model_name, "condition": "clean", "noise": "clean", "snr_db": "clean",
        "acc3_pct": 100.0*m3["accuracy"], "f1_3_pct": 100.0*m3["macro_f1"],
        "acc30_pct": 100.0*m30["accuracy"], "f1_30_pct": 100.0*m30["macro_f1"],
        "n_test_clips": int(len(y)), "n_full30": int(len(contexts)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-inference", action="store_true", help="Re-run clean forward inference; does not train.")
    ap.add_argument("--force-cache", action="store_true", help="Rebuild the local clean feature cache from raw audio.")
    args = ap.parse_args()
    cfg = load_cfg()
    paths = resolved_paths(cfg)
    main_root, extra_root = paths["shipsear_project"], paths["extra_project"]
    raw_root = Path(os.getenv("SHIPSEAR_RAW_ROOT", str(paths["raw_shipsear"])))
    if not main_root.exists():
        raise FileNotFoundError(f"Main project not found: {main_root}")
    if not extra_root.exists():
        raise FileNotFoundError(f"Extra project not found: {extra_root}")
    cache_path = ROOT / "cache" / "clean_test.pt"
    cache_obj = build_clean_cache(cache_path, main_root, raw_root, force=args.force_cache)

    out_path = ROOT / "outputs" / "clean_reference_all_runs.csv"
    rows = read_csv(out_path)
    seeds = [int(s) for s in cfg["experiment"]["seeds"]]
    expected = {(m, s) for m in ("TMSR-CE", "TMSR-WJCT") for s in seeds}
    existing = {(str(r.get("model")), int(float(r["seed"]))) for r in rows if r.get("seed") not in (None, "")}
    if args.force_inference:
        rows = []
        existing = set()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for model_name in ("TMSR-CE", "TMSR-WJCT"):
        for seed in seeds:
            key = (model_name, seed)
            if key in existing:
                print(f"[REUSE] clean reference {model_name} seed={seed}")
                continue
            ck = checkpoint_for(model_name, seed, main_root, extra_root)
            if not ck.exists():
                raise FileNotFoundError(f"Required checkpoint missing: {ck}")
            row = evaluate(model_name, seed, ck, cache_obj, main_root, cfg, device)
            rows = [r for r in rows if not (str(r.get("model")) == model_name and int(float(r["seed"])) == seed)]
            rows.append(row)
            write_csv(out_path, rows)
            print(f"[CLEAN] {model_name} seed={seed} 3s={row['acc3_pct']:.2f}% 30s={row['acc30_pct']:.2f}% F1-30={row['f1_30_pct']:.2f}% n30={row['n_full30']}")
    final_keys = {(str(r.get("model")), int(float(r["seed"]))) for r in rows}
    missing = sorted(expected - final_keys)
    if missing:
        raise RuntimeError(f"Clean reference table incomplete; missing: {missing}")

    summary = []
    for model_name in ("TMSR-CE", "TMSR-WJCT"):
        q = [r for r in rows if str(r.get("model")) == model_name]
        out = {"model": model_name, "n_seeds": len(q)}
        for key in ("acc3_pct", "f1_3_pct", "acc30_pct", "f1_30_pct"):
            vals = np.asarray([float(r[key]) for r in q], dtype=float)
            out[f"{key}_mean"] = float(vals.mean())
            out[f"{key}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary.append(out)
    write_csv(ROOT / "paper_tables" / "table_clean_reference_summary.csv", summary)
    write_json(ROOT / "reports" / "clean_reference_run_summary.json", {
        "main_project_root": str(main_root), "extra_project_root": str(extra_root),
        "raw_shipsear_root": str(raw_root), "device": str(device), "clean_rows": len(rows),
        "n_test_clips": int(len(cache_obj["y"])), "n_full30": int(rows[0]["n_full30"]),
        "note": "Exact robustness checkpoints evaluated on the clean official test subset; no training was performed."
    })
    print("[DONE] clean reference rows:", len(rows))
    print("[DONE] clean summary:", ROOT / "paper_tables" / "table_clean_reference_summary.csv")

if __name__ == "__main__":
    main()
