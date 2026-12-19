#!/usr/bin/env python3
"""Audit that every synthetic-noise cache uses the same official test samples."""
from __future__ import annotations
import json, sys, os, hashlib, math
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from common import load_cfg, resolved_paths, full_contiguous_contexts, read_csv, write_csv, write_json

META_KEYS = ("y", "recording_id", "clip_index", "global_index")


def as_np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)



def audit_waveform_snr(main_root: Path, raw_root: Path, reference_meta: dict, conditions):
    """Reconstruct one deterministic test waveform and verify all configured SNR targets."""
    import soundfile as sf
    import yaml
    if str(main_root) not in sys.path:
        sys.path.insert(0, str(main_root))
    source_scripts = str(main_root / "scripts")
    if source_scripts not in sys.path:
        sys.path.insert(0, source_scripts)
    from data.shipsear_meta import load_recording_table
    from build_noisy_test_caches import add_snr, resample_mono

    src_cfg = yaml.safe_load((main_root / "config.yaml").read_text(encoding="utf-8"))
    table = load_recording_table(raw_root)
    rid = int(reference_meta["recording_id"][0])
    ci = int(reference_meta["clip_index"][0])
    global_index = int(reference_meta["global_index"][0])
    matches = table[table["recording_id"].astype(int) == rid]
    if len(matches) != 1:
        raise RuntimeError(f"Could not uniquely locate recording_id={rid} in ShipsEar metadata")
    rec = matches.iloc[0]
    wav, orig_sr = sf.read(str(rec["path"]), dtype="float32", always_2d=False)
    profile = src_cfg["profile"]
    target_sr = int(profile["sample_rate"])
    wav = resample_mono(wav, int(orig_sr), target_sr)
    n_samples = int(round(target_sr * float(profile["clip_seconds"])))
    clean = wav[ci*n_samples:(ci+1)*n_samples].astype(np.float32, copy=False)
    if len(clean) != n_samples:
        raise RuntimeError("Representative clean waveform clip is incomplete")
    base_seed = int(src_cfg["noise"]["deterministic_noise_seed"])
    rows = []
    errors = []
    for noise, snr in conditions:
        salt = int(hashlib.sha256(f"{noise}|{snr}|{global_index}".encode()).hexdigest()[:8], 16)
        noisy = add_snr(clean, noise, int(snr), base_seed + salt)
        residual = noisy.astype(np.float64) - clean.astype(np.float64)
        measured = 10.0 * math.log10((float(np.mean(clean.astype(np.float64)**2)) + 1e-12) /
                                     (float(np.mean(residual**2)) + 1e-12))
        diff = abs(measured - float(snr))
        status = "PASS" if diff <= 0.1 else "FAIL"
        row = {"recording_id": rid, "clip_index": ci, "global_index": global_index,
               "noise": noise, "target_snr_db": int(snr), "measured_snr_db": measured,
               "absolute_error_db": diff, "tolerance_db": 0.1, "status": status}
        rows.append(row)
        if status != "PASS":
            errors.append(row)
    return rows, errors

def main():
    cfg = load_cfg()
    paths = resolved_paths(cfg)
    main_root = paths["shipsear_project"]
    noise_dir = main_root / "cache" / "noise"
    expected_n = int(cfg.get("benchmark", {}).get("expected_test_clips", 767))
    local_clean = ROOT / "cache" / "clean_test.pt"
    conditions = [(n, int(s)) for n in cfg["experiment"]["noise_types"] for s in cfg["experiment"]["snr_db"]]
    loaded = {}
    for noise, snr in conditions:
        p = noise_dir / f"{noise}_snr{snr}.pt"
        if not p.exists():
            raise FileNotFoundError(f"Required noise cache missing: {p}")
        obj = torch.load(p, map_location="cpu", weights_only=False)
        required = {"x", *META_KEYS}
        if not required.issubset(obj):
            raise RuntimeError(f"Unexpected cache schema in {p}; keys={list(obj.keys())}")
        if len(obj["y"]) != expected_n:
            raise RuntimeError(f"{p}: expected {expected_n} clips, got {len(obj['y'])}")
        x = as_np(obj["x"])
        if x.ndim != 4 or not np.isfinite(x).all():
            raise RuntimeError(f"{p}: feature tensor invalid shape/values: {x.shape}")
        loaded[(noise, snr)] = obj

    reference_key = conditions[0]
    reference = loaded[reference_key]
    reference_meta = {k: as_np(reference[k]) for k in META_KEYS}
    reference_shape = tuple(as_np(reference["x"]).shape)
    audit_rows = []
    errors = []
    for noise, snr in conditions:
        obj = loaded[(noise, snr)]
        checks = {}
        for k in META_KEYS:
            checks[k] = bool(np.array_equal(reference_meta[k], as_np(obj[k])))
        checks["feature_shape"] = tuple(as_np(obj["x"]).shape) == reference_shape
        checks["finite_features"] = bool(np.isfinite(as_np(obj["x"])).all())
        ok = all(checks.values())
        if not ok:
            errors.append({"condition": f"{noise}_snr{snr}", "checks": checks})
        audit_rows.append({
            "noise": noise, "snr_db": snr, "n_clips": len(obj["y"]),
            "feature_shape": str(tuple(as_np(obj["x"]).shape)),
            "labels_match_reference": checks["y"],
            "recording_ids_match": checks["recording_id"],
            "clip_indices_match": checks["clip_index"],
            "global_indices_match": checks["global_index"],
            "feature_shape_match": checks["feature_shape"],
            "finite_features": checks["finite_features"],
            "status": "PASS" if ok else "FAIL",
        })

    rid = reference_meta["recording_id"].astype(int)
    ci = reference_meta["clip_index"].astype(int)
    y = reference_meta["y"].astype(int)
    k = int(cfg["experiment"]["context_chunks"])
    contexts = full_contiguous_contexts(rid, ci, k=k, stride=k)
    context_labels = np.asarray([y[q[0]] for q in contexts], dtype=int)
    mixed = [int(i) for i, q in enumerate(contexts) if len(set(y[q].tolist())) != 1]
    if mixed:
        errors.append({"context_label_mismatch_indices": mixed[:20]})
    class_clip_counts = {str(i): int((y == i).sum()) for i in range(5)}
    class_context_counts = {str(i): int((context_labels == i).sum()) for i in range(5)}

    raw_root = Path(os.getenv("SHIPSEAR_RAW_ROOT", str(paths["raw_shipsear"])))
    snr_rows, snr_errors = audit_waveform_snr(main_root, raw_root, reference_meta, conditions)
    errors.extend({"waveform_snr_check": e} for e in snr_errors)
    write_csv(ROOT / "paper_tables" / "table_waveform_snr_sanity_check.csv", snr_rows)

    clean_check = "NOT_CHECKED"
    if local_clean.exists():
        clean = torch.load(local_clean, map_location="cpu", weights_only=False)
        checks = {k: bool(np.array_equal(reference_meta[k], as_np(clean[k]))) for k in META_KEYS}
        checks["feature_shape"] = tuple(as_np(clean["x"]).shape) == reference_shape
        clean_check = "PASS" if all(checks.values()) else "FAIL"
        if clean_check == "FAIL":
            errors.append({"clean_cache_alignment": checks})

    result = {
        "status": "PASS" if not errors else "FAIL",
        "main_project_root": str(main_root), "noise_cache_count": len(conditions),
        "expected_test_clips": expected_n, "observed_test_clips": int(len(y)),
        "feature_shape": str(reference_shape), "context_chunks": k,
        "full_contiguous_contexts": int(len(contexts)),
        "expected_contexts_from_paper_suite": 70,
        "all_context_labels_homogeneous": not mixed,
        "class_clip_counts": class_clip_counts,
        "class_context_counts": class_context_counts,
        "waveform_snr_check_count": len(snr_rows),
        "waveform_snr_check_status": "PASS" if not snr_errors else "FAIL",
        "waveform_snr_checks": snr_rows,
        "clean_cache_alignment": clean_check,
        "errors": errors,
        "interpretation": "Metadata alignment checks do not independently estimate waveform SNR; SNR construction follows the source project's build_noisy_test_caches.py.",
    }
    write_csv(ROOT / "paper_tables" / "table_noise_protocol_audit.csv", audit_rows)
    write_json(ROOT / "reports" / "noise_protocol_audit.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(2)
    if len(contexts) != 70:
        raise SystemExit(f"Expected 70 full 30-s contexts, found {len(contexts)}")

if __name__ == "__main__":
    main()
