#!/usr/bin/env python3
"""Class-wise error analysis at mild and severe noise levels; forward inference only."""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from common import load_cfg, resolved_paths, log1p_z, full_contiguous_contexts
from run_noise_comparison import checkpoint_for, read_checkpoint
from models.tmsr_net import build_tmsr

MODELS = ("TMSR-CE", "TMSR-WJCT")
NOISES = ("white", "pink", "impulsive")
SNRS = (20, 0)
CLASS_NAMES = ("A", "B", "C", "D", "E")


def main():
    cfg = load_cfg()
    paths = resolved_paths(cfg)
    main_root, extra_root = paths["shipsear_project"], paths["extra_project"]
    source_cfg = yaml.safe_load((main_root / "config.yaml").read_text(encoding="utf-8"))
    model_cfg = source_cfg["model"]
    eps = float(source_cfg.get("frontend", {}).get("eps", cfg["experiment"]["epsilon"]))
    batch_size = int(source_cfg.get("profile", {}).get("batch_size", cfg["experiment"]["batch_size"]))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in cfg["experiment"]["seeds"]]
    noise_dir = main_root / "cache" / "noise"

    cache_meta = None
    contexts = None
    Y = None
    cache_objects = {}
    for noise in NOISES:
        for snr in SNRS:
            path = noise_dir / f"{noise}_snr{snr}.pt"
            if not path.exists():
                raise FileNotFoundError(path)
            obj = torch.load(path, map_location="cpu", weights_only=False)
            cache_objects[(noise, snr)] = obj
            if cache_meta is None:
                cache_meta = (obj["recording_id"].cpu().numpy().astype(int), obj["clip_index"].cpu().numpy().astype(int))
                contexts = full_contiguous_contexts(cache_meta[0], cache_meta[1],
                                                    k=int(cfg["experiment"]["context_chunks"]),
                                                    stride=int(cfg["experiment"]["context_chunks"]))
                Y = np.asarray([obj["y"].cpu().numpy().astype(int)[q[0]] for q in contexts], dtype=int)
            else:
                rid = obj["recording_id"].cpu().numpy().astype(int)
                ci = obj["clip_index"].cpu().numpy().astype(int)
                if not np.array_equal(rid, cache_meta[0]) or not np.array_equal(ci, cache_meta[1]):
                    raise RuntimeError(f"Test metadata mismatch in {path}")

    # confusion_by_model_condition stores per-seed row-normalized matrices; averaging them
    # treats seeds as repeated model fits, not as new independent test recordings.
    confusion_by_model_condition = {(m, n, s): [] for m in MODELS for n in NOISES for s in SNRS}
    metric_rows = []
    for model_name in MODELS:
        for seed in seeds:
            ck = checkpoint_for(model_name, seed, main_root, extra_root)
            if not ck.exists():
                raise FileNotFoundError(f"Required checkpoint missing: {ck}")
            model = build_tmsr(model_cfg)
            model.load_state_dict(read_checkpoint(ck), strict=True)
            model.to(device).eval()
            print(f"[CLASSWISE] loaded {model_name} seed={seed}")
            with torch.no_grad():
                for noise in NOISES:
                    for snr in SNRS:
                        obj = cache_objects[(noise, snr)]
                        x = log1p_z(obj["x"], eps)
                        y_clip = obj["y"].cpu().numpy().astype(int)
                        z_parts = []
                        for start in range(0, len(x), batch_size):
                            z_parts.append(model(x[start:start+batch_size].float().to(device)).cpu().numpy())
                        z = np.concatenate(z_parts, axis=0)
                        Z = np.stack([z[q] for q in contexts], axis=0)
                        pred = Z.mean(axis=1).argmax(axis=1)
                        cm = confusion_matrix(Y, pred, labels=list(range(5)))
                        row_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
                        confusion_by_model_condition[(model_name, noise, snr)].append(row_norm)
                        prec, rec, f1, support = precision_recall_fscore_support(
                            Y, pred, labels=list(range(5)), zero_division=0)
                        for ci, cname in enumerate(CLASS_NAMES):
                            metric_rows.append({
                                "model": model_name, "seed": seed, "noise": noise, "snr_db": snr,
                                "class": cname, "precision_pct": 100*float(prec[ci]),
                                "recall_pct": 100*float(rec[ci]), "f1_pct": 100*float(f1[ci]),
                                "support_contexts": int(support[ci]), "n_full30": int(len(Y)),
                            })
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    by_seed = pd.DataFrame(metric_rows)
    by_seed.to_csv(ROOT / "paper_tables" / "table_noise_classwise_metrics_by_seed.csv", index=False)
    summary = by_seed.groupby(["model", "noise", "snr_db", "class"], as_index=False).agg(
        n_seeds=("seed", "nunique"), precision_mean_pct=("precision_pct", "mean"),
        precision_std_pct=("precision_pct", "std"), recall_mean_pct=("recall_pct", "mean"),
        recall_std_pct=("recall_pct", "std"), f1_mean_pct=("f1_pct", "mean"),
        f1_std_pct=("f1_pct", "std"), support_contexts=("support_contexts", "mean"))
    summary.to_csv(ROOT / "paper_tables" / "table_noise_classwise_metrics_summary.csv", index=False)

    delta_rows = []
    deltas = {}
    for noise in NOISES:
        for snr in SNRS:
            means = {}
            for model_name in MODELS:
                mats = confusion_by_model_condition[(model_name, noise, snr)]
                if len(mats) != len(seeds):
                    raise RuntimeError(f"Incomplete confusion matrices for {model_name}/{noise}/{snr}: {len(mats)}")
                means[model_name] = np.mean(np.stack(mats, axis=0), axis=0)
            delta = 100.0 * (means["TMSR-WJCT"] - means["TMSR-CE"])
            deltas[(noise, snr)] = delta
            for i, true_name in enumerate(CLASS_NAMES):
                for j, pred_name in enumerate(CLASS_NAMES):
                    delta_rows.append({"noise": noise, "snr_db": snr, "true_class": true_name,
                                       "predicted_class": pred_name,
                                       "delta_row_normalized_confusion_pp": float(delta[i, j]),
                                       "interpretation": "positive diagonal means improved class recall; negative off-diagonal means reduced confusion into that predicted class"})
    pd.DataFrame(delta_rows).to_csv(ROOT / "paper_tables" / "table_noise_confusion_delta.csv", index=False)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 7.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "savefig.bbox": "tight"})
    vmax = max(5.0, max(float(np.max(np.abs(v))) for v in deltas.values()))
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.6), constrained_layout=True)
    im = None
    for row_idx, snr in enumerate((20, 0)):
        for col_idx, noise in enumerate(NOISES):
            ax = axes[row_idx, col_idx]
            data = deltas[(noise, snr)]
            im = ax.imshow(data, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax), aspect="equal")
            ax.set_title(f"{noise.capitalize()} noise", pad=5, fontweight="semibold")
            ax.set_xticks(range(5), CLASS_NAMES)
            ax.set_yticks(range(5), CLASS_NAMES)
            ax.set_xlabel("Predicted class")
            if col_idx == 0:
                ax.set_ylabel(f"SNR = {snr} dB\nTrue class")
            else:
                ax.set_ylabel("True class")
            for i in range(5):
                for j in range(5):
                    v = data[i, j]
                    ax.text(j, i, f"{v:+.0f}", ha="center", va="center", fontsize=6.3,
                            color="white" if abs(v) > 0.58*vmax else "black")
            ax.set_xticks(np.arange(-.5, 5, 1), minor=True)
            ax.set_yticks(np.arange(-.5, 5, 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.8)
            ax.tick_params(which="minor", bottom=False, left=False)
            for sp in ax.spines.values():
                sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.025)
    cb.set_label("WJCT − CE (row-normalized confusion, pp)")
    out = ROOT / "figures"; out.mkdir(exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"fig_noise_confusion_delta_30s.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)
    report = {
        "status": "PASS", "models": list(MODELS), "seeds": seeds,
        "noise_types": list(NOISES), "snr_db": list(SNRS), "n_contexts": int(len(Y)),
        "class_names": list(CLASS_NAMES),
        "note": f"Confusion deltas are differences between seed-averaged row-normalized confusion matrices on the same {len(Y)} full 30-s contexts. This is a diagnostic, not a separate significance test.",
    }
    (ROOT / "reports" / "noise_classwise_analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("[FIGURE]", out / "fig_noise_confusion_delta_30s.pdf")

if __name__ == "__main__":
    main()
