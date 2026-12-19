#!/usr/bin/env python3
from __future__ import annotations
from pathlib import Path
import csv, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CFG_PATH = ROOT / "config.yaml"

def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, "r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def get_rows():
    rows = read_csv(ROOT / "outputs" / "noise_comparison_all_runs.csv")
    if rows:
        return rows
    # Plot-only fallback: real, already-completed WJCT results bundled with this project.
    rows = read_csv(ROOT / "data" / "tmsr_wjct_noise_all_runs.csv")
    for r in rows:
        r["model"] = "TMSR-WJCT"
    return rows

def aggregate(rows, noise, model, metric_key):
    q = [r for r in rows if str(r.get("noise")) == noise and str(r.get("model")) == model]
    out = []
    for snr in sorted(set(int(float(r["snr_db"])) for r in q)):
        z = np.asarray([float(r[metric_key]) for r in q if int(float(r["snr_db"])) == snr
                        and r.get(metric_key, "") not in ("", None)], dtype=float)
        if len(z):
            out.append((snr, float(z.mean()), float(z.std(ddof=1)) if len(z) > 1 else 0.0, len(z)))
    return out

def make_figure(rows, metric_key, ylabel, filename, ypad=4):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    })
    noise_order = [
        ("white", "(a) White noise"),
        ("pink", "(b) Pink noise"),
        ("impulsive", "(c) Impulsive noise"),
    ]
    styles = {
        "TMSR-CE": {"color": "#0072B2", "marker": "o", "linestyle": "-", "zorder": 3},
        "TMSR-WJCT": {"color": "#009E73", "marker": "s", "linestyle": "-", "zorder": 4},
    }
    models = [m for m in ["TMSR-CE", "TMSR-WJCT"] if any(str(r.get("model")) == m for r in rows)]
    if not models:
        raise RuntimeError("No model rows available to plot.")
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.75), sharey=True)
    all_vals = []
    legend_handles, legend_labels = [], []
    for ax, (noise, title) in zip(axes, noise_order):
        ax.set_title(title, loc="left", pad=6, fontweight="semibold")
        for model in models:
            pts = aggregate(rows, noise, model, metric_key)
            if not pts:
                continue
            x = np.asarray([p[0] for p in pts], dtype=float)
            mean = np.asarray([p[1] for p in pts], dtype=float)
            sd = np.asarray([p[2] for p in pts], dtype=float)
            st = styles.get(model, {"color": "#666666", "marker": "o", "linestyle": "-"})
            line, = ax.plot(x, mean, label=model, color=st["color"], marker=st["marker"],
                            linestyle=st["linestyle"], linewidth=1.8, markersize=4.2,
                            markeredgewidth=0.6, markeredgecolor="white", zorder=st["zorder"])
            ax.fill_between(x, np.maximum(0, mean-sd), np.minimum(100, mean+sd),
                            color=st["color"], alpha=0.14, linewidth=0, zorder=1)
            all_vals.extend((mean-sd).tolist()); all_vals.extend((mean+sd).tolist())
            if model not in legend_labels:
                legend_handles.append(line); legend_labels.append(model)
        ax.set_xlabel("SNR (dB)", labelpad=3)
        ax.set_xticks([0, 5, 10, 20])
        ax.set_xlim(-1, 21)
        ax.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.27, color="#9CA3AF")
        ax.tick_params(direction="out", length=2.8, width=0.65)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#687385")
    axes[0].set_ylabel(ylabel, labelpad=4)
    if all_vals:
        lo = max(0, 5 * math.floor((min(all_vals)-ypad) / 5))
        hi = min(100, 5 * math.ceil((max(all_vals)+ypad) / 5))
        if hi <= lo:
            hi = min(100, lo+10)
        axes[0].set_ylim(lo, hi)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.84, bottom=0.25, wspace=0.16)
    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc="lower center", ncol=len(legend_labels),
                   frameon=False, bbox_to_anchor=(0.5, 0.005), handlelength=2.2,
                   columnspacing=1.8)
    out = ROOT / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{filename}.pdf")
    fig.savefig(out / f"{filename}.svg")
    fig.savefig(out / f"{filename}.png", dpi=600)
    plt.close(fig)
    print("[FIGURE]", out / f"{filename}.pdf")
    print("[FIGURE]", out / f"{filename}.png")

def paired_seed_filter(rows, models):
    # For a CE-vs-WJCT figure, use the same complete seed set for both models.
    if len(models) < 2:
        return rows
    conditions = {(n, int(s)) for n in ("white", "pink", "impulsive") for s in (20, 10, 5, 0)}
    complete_by_model = {}
    for model in models:
        by_seed = {}
        for r in rows:
            if str(r.get("model")) != model:
                continue
            seed = int(float(r["seed"]))
            by_seed.setdefault(seed, set()).add((str(r["noise"]), int(float(r["snr_db"]))))
        complete_by_model[model] = {seed for seed, got in by_seed.items() if conditions.issubset(got)}
    common = set.intersection(*(complete_by_model[m] for m in models)) if models else set()
    if common:
        print("Paired seeds used for plotted model comparison:", sorted(common))
        return [r for r in rows if str(r.get("model")) in models and int(float(r["seed"])) in common]
    print("[WARN] No common seed has a complete 12-condition grid for every model; plotting available rows separately.")
    return rows

def main():
    rows = get_rows()
    if not rows:
        raise FileNotFoundError("No noise result CSV found. Run scripts/run_noise_comparison.py first.")
    models = sorted(set(str(r.get("model", "TMSR-WJCT")) for r in rows))
    print("Available models:", models, "| rows:", len(rows))
    rows = paired_seed_filter(rows, models)
    print("Plotting rows after paired-seed filtering:", len(rows))
    make_figure(rows, "acc30_pct", "30-s accuracy (%)",
                "fig_noise_robustness_30s_accuracy")
    # Also export a short-context curve and a macro-F1 version for optional supplementary use.
    make_figure(rows, "acc3_pct", "3-s accuracy (%)",
                "fig_noise_robustness_3s_accuracy")
    make_figure(rows, "f1_30_pct", "30-s macro-F1 (%)",
                "fig_noise_robustness_30s_macro_f1")

if __name__ == "__main__":
    main()
