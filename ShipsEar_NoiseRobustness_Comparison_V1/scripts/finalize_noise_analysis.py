#!/usr/bin/env python3
"""Final paired statistics, degradation analysis, figures, and audit report."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "config.yaml"

MODELS = ("TMSR-CE", "TMSR-WJCT")
NOISES = ("white", "pink", "impulsive")
SNRS = (20, 10, 5, 0)
METRICS = ("acc30_pct", "f1_30_pct", "acc3_pct")
LABELS = {"acc30_pct": "30-s accuracy", "f1_30_pct": "30-s macro-F1", "acc3_pct": "3-s accuracy"}


def read_table(path):
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def holm_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    out = np.full(len(p), np.nan, dtype=float)
    good = np.where(np.isfinite(p))[0]
    if not len(good):
        return out
    order = good[np.argsort(p[good])]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m-rank) * p[idx])
        running = max(running, val)
        out[idx] = running
    return out


def paired_stats(differences):
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return {"n_pairs": 0, "mean_diff_pp": np.nan, "sd_diff_pp": np.nan,
                "ci95_low_pp": np.nan, "ci95_high_pp": np.nan, "bootstrap_ci95_low_pp": np.nan,
                "bootstrap_ci95_high_pp": np.nan, "t_stat": np.nan,
                "p_t": np.nan, "p_wilcoxon": np.nan, "cohens_dz": np.nan}
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    if n > 1 and sd > 0:
        sem = sd / math.sqrt(n)
        crit = float(stats.t.ppf(0.975, df=n-1))
        lo, hi = mean-crit*sem, mean+crit*sem
        t_stat, p_t = stats.ttest_1samp(d, 0.0)
        dz = mean/sd
    else:
        lo = hi = mean
        t_stat, p_t, dz = 0.0, 1.0, 0.0
    rng = np.random.default_rng(20261029)
    boot_idx = rng.integers(0, n, size=(20000, n))
    boot_means = d[boot_idx].mean(axis=1)
    boot_lo, boot_hi = np.quantile(boot_means, [0.025, 0.975])
    try:
        if np.allclose(d, 0):
            p_w = 1.0
        else:
            p_w = float(stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="auto").pvalue)
    except Exception:
        p_w = np.nan
    return {"n_pairs": n, "mean_diff_pp": mean, "sd_diff_pp": sd,
            "ci95_low_pp": float(lo), "ci95_high_pp": float(hi),
            "bootstrap_ci95_low_pp": float(boot_lo), "bootstrap_ci95_high_pp": float(boot_hi),
            "t_stat": float(t_stat), "p_t": float(p_t), "p_wilcoxon": p_w,
            "cohens_dz": float(dz)}


def paired_seed_data(df, metric, condition_filter=None, group_label="overall"):
    q = df.copy()
    if condition_filter is not None:
        q = condition_filter(q)
    # Average repeated conditions within each seed before the across-seed paired test.
    per = q.groupby(["model", "seed"], as_index=False)[metric].mean()
    pivot = per.pivot(index="seed", columns="model", values=metric)
    if not all(m in pivot.columns for m in MODELS):
        return [], None
    pivot = pivot.dropna(subset=list(MODELS))
    diffs = pivot["TMSR-WJCT"] - pivot["TMSR-CE"]
    raw = [{"scope": group_label, "metric": metric, "seed": int(seed),
            "ce_value_pct": float(pivot.loc[seed, "TMSR-CE"]),
            "wjct_value_pct": float(pivot.loc[seed, "TMSR-WJCT"]),
            "difference_wjct_minus_ce_pp": float(diffs.loc[seed])} for seed in pivot.index]
    return raw, diffs.to_numpy(dtype=float)


def compute_paired_statistics(df):
    stats_rows, raw_rows = [], []
    for metric in METRICS:
        # 12 per-condition comparisons, with paired seeds and Holm correction per metric family.
        start_idx = len(stats_rows)
        for noise in NOISES:
            for snr in SNRS:
                filt = lambda x, n=noise, s=snr: x[(x.noise == n) & (x.snr_db == s)]
                raw, diffs = paired_seed_data(df, metric, filt, f"condition:{noise}:SNR{snr}")
                raw_rows.extend(raw)
                row = {"scope": "condition", "group": noise, "snr_db": snr, "metric": metric}
                row.update(paired_stats(diffs if diffs is not None else []))
                stats_rows.append(row)
        end_idx = len(stats_rows)
        pvals = [r["p_wilcoxon"] for r in stats_rows[start_idx:end_idx]]
        adj = holm_adjust(pvals)
        t_adj = holm_adjust([r["p_t"] for r in stats_rows[start_idx:end_idx]])
        for r, p_adj, pt_adj in zip(stats_rows[start_idx:end_idx], adj, t_adj):
            r["p_wilcoxon_holm"] = float(p_adj) if np.isfinite(p_adj) else np.nan
            r["p_t_holm"] = float(pt_adj) if np.isfinite(pt_adj) else np.nan

        # Aggregate over SNR within each noise type, preserving one observation per seed.
        start_idx = len(stats_rows)
        for noise in NOISES:
            filt = lambda x, n=noise: x[x.noise == n]
            raw, diffs = paired_seed_data(df, metric, filt, f"noise_average:{noise}")
            raw_rows.extend(raw)
            row = {"scope": "noise_average", "group": noise, "snr_db": "all", "metric": metric}
            row.update(paired_stats(diffs if diffs is not None else []))
            stats_rows.append(row)
        pvals = [r["p_wilcoxon"] for r in stats_rows[start_idx:]]
        adj = holm_adjust(pvals)
        t_adj = holm_adjust([r["p_t"] for r in stats_rows[start_idx:]])
        for r, p_adj, pt_adj in zip(stats_rows[start_idx:], adj, t_adj):
            r["p_wilcoxon_holm"] = float(p_adj) if np.isfinite(p_adj) else np.nan
            r["p_t_holm"] = float(pt_adj) if np.isfinite(pt_adj) else np.nan

        # Aggregate over noise type at each SNR, one paired observation per seed.
        start_idx = len(stats_rows)
        for snr in SNRS:
            filt = lambda x, s=snr: x[x.snr_db == s]
            raw, diffs = paired_seed_data(df, metric, filt, f"snr_average:{snr}")
            raw_rows.extend(raw)
            row = {"scope": "snr_average", "group": "all_noise", "snr_db": snr, "metric": metric}
            row.update(paired_stats(diffs if diffs is not None else []))
            stats_rows.append(row)
        pvals = [r["p_wilcoxon"] for r in stats_rows[start_idx:]]
        adj = holm_adjust(pvals)
        t_adj = holm_adjust([r["p_t"] for r in stats_rows[start_idx:]])
        for r, p_adj, pt_adj in zip(stats_rows[start_idx:], adj, t_adj):
            r["p_wilcoxon_holm"] = float(p_adj) if np.isfinite(p_adj) else np.nan
            r["p_t_holm"] = float(pt_adj) if np.isfinite(pt_adj) else np.nan

        raw, diffs = paired_seed_data(df, metric, None, "overall_average:all_12_conditions")
        raw_rows.extend(raw)
        row = {"scope": "overall_average", "group": "all_conditions", "snr_db": "all", "metric": metric}
        row.update(paired_stats(diffs if diffs is not None else []))
        row["p_wilcoxon_holm"] = row["p_wilcoxon"]
        row["p_t_holm"] = row["p_t"]
        stats_rows.append(row)

    # Keep all metric-level seed differences for reproducibility.
    return stats_rows, raw_rows


def make_delta_heatmap(df):
    summary = df.groupby(["model", "noise", "snr_db"], as_index=False)["acc30_pct"].mean()
    ce = summary[summary.model == "TMSR-CE"].rename(columns={"acc30_pct": "ce_acc30_pct"})
    wj = summary[summary.model == "TMSR-WJCT"].rename(columns={"acc30_pct": "wjct_acc30_pct"})
    merged = ce[["noise", "snr_db", "ce_acc30_pct"]].merge(
        wj[["noise", "snr_db", "wjct_acc30_pct"]], on=["noise", "snr_db"], validate="one_to_one")
    merged["delta_acc30_pp"] = merged["wjct_acc30_pct"] - merged["ce_acc30_pct"]
    merged.to_csv(ROOT / "paper_tables" / "table_noise_delta_heatmap.csv", index=False)

    pivot = merged.pivot(index="noise", columns="snr_db", values="delta_acc30_pp").reindex(index=NOISES, columns=SNRS)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight"})
    vals = pivot.to_numpy(dtype=float)
    vmax = max(1.0, float(np.nanmax(np.abs(vals))))
    fig, ax = plt.subplots(figsize=(4.7, 2.55))
    im = ax.imshow(vals, aspect="auto", cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
    ax.set_xticks(range(len(SNRS)), [f"{s} dB" for s in SNRS])
    ax.set_yticks(range(len(NOISES)), ["White", "Pink", "Impulsive"])
    ax.set_xlabel("Signal-to-noise ratio")
    ax.set_title("WJCT gain over CE at 30-s context", loc="left", pad=8, fontweight="semibold")
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            color = "black" if abs(v) < 0.68*vmax else "white"
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", color=color, fontsize=8, fontweight="medium")
    ax.set_xticks(np.arange(-.5, len(SNRS), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(NOISES), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cb.set_label("Accuracy difference (percentage points)")
    fig.subplots_adjust(left=0.22, right=0.92, top=0.82, bottom=0.18)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"fig_noise_delta_heatmap_30s_accuracy.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)
    return merged


def compute_degradation(df):
    rows = []
    for (model, seed, noise), q in df.groupby(["model", "seed", "noise"]):
        by_snr = {int(r.snr_db): r for r in q.itertuples(index=False)}
        if not all(s in by_snr for s in SNRS):
            continue
        xs = np.asarray([0, 5, 10, 20], dtype=float)
        ys_acc = np.asarray([float(by_snr[s].acc30_pct) for s in xs.astype(int)], dtype=float)
        ys_f1 = np.asarray([float(by_snr[s].f1_30_pct) for s in xs.astype(int)], dtype=float)
        auc_acc = float(np.trapz(ys_acc, xs) / (xs[-1] - xs[0]))
        auc_f1 = float(np.trapz(ys_f1, xs) / (xs[-1] - xs[0]))
        rows.append({"model": model, "seed": int(seed), "noise": noise,
                     "acc30_drop_20_to_0_pp": float(by_snr[20].acc30_pct - by_snr[0].acc30_pct),
                     "f1_30_drop_20_to_0_pp": float(by_snr[20].f1_30_pct - by_snr[0].f1_30_pct),
                     "acc30_auc_mean_over_snr_pct": auc_acc,
                     "f1_30_auc_mean_over_snr_pct": auc_f1})
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(ROOT / "paper_tables" / "table_noise_degradation_by_seed.csv", index=False)
    summary = []
    for (model, noise), q in per_seed.groupby(["model", "noise"]):
        row = {"model": model, "noise": noise, "n_seeds": int(q.seed.nunique())}
        for col in ("acc30_drop_20_to_0_pp", "f1_30_drop_20_to_0_pp",
                    "acc30_auc_mean_over_snr_pct", "f1_30_auc_mean_over_snr_pct"):
            row[f"{col}_mean"] = float(q[col].mean())
            row[f"{col}_std"] = float(q[col].std(ddof=1)) if len(q) > 1 else 0.0
        summary.append(row)
    pd.DataFrame(summary).to_csv(ROOT / "paper_tables" / "table_noise_degradation_summary.csv", index=False)
    return per_seed, pd.DataFrame(summary)


def make_clean_reference_figure(noisy_df, clean_df):
    # Categorical x positions avoid implying that 'clean' is a numeric SNR.
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.bbox": "tight"})
    noise_order = [("white", "(a) White noise"), ("pink", "(b) Pink noise"), ("impulsive", "(c) Impulsive noise")]
    styles = {"TMSR-CE": {"color": "#0072B2", "marker": "o"},
              "TMSR-WJCT": {"color": "#009E73", "marker": "s"}}
    fig, axes = plt.subplots(1, 3, figsize=(7.35, 2.75), sharey=True)
    handles, labels = [], []
    x_noisy = [0, 1, 2, 3]
    x_clean = 4
    for ax, (noise, title) in zip(axes, noise_order):
        ax.set_title(title, loc="left", pad=6, fontweight="semibold")
        for model in MODELS:
            q = noisy_df[(noisy_df.model == model) & (noisy_df.noise == noise)]
            means, stds = [], []
            for snr in (0, 5, 10, 20):
                vals = q[q.snr_db == snr].groupby("seed")["acc30_pct"].mean().to_numpy(dtype=float)
                means.append(float(vals.mean()))
                stds.append(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
            clean_vals = clean_df[clean_df.model == model]["acc30_pct"].to_numpy(dtype=float)
            means.append(float(clean_vals.mean()))
            stds.append(float(clean_vals.std(ddof=1)) if len(clean_vals) > 1 else 0.0)
            st = styles[model]
            line, = ax.plot(range(5), means, color=st["color"], marker=st["marker"], linewidth=1.65,
                            markersize=3.8, markeredgecolor="white", markeredgewidth=0.5, label=model)
            ax.fill_between(range(5), np.asarray(means)-np.asarray(stds), np.asarray(means)+np.asarray(stds),
                            color=st["color"], alpha=0.12, linewidth=0)
            if model not in labels:
                handles.append(line); labels.append(model)
        ax.axvline(3.5, color="#9CA3AF", linestyle=(0, (2, 2)), linewidth=0.7, alpha=0.8)
        ax.set_xticks(range(5), ["0", "5", "10", "20", "Clean"])
        ax.set_xlabel("SNR (dB) / clean reference")
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.25, color="#9CA3AF")
        ax.tick_params(direction="out", length=2.5, width=0.65)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#687385")
    axes[0].set_ylabel("30-s accuracy (%)")
    fig.subplots_adjust(left=0.085, right=0.995, top=0.84, bottom=0.27, wspace=0.16)
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.005),
               handlelength=2.0, columnspacing=1.8)
    out = ROOT / "figures"; out.mkdir(exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"fig_noise_robustness_clean_reference_30s_accuracy.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)


def main():
    noisy_path = ROOT / "outputs" / "noise_comparison_all_runs.csv"
    clean_path = ROOT / "outputs" / "clean_reference_all_runs.csv"
    df = read_table(noisy_path)
    clean = read_table(clean_path)
    needed = {"model", "seed", "noise", "snr_db", *METRICS, "f1_30_pct", "n_full30"}
    missing_cols = sorted(needed - set(df.columns))
    if missing_cols:
        raise RuntimeError(f"Noise comparison table missing columns: {missing_cols}")
    df["seed"] = df["seed"].astype(int); df["snr_db"] = df["snr_db"].astype(int)
    clean["seed"] = clean["seed"].astype(int)
    if set(df.model.unique()) != set(MODELS):
        raise RuntimeError(f"Expected both models {MODELS}; found {sorted(df.model.unique())}")
    expected_seeds = set(range(42, 52))
    if set(df.seed.unique()) != expected_seeds:
        raise RuntimeError(f"Expected seeds 42-51, found {sorted(df.seed.unique())}")
    if df.duplicated(["model", "seed", "noise", "snr_db"]).any():
        raise RuntimeError("Duplicate model/seed/noise/SNR rows in noise_comparison_all_runs.csv")
    if len(df) != 240:
        raise RuntimeError(f"Expected 240 noise rows (2 models x 10 seeds x 12 conditions), got {len(df)}")
    if not set(df.n_full30.astype(int).unique()).issubset({70}):
        raise RuntimeError(f"Expected 70 contexts per condition, found {sorted(df.n_full30.astype(int).unique())}")
    expected_clean = {(m, s) for m in MODELS for s in expected_seeds}
    actual_clean = {(str(r.model), int(r.seed)) for r in clean.itertuples(index=False)}
    if expected_clean != actual_clean:
        raise RuntimeError(f"Clean reference incomplete. Missing={sorted(expected_clean-actual_clean)} extra={sorted(actual_clean-expected_clean)}")
    if set(clean.n_full30.astype(int).unique()) != {70}:
        raise RuntimeError(f"Clean reference must use same 70 contexts, found {sorted(clean.n_full30.astype(int).unique())}")
    if not np.isfinite(df[list(METRICS)].to_numpy(dtype=float)).all():
        raise RuntimeError("Non-finite metric values in noise comparison table")

    # Ensure complete paired seed-condition grid, not just the same total row count.
    expected_keys = {(m, s, n, snr) for m in MODELS for s in expected_seeds for n in NOISES for snr in SNRS}
    actual_keys = {(str(r.model), int(r.seed), str(r.noise), int(r.snr_db)) for r in df.itertuples(index=False)}
    if actual_keys != expected_keys:
        raise RuntimeError(f"Paired grid mismatch: missing={len(expected_keys-actual_keys)} extra={len(actual_keys-expected_keys)}")

    stat_rows, raw_rows = compute_paired_statistics(df)
    pd.DataFrame(stat_rows).to_csv(ROOT / "paper_tables" / "table_noise_paired_statistics.csv", index=False)
    pd.DataFrame(raw_rows).to_csv(ROOT / "paper_tables" / "table_noise_paired_differences_by_seed.csv", index=False)

    # Descriptive effect tables by noise and condition.
    means = df.groupby(["model", "noise", "snr_db"], as_index=False)[list(METRICS)].mean()
    wide = means.pivot(index=["noise", "snr_db"], columns="model", values="acc30_pct").reset_index()
    wide["delta_wjct_minus_ce_pp"] = wide["TMSR-WJCT"] - wide["TMSR-CE"]
    wide.to_csv(ROOT / "paper_tables" / "table_noise_accuracy_by_condition.csv", index=False)
    by_noise = df.groupby(["model", "noise"], as_index=False)[list(METRICS)].mean()
    wide_noise = by_noise.pivot(index="noise", columns="model", values="acc30_pct").reset_index()
    wide_noise["delta_wjct_minus_ce_pp"] = wide_noise["TMSR-WJCT"] - wide_noise["TMSR-CE"]
    wide_noise.to_csv(ROOT / "paper_tables" / "table_noise_effect_by_noise.csv", index=False)

    degradation_by_seed, degradation_summary = compute_degradation(df)
    delta_heat = make_delta_heatmap(df)

    # Paired clean-vs-noisy loss by seed, model, noise and SNR.
    clean_small = clean[["model", "seed", "acc30_pct", "f1_30_pct"]].rename(
        columns={"acc30_pct": "clean_acc30_pct", "f1_30_pct": "clean_f1_30_pct"})
    retention = df.merge(clean_small, on=["model", "seed"], how="left", validate="many_to_one")
    retention["acc30_drop_from_clean_pp"] = retention["clean_acc30_pct"] - retention["acc30_pct"]
    retention["f1_30_drop_from_clean_pp"] = retention["clean_f1_30_pct"] - retention["f1_30_pct"]
    retention["acc30_retained_pct_of_clean"] = 100.0 * retention["acc30_pct"] / retention["clean_acc30_pct"].replace(0, np.nan)
    retention.to_csv(ROOT / "paper_tables" / "table_noise_retention_vs_clean_by_seed.csv", index=False)
    retention_summary = retention.groupby(["model", "noise", "snr_db"], as_index=False).agg(
        n_seeds=("seed", "nunique"), clean_acc30_mean=("clean_acc30_pct", "mean"),
        noisy_acc30_mean=("acc30_pct", "mean"), acc30_drop_mean_pp=("acc30_drop_from_clean_pp", "mean"),
        acc30_drop_std_pp=("acc30_drop_from_clean_pp", "std"),
        clean_f1_30_mean=("clean_f1_30_pct", "mean"), noisy_f1_30_mean=("f1_30_pct", "mean"),
        f1_30_drop_mean_pp=("f1_30_drop_from_clean_pp", "mean"),
        f1_30_drop_std_pp=("f1_30_drop_from_clean_pp", "std"),
        acc30_retained_mean_pct=("acc30_retained_pct_of_clean", "mean"))
    retention_summary.to_csv(ROOT / "paper_tables" / "table_noise_retention_vs_clean_summary.csv", index=False)

    make_clean_reference_figure(df, clean)
    # Audit report must be PASS before the analysis is considered final.
    audit_path = ROOT / "reports" / "noise_protocol_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {"status": "NOT_RUN"}
    if audit.get("status") != "PASS":
        raise RuntimeError(f"Noise protocol audit is not PASS: {audit.get('status')}. See {audit_path}")
    if audit.get("clean_cache_alignment") != "PASS" or audit.get("waveform_snr_check_status") != "PASS":
        raise RuntimeError("Clean/noise metadata alignment or waveform SNR sanity check did not PASS; inspect noise_protocol_audit.json")
    consistency_path = ROOT / "reports" / "wjct_cached_result_consistency.json"
    consistency = json.loads(consistency_path.read_text(encoding="utf-8")) if consistency_path.exists() else {"status": "NOT_RUN"}
    if consistency.get("status") != "PASS":
        raise RuntimeError(f"WJCT cached-result consistency check is not PASS: {consistency.get('status')}. See {consistency_path}")

    # Short machine-generated narrative for later paper writing; no significance claims are inferred from means alone.
    cond_stats = [r for r in stat_rows if r["scope"] == "condition" and r["metric"] == "acc30_pct"]
    sig = [r for r in cond_stats if np.isfinite(r.get("p_wilcoxon_holm", np.nan)) and r["p_wilcoxon_holm"] < 0.05]
    overall_acc = next(r for r in stat_rows if r["scope"] == "overall_average" and r["metric"] == "acc30_pct")
    noise_summary = wide_noise.set_index("noise")
    lines = [
        "# Final noise-robustness analysis report", "",
        "## Completion and protocol", "",
        f"- Noise comparison rows: {len(df)} (2 models × 10 seeds × 3 noise types × 4 SNR levels).",
        f"- Clean reference rows: {len(clean)} (2 models × 10 seeds).",
        f"- Full 30-s contexts per condition: {[int(v) for v in sorted(df.n_full30.astype(int).unique())]}.",
        f"- Noise-cache audit: **{audit.get('status')}**; clean/noise metadata alignment: {audit.get('clean_cache_alignment')}.",
        f"- Waveform SNR sanity check: **{audit.get('waveform_snr_check_status')}** across {audit.get('waveform_snr_check_count')} reconstructed conditions.",
        f"- WJCT cached-result spot-check (seed 42): **{consistency.get('status')}** across {consistency.get('conditions_checked')} noise conditions.",
        "- All differences are reported as WJCT minus CE in percentage points. Statistical tests use paired seed-level values.",
        "- Per-condition Wilcoxon p-values are Holm-adjusted across the 12 noise/SNR comparisons within each metric.", "",
        "## Descriptive 30-s accuracy difference by noise", "",
        "| Noise | CE mean (%) | WJCT mean (%) | Difference (pp) |",
        "|---|---:|---:|---:|",
    ]
    for noise in NOISES:
        ce_val = float(noise_summary.loc[noise, "TMSR-CE"])
        wj_val = float(noise_summary.loc[noise, "TMSR-WJCT"])
        lines.append(f"| {noise} | {ce_val:.2f} | {wj_val:.2f} | {wj_val-ce_val:+.2f} |")
    lines += ["", "## Overall paired result", "",
              f"- Mean per-seed difference across all 12 conditions: {overall_acc['mean_diff_pp']:+.2f} pp.",
              f"- 95% t-based CI: [{overall_acc['ci95_low_pp']:+.2f}, {overall_acc['ci95_high_pp']:+.2f}] pp.",
              f"- 95% paired-seed bootstrap CI: [{overall_acc['bootstrap_ci95_low_pp']:+.2f}, {overall_acc['bootstrap_ci95_high_pp']:+.2f}] pp.",
              f"- Paired t-test p={overall_acc['p_t']:.4g}; Wilcoxon signed-rank p={overall_acc['p_wilcoxon']:.4g}.",
              f"- Holm-adjusted significant condition-level accuracy comparisons (p<0.05): {len(sig)} of 12.", "",
              "## Degradation from 20 dB to 0 dB", "",
              "| Model | Noise | Accuracy drop (pp) | Macro-F1 drop (pp) | Mean SNR-AUC accuracy (%) |",
              "|---|---|---:|---:|---:|"]
    for r in degradation_summary.itertuples(index=False):
        lines.append(f"| {r.model} | {r.noise} | {getattr(r, 'acc30_drop_20_to_0_pp_mean'):.2f} | {getattr(r, 'f1_30_drop_20_to_0_pp_mean'):.2f} | {getattr(r, 'acc30_auc_mean_over_snr_pct_mean'):.2f} |")
    lines += ["", "## Loss relative to the clean reference", "",
              "| Model | Noise | SNR | Clean accuracy (%) | Noisy accuracy (%) | Clean-to-noisy drop (pp) |",
              "|---|---|---:|---:|---:|---:|"]
    for model_name in MODELS:
        for noise in NOISES:
            for snr in (20, 0):
                rr = retention_summary[(retention_summary.model == model_name) &
                                       (retention_summary.noise == noise) &
                                       (retention_summary.snr_db == snr)]
                if len(rr):
                    r = rr.iloc[0]
                    lines.append(f"| {model_name} | {noise} | {snr} dB | {r.clean_acc30_mean:.2f} | {r.noisy_acc30_mean:.2f} | {r.acc30_drop_mean_pp:.2f} |")
    lines += ["", "## Interpretation guardrails", "",
              "- These results compare two TMSR training strategies on the same noisy test conditions; they do not establish superiority over all model families.",
              "- A positive mean difference does not imply significance. Use the paired-statistics table and corrected p-values for any significance claim.",
              "- The clean reference was evaluated with the same robustness checkpoints and same 70 full contiguous 30-s contexts.",
              "- Cache metadata alignment confirms shared clips/labels/order; it does not independently measure the realized waveform SNR.",
              "- The 20-to-0 dB drop and SNR-area summaries are descriptive robustness indicators, not independent hypothesis tests.", "",
              "## Generated artifacts", "",
              "- `paper_tables/table_noise_paired_statistics.csv`",
              "- `paper_tables/table_noise_paired_differences_by_seed.csv`",
              "- `paper_tables/table_noise_degradation_by_seed.csv` and `table_noise_degradation_summary.csv`",
              "- `paper_tables/table_noise_retention_vs_clean_by_seed.csv` and `table_noise_retention_vs_clean_summary.csv`",
              "- `paper_tables/table_noise_protocol_audit.csv` and `table_waveform_snr_sanity_check.csv`",
              "- `paper_tables/table_noise_classwise_metrics_summary.csv` and `table_noise_confusion_delta.csv`",
              "- `figures/fig_noise_delta_heatmap_30s_accuracy.pdf/png/svg`",
              "- `figures/fig_noise_robustness_clean_reference_30s_accuracy.pdf/png/svg`",
              "- `figures/fig_noise_confusion_delta_30s.pdf/png/svg`", ""]
    (ROOT / "reports" / "final_noise_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {
        "status": "PASS", "noise_rows": int(len(df)), "clean_rows": int(len(clean)),
        "seeds": sorted(int(s) for s in df.seed.unique()), "models": sorted(str(m) for m in df.model.unique()),
        "conditions": int(df[["noise", "snr_db"]].drop_duplicates().shape[0]),
        "overall_acc30_wjct_minus_ce_pp": float(overall_acc["mean_diff_pp"]),
        "overall_acc30_ci95_pp": [float(overall_acc["ci95_low_pp"]), float(overall_acc["ci95_high_pp"])],
        "overall_acc30_p_wilcoxon": float(overall_acc["p_wilcoxon"]),
        "holm_significant_condition_accuracy_tests": int(len(sig)),
        "protocol_audit": audit.get("status"),
        "waveform_snr_check": audit.get("waveform_snr_check_status"),
        "wjct_cached_result_consistency": consistency.get("status"),
        "note": "No training performed by final analysis; clean reference and class-wise diagnostics use forward inference on existing checkpoints."
    }
    (ROOT / "reports" / "final_noise_analysis_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("[DONE] Final report:", ROOT / "reports" / "final_noise_analysis_report.md")

if __name__ == "__main__":
    main()
