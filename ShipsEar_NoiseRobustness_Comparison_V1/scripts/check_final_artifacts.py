#!/usr/bin/env python3
"""Fail-closed check that the final robustness experiment suite is complete."""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def require_file(rel):
    p = ROOT / rel
    if not p.is_file() or p.stat().st_size == 0:
        raise RuntimeError(f"Required final artifact missing or empty: {rel}")
    return p


def read_json(rel):
    return json.loads(require_file(rel).read_text(encoding="utf-8"))


def main():
    required_files = [
        "outputs/noise_comparison_all_runs.csv",
        "outputs/tmsr_wjct_noise_all_runs.csv",
        "outputs/tmsr_ce_noise_all_runs.csv",
        "outputs/clean_reference_all_runs.csv",
        "paper_tables/table_noise_comparison_summary.csv",
        "paper_tables/table_clean_reference_summary.csv",
        "paper_tables/table_noise_paired_statistics.csv",
        "paper_tables/table_noise_paired_differences_by_seed.csv",
        "paper_tables/table_noise_degradation_by_seed.csv",
        "paper_tables/table_noise_degradation_summary.csv",
        "paper_tables/table_noise_retention_vs_clean_by_seed.csv",
        "paper_tables/table_noise_retention_vs_clean_summary.csv",
        "paper_tables/table_noise_classwise_metrics_by_seed.csv",
        "paper_tables/table_noise_classwise_metrics_summary.csv",
        "paper_tables/table_noise_confusion_delta.csv",
        "paper_tables/table_noise_protocol_audit.csv",
        "paper_tables/table_waveform_snr_sanity_check.csv",
        "paper_tables/table_noise_delta_heatmap.csv",
        "reports/noise_comparison_run_summary.json",
        "reports/clean_reference_run_summary.json",
        "reports/noise_protocol_audit.json",
        "reports/wjct_cached_result_consistency.json",
        "reports/noise_classwise_analysis.json",
        "reports/final_noise_analysis_report.md",
        "reports/final_noise_analysis_summary.json",
    ]
    for rel in required_files:
        require_file(rel)

    noisy = pd.read_csv(ROOT / "outputs/noise_comparison_all_runs.csv")
    clean = pd.read_csv(ROOT / "outputs/clean_reference_all_runs.csv")
    if len(noisy) != 240:
        raise RuntimeError(f"Expected 240 noisy result rows, got {len(noisy)}")
    if len(clean) != 20:
        raise RuntimeError(f"Expected 20 clean reference rows, got {len(clean)}")
    if noisy.duplicated(["model", "seed", "noise", "snr_db"]).any():
        raise RuntimeError("Duplicate keys found in noisy results")
    if clean.duplicated(["model", "seed"]).any():
        raise RuntimeError("Duplicate keys found in clean reference results")
    if set(noisy["seed"].astype(int).unique()) != set(range(42, 52)):
        raise RuntimeError("Noisy results do not contain exactly seeds 42-51")
    if set(noisy["model"].unique()) != {"TMSR-CE", "TMSR-WJCT"}:
        raise RuntimeError("Noisy results do not contain both required models")

    audits = {
        "noise_protocol": read_json("reports/noise_protocol_audit.json"),
        "wjct_consistency": read_json("reports/wjct_cached_result_consistency.json"),
        "classwise": read_json("reports/noise_classwise_analysis.json"),
        "final": read_json("reports/final_noise_analysis_summary.json"),
    }
    for name in ("noise_protocol", "wjct_consistency", "classwise", "final"):
        if audits[name].get("status") != "PASS":
            raise RuntimeError(f"Final audit {name} is not PASS: {audits[name].get('status')}")
    if audits["noise_protocol"].get("clean_cache_alignment") != "PASS":
        raise RuntimeError("Clean/noise cache metadata alignment did not PASS")
    if audits["noise_protocol"].get("waveform_snr_check_status") != "PASS":
        raise RuntimeError("Waveform SNR sanity checks did not PASS")
    if audits["final"].get("wjct_cached_result_consistency") != "PASS":
        raise RuntimeError("Final report does not confirm WJCT result consistency")

    figure_stems = [
        "fig_noise_robustness_30s_accuracy", "fig_noise_robustness_3s_accuracy",
        "fig_noise_robustness_30s_macro_f1", "fig_noise_delta_heatmap_30s_accuracy",
        "fig_noise_robustness_clean_reference_30s_accuracy", "fig_noise_confusion_delta_30s",
    ]
    figures = []
    for stem in figure_stems:
        for ext in ("pdf", "svg", "png"):
            rel = f"figures/{stem}.{ext}"
            require_file(rel)
            figures.append(rel)

    result = {"status": "PASS", "noise_rows": len(noisy), "clean_rows": len(clean),
              "figure_files": len(figures), "table_files": len(list((ROOT / "paper_tables").glob("*.csv"))),
              "report_files": len(list((ROOT / "reports").glob("*"))),
              "validated_figures": figures, "required_artifacts": required_files}
    out = ROOT / "reports" / "final_artifact_check.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("[PASS] Final analysis artifact audit complete.")

if __name__ == "__main__":
    main()
