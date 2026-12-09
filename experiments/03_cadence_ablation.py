#!/usr/bin/env python3
"""
experiments/03_cadence_ablation.py — Decoupling Timing Chaos from Survey Window Gaps
=====================================================================================

Five-tier ablation (Exp A to Exp E, 120 runs/tier) with Wilson 95% CIs.
Generates Figure 4.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from periodicity_bench.simulator import SimulationConfig, simulate_dataset
from periodicity_bench.period_search import run_lomb_scargle, run_peak_interval
from periodicity_bench.metrics import compute_detection_indicators, wilson_score_interval
from periodicity_bench.plotting import apply_pub_style, save_pub_figure, PALETTE

ROOT = Path(__file__).resolve().parent.parent
OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)

TIERS = [
    {"tier": "A", "name": "Exp A: Ideal Uniform\n(No Noise, No Jitter)", "jitter_sigma": 0.0, "cadence_type": "uniform", "seasonal_gaps": False, "dropout": 0.0, "noise": 0.001},
    {"tier": "B", "name": "Exp B: Ideal Uniform\n+ Timing Jitter", "jitter_sigma": 15.0, "cadence_type": "uniform", "seasonal_gaps": False, "dropout": 0.0, "noise": 0.001},
    {"tier": "C", "name": "Exp C: ZTF Cadence\n+ 30% Dropout", "jitter_sigma": 15.0, "cadence_type": "ztf", "seasonal_gaps": False, "dropout": 0.30, "noise": 0.08},
    {"tier": "D", "name": "Exp D: ZTF Cadence\n+ Seasonal Gaps Only", "jitter_sigma": 0.0, "cadence_type": "ztf", "seasonal_gaps": True, "dropout": 0.0, "noise": 0.08},
    {"tier": "E", "name": "Exp E: Full Realistic\n(Jitter+Gaps+Dropout)", "jitter_sigma": 15.0, "cadence_type": "ztf", "seasonal_gaps": True, "dropout": 0.30, "noise": 0.08},
]


def run_cadence_ablation(n_runs: int = 120) -> dict:
    apply_pub_style()
    print(f"\n[Exp 03] Running Cadence & Window Ablation Study ({n_runs} runs per tier)...")
    results = []

    for t_idx, t_info in enumerate(TIERS):
        for r in tqdm(range(n_runs), desc=f"Tier {t_info['tier']}"):
            cfg = SimulationConfig(
                P0=100.0,
                n_flares=8,
                duration=1000.0,
                jitter_sigma=t_info["jitter_sigma"],
                jitter_model="accumulating",
                cadence_type=t_info["cadence_type"],
                seasonal_gaps=t_info["seasonal_gaps"],
                dropout_fraction=t_info["dropout"],
                photometric_noise=t_info["noise"],
                seed=300000 + t_idx * 1000 + r,
            )
            ds = simulate_dataset(cfg)
            t_obs, flux, flux_err = ds["t_obs"], ds["flux"], ds["flux_err"]

            ls_res = run_lomb_scargle(t_obs, flux, flux_err, p_min=30.0, p_max=300.0)
            ls_ind = compute_detection_indicators(
                fap=ls_res["fap"], p_hat=ls_res["best_period"], p_true=cfg.P0,
            )

            pk_res = run_peak_interval(t_obs, flux, prominence=float(np.std(flux) * 0.75))
            pk_ind = compute_detection_indicators(
                fap=0.0 if pk_res["n_peaks"] >= 3 else 1.0,
                p_hat=pk_res["period_median"],
                p_true=cfg.P0,
            )

            results.append({
                "tier": t_info["tier"],
                "tier_name": t_info["name"],
                "run_id": r,
                "ls_period": ls_res["best_period"],
                "ls_fap": ls_res["fap"],
                "ls_d_sig": ls_ind["d_sig"],
                "ls_d_correct": ls_ind["d_correct"],
                "ls_d_reliable": ls_ind["d_reliable"],
                "peak_d_reliable": pk_ind["d_reliable"],
            })

    df = pd.DataFrame(results)
    df.to_csv(OUT_DATA / "cadence_ablation_results.csv", index=False)

    summary_rows = []
    tiers_dict = {}
    for t_info in TIERS:
        t_id = t_info["tier"]
        grp = df[df["tier"] == t_id]
        n = len(grp)
        r_sig, s_lo, s_hi = wilson_score_interval(int(grp["ls_d_sig"].sum()), n)
        r_ls, l_lo, l_hi = wilson_score_interval(int(grp["ls_d_reliable"].sum()), n)
        r_pk, p_lo, p_hi = wilson_score_interval(int(grp["peak_d_reliable"].sum()), n)

        summary_rows.append({
            "tier": t_id, "tier_name": t_info["name"],
            "r_sig": r_sig, "sig_lo": s_lo, "sig_hi": s_hi,
            "r_ls_reliable": r_ls, "ls_lo": l_lo, "ls_hi": l_hi,
            "r_pk_reliable": r_pk, "pk_lo": p_lo, "pk_hi": p_hi,
        })
        tiers_dict[t_id] = {
            "label": t_info["name"].replace("\n", " "),
            "n_runs": n,
            "r_sig_pct": round(r_sig * 100.0, 2),
            "r_ls_reliable_pct": round(r_ls * 100.0, 2),
            "ls_ci95_pct": [round(l_lo * 100.0, 2), round(l_hi * 100.0, 2)],
            "r_peak_reliable_pct": round(r_pk * 100.0, 2),
            "peak_ci95_pct": [round(p_lo * 100.0, 2), round(p_hi * 100.0, 2)],
        }

    summary_df = pd.DataFrame(summary_rows)
    _plot_cadence_ablation(summary_df)
    return {"n_runs_per_tier": n_runs, "tiers": tiers_dict}


def _plot_cadence_ablation(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    x = np.arange(len(summary))
    width = 0.26

    specs = [
        ("r_sig", "sig_lo", "sig_hi", -width, PALETTE["red"], r"LS Significance $R_{\rm sig}$ (FAP < 0.01)"),
        ("r_ls_reliable", "ls_lo", "ls_hi", 0.0, PALETTE["blue"], r"LS Reliable Recovery $R_{\rm reliable}$"),
        ("r_pk_reliable", "pk_lo", "pk_hi", width, PALETTE["orange"], "Peak Spacing Reliable Recovery"),
    ]
    for col, lo_c, hi_c, offset, color, label in specs:
        vals = summary[col].values * 100.0
        yerr_lo = np.maximum(0.0, vals - summary[lo_c].values * 100.0)
        yerr_hi = np.maximum(0.0, summary[hi_c].values * 100.0 - vals)
        rects = ax.bar(
            x + offset, vals, width, yerr=[yerr_lo, yerr_hi],
            capsize=3.5, error_kw={"lw": 1.1, "ecolor": "#263238"},
            label=label, color=color, alpha=0.88,
        )
        for rect, yh in zip(rects, yerr_hi):
            h = rect.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2.0, h + yh),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(summary["tier_name"], fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Rate (%)")
    ax.set_title("Figure 4: Five-Tier Cadence & Window Ablation Study\n(Decoupling Intrinsic Timing Jitter from Seasonal Solar Gaps; Wilson 95% CIs)")
    ax.set_ylim(0, 118)
    ax.legend(fontsize=8.8, loc="upper right")

    save_pub_figure(fig, OUT_FIGS / "fig4_cadence_ablation.png")
    print(f"  + Saved Figure 4: {OUT_FIGS / 'fig4_cadence_ablation.png'}")


if __name__ == "__main__":
    res = run_cadence_ablation(n_runs=120)
    print(json.dumps(res, indent=2))
