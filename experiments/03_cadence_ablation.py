#!/usr/bin/env python3
"""
experiments/03_cadence_ablation.py – Decoupling Timing Chaos from Survey Window Gaps
=====================================================================================
Ablation tiers:
  - Exp A: Ideal Cadence + No Noise (Baseline benchmark)
  - Exp B: Ideal Cadence + Timing Jitter (Tests pure physical chaos)
  - Exp C: Realistic Cadence + Jitter + Dropouts (Tests irregular sampling)
  - Exp D: Realistic Cadence + Seasonal Gaps (Tests solar window exclusion)
  - Exp E: Full Realistic: Jitter + Gaps + Noise + Dropouts

Answers the scientific question:
  "Does periodicity recovery fail because of intrinsic astrophysical timing jitter,
   or because of the telescope's seasonal observing window?"

Outputs:
  - figures/fig4_cadence_ablation.png
"""

import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from simulator import SimulationConfig, simulate_dataset
from period_search import run_lomb_scargle, run_peak_interval
from metrics import compute_detection_indicators, wilson_score_interval

OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)


TIERS = [
    {
        "tier": "A",
        "name": "Exp A: Ideal Uniform\n(No Noise, No Jitter)",
        "jitter_sigma": 0.0,
        "cadence_type": "uniform",
        "seasonal_gaps": False,
        "dropout": 0.0,
        "noise": 0.001,
    },
    {
        "tier": "B",
        "name": "Exp B: Ideal Uniform\n+ Timing Jitter",
        "jitter_sigma": 15.0,
        "cadence_type": "uniform",
        "seasonal_gaps": False,
        "dropout": 0.0,
        "noise": 0.001,
    },
    {
        "tier": "C",
        "name": "Exp C: Realistic Cadence\n+ Dropout",
        "jitter_sigma": 15.0,
        "cadence_type": "ztf",
        "seasonal_gaps": False,
        "dropout": 0.30,
        "noise": 0.08,
    },
    {
        "tier": "D",
        "name": "Exp D: Realistic Cadence\n+ Seasonal Gaps",
        "jitter_sigma": 0.0,  # Zero jitter to isolate gap effect!
        "cadence_type": "ztf",
        "seasonal_gaps": True,
        "dropout": 0.0,
        "noise": 0.08,
    },
    {
        "tier": "E",
        "name": "Exp E: Full Realistic\n(Jitter+Gaps+Noise)",
        "jitter_sigma": 15.0,
        "cadence_type": "ztf",
        "seasonal_gaps": True,
        "dropout": 0.30,
        "noise": 0.08,
    },
]


def run_cadence_ablation(n_runs: int = 100) -> pd.DataFrame:
    print(f"\n[Exp 03] Running Cadence & Window Ablation Study ({n_runs} runs per tier)...")
    results = []

    for t_info in TIERS:
        t_label = t_info["name"]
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
                seed=3000 + ord(t_info["tier"]) * 100 + r,
            )
            ds = simulate_dataset(cfg)
            t_obs, flux, flux_err = ds["t_obs"], ds["flux"], ds["flux_err"]

            # LS
            ls_res = run_lomb_scargle(t_obs, flux, flux_err, p_min=30.0, p_max=300.0)
            ls_ind = compute_detection_indicators(
                fap=ls_res["fap"],
                p_hat=ls_res["best_period"],
                p_true=cfg.P0,
                fap_threshold=0.01,
                epsilon=0.15,
            )

            # Peak Method
            pk_res = run_peak_interval(t_obs, flux, prominence=float(np.std(flux) * 0.75))
            pk_p = pk_res["period_median"]
            pk_ind = compute_detection_indicators(
                fap=0.0 if pk_res["n_peaks"] >= 3 else 1.0,
                p_hat=pk_p,
                p_true=cfg.P0,
                fap_threshold=0.01,
                epsilon=0.15,
            )

            results.append({
                "tier": t_info["tier"],
                "tier_name": t_label,
                "run_id": r,
                "ls_period": ls_res["best_period"],
                "ls_fap": ls_res["fap"],
                "ls_d_sig": ls_ind["d_sig"],
                "ls_d_correct": ls_ind["d_correct"],
                "ls_d_reliable": ls_ind["d_reliable"],
                "peak_d_reliable": pk_ind["d_reliable"],
            })

    df = pd.DataFrame(results)
    out_csv = OUT_DATA / "cadence_ablation_results.csv"
    df.to_csv(out_csv, index=False)

    plot_cadence_ablation(df)
    return df


def plot_cadence_ablation(df: pd.DataFrame) -> None:
    tier_order = ["A", "B", "C", "D", "E"]
    rows = []

    for t_id in tier_order:
        grp = df[df["tier"] == t_id]
        n = len(grp)
        t_name = grp["tier_name"].iloc[0]

        k_ls_sig = grp["ls_d_sig"].sum()
        k_ls_rel = grp["ls_d_reliable"].sum()
        k_pk_rel = grp["peak_d_reliable"].sum()

        r_sig, s_lo, s_hi = wilson_score_interval(k_ls_sig, n)
        r_ls, l_lo, l_hi = wilson_score_interval(k_ls_rel, n)
        r_pk, p_lo, p_hi = wilson_score_interval(k_pk_rel, n)

        rows.append({
            "tier": t_id,
            "tier_name": t_name,
            "r_sig": r_sig,
            "r_ls_reliable": r_ls,
            "ls_rel_lo": l_lo,
            "ls_rel_hi": l_hi,
            "r_pk_reliable": r_pk,
            "pk_rel_lo": p_lo,
            "pk_rel_hi": p_hi,
        })

    summary = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=200)
    x = np.arange(len(summary))
    width = 0.28

    rects1 = ax.bar(x - width, summary["r_sig"] * 100, width,
                    label=r"LS Significance $R_{\rm sig}$ (FAP < 0.01)", color="#D32F2F", alpha=0.85)
    rects2 = ax.bar(x, summary["r_ls_reliable"] * 100, width,
                    label=r"LS Reliable Recovery $R_{\rm reliable}$", color="#1976D2", alpha=0.85)
    rects3 = ax.bar(x + width, summary["r_pk_reliable"] * 100, width,
                    label=r"Peak Method Reliable Recovery", color="#E65100", alpha=0.85)

    # Annotate values
    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            h = rect.get_height()
            ax.annotate(f"{h:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(summary["tier_name"], fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Rate (%)", fontsize=11, fontweight="bold")
    ax.set_title("Figure 4: Cadence & Window Ablation Study\n(Decoupling Timing Jitter from Seasonal Survey Window Gaps)", fontsize=11)
    ax.set_ylim(0, 115)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="upper right", framealpha=0.95)

    plt.tight_layout()
    fig4_path = OUT_FIGS / "fig4_cadence_ablation.png"
    plt.savefig(fig4_path)
    print(f"  + Saved Figure 4: {fig4_path}")
    plt.close()


if __name__ == "__main__":
    run_cadence_ablation(n_runs=100)
