#!/usr/bin/env python3
"""
experiments/02_jitter_ablation.py – Timing Jitter Ablation & The Core Thesis
=============================================================================
Central Insight:
  "Statistical periodicity (R_sig) != Physical period recovery (R_reliable)"

Evaluates two rigorous physical timing models across sigma / P0 in [0.0, 0.35]:
  - Model A (Non-accumulating): t_n = n*P0 + eps_n (phase wobble around fixed clock)
  - Model B (Accumulating): t_n = t_{n-1} + P0 + eps_n (orbital random walk)

Outputs:
  - figures/fig1_period_error_vs_jitter.png
  - figures/fig2_detection_vs_reliability.png (The Flagship Thesis Plot)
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
from metrics import compute_detection_indicators, aggregate_rates

OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)

JITTER_RATIOS = np.linspace(0.0, 0.35, 8)


def run_jitter_ablation(n_realizations: int = 100) -> pd.DataFrame:
    print(f"\n[Exp 02] Running Timing Jitter Ablation ({n_realizations} runs/point)...")
    results = []

    models = ["non_accumulating", "accumulating"]

    for j_model in models:
        for jr in JITTER_RATIOS:
            jit_sigma = jr * 100.0  # P0 = 100.0 d
            desc = f"{j_model} (sigma/P0={jr:.3f})"

            for r in range(n_realizations):
                cfg = SimulationConfig(
                    P0=100.0,
                    n_flares=8,
                    duration=1000.0,
                    jitter_sigma=jit_sigma,
                    jitter_model=j_model,
                    cadence_type="ztf",
                    seasonal_gaps=True,
                    dropout_fraction=0.30,
                    photometric_noise=0.08,
                    seed=int(jr * 1000 + (0 if j_model == "non_accumulating" else 5000) + r),
                )
                ds = simulate_dataset(cfg)
                t_obs, flux, flux_err = ds["t_obs"], ds["flux"], ds["flux_err"]

                # 1. Lomb-Scargle
                ls_res = run_lomb_scargle(t_obs, flux, flux_err, p_min=30.0, p_max=300.0)
                ls_ind = compute_detection_indicators(
                    fap=ls_res["fap"],
                    p_hat=ls_res["best_period"],
                    p_true=cfg.P0,
                    fap_threshold=0.01,
                    epsilon=0.15,
                )

                # 2. Peak spacing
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
                    "jitter_model": j_model,
                    "jitter_ratio": jr,
                    "realization_id": r,
                    "ls_period": ls_res["best_period"],
                    "ls_fap": ls_res["fap"],
                    "ls_period_error": ls_ind["period_error"],
                    "ls_d_sig": ls_ind["d_sig"],
                    "ls_d_correct": ls_ind["d_correct"],
                    "ls_d_reliable": ls_ind["d_reliable"],
                    "peak_period": pk_p,
                    "peak_period_error": pk_ind["period_error"],
                    "peak_d_sig": pk_ind["d_sig"],
                    "peak_d_correct": pk_ind["d_correct"],
                    "peak_d_reliable": pk_ind["d_reliable"],
                })

    df = pd.DataFrame(results)
    out_csv = OUT_DATA / "jitter_ablation_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"  + Saved data: {out_csv}")

    plot_jitter_ablation(df)
    return df


def plot_jitter_ablation(df: pd.DataFrame) -> None:
    # Separate accumulating (Model B) as baseline, and non-accumulating (Model A)
    df_acc = df[df["jitter_model"] == "accumulating"]
    df_non = df[df["jitter_model"] == "non_accumulating"]

    agg_acc_ls = aggregate_rates(df_acc, group_col="jitter_ratio", method_prefix="ls_")
    agg_acc_pk = aggregate_rates(df_acc, group_col="jitter_ratio", method_prefix="peak_")
    agg_non_ls = aggregate_rates(df_non, group_col="jitter_ratio", method_prefix="ls_")

    # ========================================================
    # FIGURE 2: THE CORE THESIS PLOT (R_sig vs R_reliable)
    # ========================================================
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=200)

    # 1. R_sig (Statistical Significance) - stays dangerously high!
    ax.plot(agg_acc_ls["jitter_ratio"], agg_acc_ls["r_sig"] * 100,
            "o--", color="#D32F2F", lw=2.0, ms=6, label=r"Statistical Significance $R_{\rm sig}$ (FAP < 0.01 alone)")

    # 2. R_reliable (Physical True Period Recovery) - collapses!
    ax.plot(agg_acc_ls["jitter_ratio"], agg_acc_ls["r_reliable"] * 100,
            "s-", color="#1976D2", lw=2.4, ms=6, label=r"Reliable Recovery $R_{\rm reliable}$ (FAP < 0.01 & $|\Delta P/P_0| \leq 0.15$)")
    ax.fill_between(agg_acc_ls["jitter_ratio"],
                    agg_acc_ls["reliable_ci_low"] * 100, agg_acc_ls["reliable_ci_high"] * 100,
                    color="#2196F3", alpha=0.18, label="LS 95% Wilson CI")

    # 3. Peak spacing method comparison
    ax.plot(agg_acc_pk["jitter_ratio"], agg_acc_pk["r_reliable"] * 100,
            "^:", color="#E65100", lw=2.0, ms=6, label=r"Peak Spacing $R_{\rm reliable}$")

    # 4. Model A (Non-accumulating) comparison
    ax.plot(agg_non_ls["jitter_ratio"], agg_non_ls["r_reliable"] * 100,
            "d-.", color="#7B1FA2", lw=1.5, ms=5, label=r"Model A Non-accumulating $R_{\rm reliable}$")

    # Benchmarks
    ax.axvline(0.016, color="#2E7D32", ls=":", lw=1.3)
    ax.text(0.018, 25, "eRO-QPE2\n(0.016)", color="#2E7D32", fontsize=8.5, fontweight="bold")

    ax.axvline(0.019, color="#00838F", ls=":", lw=1.3)
    ax.text(0.022, 60, "ASASSN-14ko\n(0.019)", color="#006064", fontsize=8.5, fontweight="bold")

    ax.axvline(0.178, color="#880E4F", ls=":", lw=1.3)
    ax.text(0.182, 40, "eRO-QPE1 (Chaotic)\n(0.178)", color="#880E4F", fontsize=8.5, fontweight="bold")

    # 50% recovery line
    ax.axhline(50, color="#9E9E9E", ls="--", lw=1.0, alpha=0.8)

    ax.set_xlabel(r"Timing Jitter Level $\sigma_{\rm jitter} / P_0$", fontsize=11, fontweight="bold")
    ax.set_ylabel("Detection & Recovery Rates (%)", fontsize=11, fontweight="bold")
    ax.set_title("Figure 2: Statistical Significance vs. True Physical Period Recovery\n(Lomb-Scargle remains significant while period recovery collapses)", fontsize=11)
    ax.set_xlim(0.0, 0.35)
    ax.set_ylim(-2, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="center right", framealpha=0.95)

    plt.tight_layout()
    fig2_path = OUT_FIGS / "fig2_detection_vs_reliability.png"
    plt.savefig(fig2_path)
    print(f"  + Saved Figure 2: {fig2_path}")
    plt.close()

    # ========================================================
    # FIGURE 1: PERIOD ESTIMATION ERROR VS JITTER
    # ========================================================
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=200)

    # Accumulating (Model B)
    ax.plot(agg_acc_ls["jitter_ratio"], agg_acc_ls["error_p50"] * 100,
            "s-", color="#1976D2", lw=2.2, ms=6, label="Model B: Accumulating Jitter (Median)")
    ax.fill_between(agg_acc_ls["jitter_ratio"],
                    agg_acc_ls["error_p16"] * 100, agg_acc_ls["error_p84"] * 100,
                    color="#2196F3", alpha=0.20, label="Model B (16%–84% quantile)")

    # Non-accumulating (Model A)
    ax.plot(agg_non_ls["jitter_ratio"], agg_non_ls["error_p50"] * 100,
            "o--", color="#7B1FA2", lw=2.0, ms=6, label="Model A: Non-accumulating Jitter (Median)")
    ax.fill_between(agg_non_ls["jitter_ratio"],
                    agg_non_ls["error_p16"] * 100, agg_non_ls["error_p84"] * 100,
                    color="#9C27B0", alpha=0.15, label="Model A (16%–84% quantile)")

    ax.axhline(15, color="#D32F2F", ls="--", lw=1.2, label="Acceptable Error Limit (15%)")
    ax.set_xlabel(r"Timing Jitter Level $\sigma_{\rm jitter} / P_0$", fontsize=11, fontweight="bold")
    ax.set_ylabel(r"Relative Period Error $|\hat{P} - P_0| / P_0$ (%)", fontsize=11, fontweight="bold")
    ax.set_title("Figure 1: Period Estimation Error: Accumulating vs. Non-accumulating Jitter", fontsize=11)
    ax.set_xlim(0.0, 0.35)
    ax.set_ylim(0, 75)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.95)

    plt.tight_layout()
    fig1_path = OUT_FIGS / "fig1_period_error_vs_jitter.png"
    plt.savefig(fig1_path)
    print(f"  + Saved Figure 1: {fig1_path}")
    plt.close()


if __name__ == "__main__":
    run_jitter_ablation(n_realizations=100)
