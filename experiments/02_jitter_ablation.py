#!/usr/bin/env python3
"""
experiments/02_jitter_ablation.py — Timing Jitter Ablation & The Core Thesis
=============================================================================

Demonstrates: ``Statistical Periodicity (R_sig) != Physical Period Recovery (R_reliable)``

Evaluates Model A (non-accumulating) and Model B (accumulating lognormal intervals)
across ``sigma / P0`` in ``[0.0, 0.35]`` with 120 realizations per point.
Generates Figure 1 and Figure 2.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from periodicity_bench.simulator import SimulationConfig, simulate_dataset
from periodicity_bench.period_search import run_lomb_scargle, run_peak_interval
from periodicity_bench.metrics import compute_detection_indicators, aggregate_rates
from periodicity_bench.plotting import apply_pub_style, save_pub_figure, PALETTE

ROOT = Path(__file__).resolve().parent.parent
OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)

JITTER_RATIOS = np.linspace(0.0, 0.35, 8)


def run_jitter_ablation(n_realizations: int = 120) -> dict:
    apply_pub_style()
    print(f"\n[Exp 02] Running Timing Jitter Ablation ({n_realizations} runs/point)...")
    results = []
    models = ["non_accumulating", "accumulating"]

    for m_idx, j_model in enumerate(models):
        for j_idx, jr in enumerate(JITTER_RATIOS):
            jit_sigma = float(jr * 100.0)
            for r in range(n_realizations):
                # Deterministic collision-free integer seed derived from tuple
                seed = 200000 + m_idx * 10000 + j_idx * 500 + r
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
                    seed=seed,
                )
                ds = simulate_dataset(cfg)
                t_obs, flux, flux_err = ds["t_obs"], ds["flux"], ds["flux_err"]

                ls_res = run_lomb_scargle(t_obs, flux, flux_err, p_min=30.0, p_max=300.0)
                ls_ind = compute_detection_indicators(
                    fap=ls_res["fap"],
                    p_hat=ls_res["best_period"],
                    p_true=cfg.P0,
                    fap_threshold=0.01,
                    epsilon=0.15,
                )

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
                    "jitter_ratio": float(jr),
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
    df.to_csv(OUT_DATA / "jitter_ablation_results.csv", index=False)

    df_acc = df[df["jitter_model"] == "accumulating"]
    df_non = df[df["jitter_model"] == "non_accumulating"]
    agg_acc_ls = aggregate_rates(df_acc, group_col="jitter_ratio", method_prefix="ls_")
    agg_acc_pk = aggregate_rates(df_acc, group_col="jitter_ratio", method_prefix="peak_")
    agg_non_ls = aggregate_rates(df_non, group_col="jitter_ratio", method_prefix="ls_")

    _plot_jitter_ablation(agg_acc_ls, agg_acc_pk, agg_non_ls)

    curve = []
    for _, row in agg_acc_ls.iterrows():
        curve.append({
            "jitter_ratio": round(float(row["jitter_ratio"]), 4),
            "r_sig_pct": round(float(row["r_sig"] * 100.0), 2),
            "r_reliable_pct": round(float(row["r_reliable"] * 100.0), 2),
            "reliable_ci95_pct": [round(float(row["reliable_ci_low"] * 100.0), 2), round(float(row["reliable_ci_high"] * 100.0), 2)],
            "error_p50_pct": round(float(row["error_p50"] * 100.0), 2),
        })

    # Interpolate 50% collapse threshold for Model B
    jr_vals = agg_acc_ls["jitter_ratio"].values
    rel_vals = agg_acc_ls["r_reliable"].values
    collapse_50 = float(np.interp(0.5, rel_vals[::-1], jr_vals[::-1])) if np.min(rel_vals) < 0.5 < np.max(rel_vals) else None

    return {
        "n_realizations_per_point": n_realizations,
        "model_b_50pct_collapse_jitter": round(collapse_50, 4) if collapse_50 is not None else None,
        "model_b_ls_curve": curve,
        "model_a_max_jitter_r_reliable_pct": round(float(agg_non_ls["r_reliable"].iloc[-1] * 100.0), 2),
        "model_a_max_jitter_error_p50_pct": round(float(agg_non_ls["error_p50"].iloc[-1] * 100.0), 2),
    }


def _plot_jitter_ablation(agg_acc_ls: pd.DataFrame, agg_acc_pk: pd.DataFrame, agg_non_ls: pd.DataFrame) -> None:
    # Figure 2: Core Thesis Plot
    fig, ax = plt.subplots(figsize=(9.2, 5.4))

    ax.plot(agg_acc_ls["jitter_ratio"], agg_acc_ls["r_sig"] * 100,
            "o--", color=PALETTE["red"], lw=2.1, ms=6,
            label=r"Statistical Significance $R_{\rm sig}$ (FAP < 0.01 alone)")
    ax.plot(agg_acc_ls["jitter_ratio"], agg_acc_ls["r_reliable"] * 100,
            "s-", color=PALETTE["blue"], lw=2.5, ms=6,
            label=r"Reliable Recovery $R_{\rm reliable}$ (Model B, Lomb-Scargle)")
    ax.fill_between(agg_acc_ls["jitter_ratio"],
                    agg_acc_ls["reliable_ci_low"] * 100, agg_acc_ls["reliable_ci_high"] * 100,
                    color=PALETTE["blue"], alpha=0.18, label="LS 95% Wilson CI")
    ax.plot(agg_acc_pk["jitter_ratio"], agg_acc_pk["r_reliable"] * 100,
            "^:", color=PALETTE["orange"], lw=2.0, ms=6,
            label=r"Peak Spacing $R_{\rm reliable}$ (Model B)")
    ax.plot(agg_non_ls["jitter_ratio"], agg_non_ls["r_reliable"] * 100,
            "d-.", color=PALETTE["purple"], lw=1.7, ms=5,
            label=r"Model A Non-accumulating $R_{\rm reliable}$")

    # Astrophysical benchmarks positioned cleanly without overlaps
    ax.axvline(0.016, color=PALETTE["green"], ls=":", lw=1.4)
    ax.text(0.018, 16, "eRO-QPE2\n(0.016)", color=PALETTE["green"], fontsize=8.5, fontweight="bold")

    ax.axvline(0.0438, color=PALETTE["teal"], ls=":", lw=1.4)
    ax.text(0.048, 34, "ASASSN-14ko\n(0.044 optical)", color=PALETTE["teal"], fontsize=8.5, fontweight="bold")

    ax.axvline(0.178, color="#880E4F", ls=":", lw=1.4)
    ax.text(0.183, 56, "eRO-QPE1 (Chaotic)\n(0.178)", color="#880E4F", fontsize=8.5, fontweight="bold")

    ax.axhline(50, color="#9E9E9E", ls="--", lw=1.0, alpha=0.8)
    ax.set_xlabel(r"Timing Jitter Level $\sigma_{\rm jitter} / P_0$")
    ax.set_ylabel("Detection & Recovery Rate (%)")
    ax.set_title("Figure 2: Statistical Significance vs. True Physical Period Recovery\n(Lomb-Scargle remains significant while physical recovery collapses)")
    ax.set_xlim(0.0, 0.355)
    ax.set_ylim(-2, 106)
    ax.legend(fontsize=8.5, loc="center right")

    save_pub_figure(fig, OUT_FIGS / "fig2_detection_vs_reliability.png")
    print(f"  + Saved Figure 2: {OUT_FIGS / 'fig2_detection_vs_reliability.png'}")

    # Figure 1: Relative Period Error vs Jitter
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    ax.plot(agg_acc_ls["jitter_ratio"], agg_acc_ls["error_p50"] * 100,
            "s-", color=PALETTE["blue"], lw=2.3, ms=6, label="Model B: Accumulating Jitter (Median)")
    ax.fill_between(agg_acc_ls["jitter_ratio"],
                    agg_acc_ls["error_p16"] * 100, agg_acc_ls["error_p84"] * 100,
                    color=PALETTE["blue"], alpha=0.20, label="Model B (16th–84th percentile)")

    ax.plot(agg_non_ls["jitter_ratio"], agg_non_ls["error_p50"] * 100,
            "o--", color=PALETTE["purple"], lw=2.0, ms=6, label="Model A: Non-accumulating Jitter (Median)")
    ax.fill_between(agg_non_ls["jitter_ratio"],
                    agg_non_ls["error_p16"] * 100, agg_non_ls["error_p84"] * 100,
                    color=PALETTE["purple"], alpha=0.14, label="Model A (16th–84th percentile)")

    ax.axhline(15, color=PALETTE["red"], ls="--", lw=1.3, label=r"Recovery Tolerance ($\epsilon = 15\%$)")
    ax.set_xlabel(r"Timing Jitter Level $\sigma_{\rm jitter} / P_0$")
    ax.set_ylabel(r"Relative Period Error $|\hat{P} - P_0| / P_0$ (%)")
    ax.set_title("Figure 1: Period Estimation Error — Accumulating vs. Non-accumulating Jitter")
    ax.set_xlim(0.0, 0.355)
    ax.set_ylim(0, 75)
    ax.legend(fontsize=8.5, loc="upper left")

    save_pub_figure(fig, OUT_FIGS / "fig1_period_error_vs_jitter.png")
    print(f"  + Saved Figure 1: {OUT_FIGS / 'fig1_period_error_vs_jitter.png'}")


if __name__ == "__main__":
    res = run_jitter_ablation(n_realizations=120)
    print(json.dumps(res, indent=2))
