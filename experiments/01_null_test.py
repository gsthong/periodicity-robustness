#!/usr/bin/env python3
"""
experiments/01_null_test.py — Null Hypothesis False Positive Benchmark
======================================================================

Measures the empirical False Alarm Rate (FAR) with Wilson 95% CIs across
200 trials each for:
  1. Damped Random Walk (DRW, AGN stochastic red noise)
  2. Stationary Poisson Random Bursts (no underlying orbital clock)
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from periodicity_bench.seeding import make_rng
from periodicity_bench.cadence import ztf_cadence
from periodicity_bench.null_models import generate_null_lightcurve
from periodicity_bench.period_search import run_lomb_scargle, run_peak_interval
from periodicity_bench.metrics import compute_detection_indicators, wilson_score_interval
from periodicity_bench.plotting import apply_pub_style, save_pub_figure, PALETTE

ROOT = Path(__file__).resolve().parent.parent
OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)


def run_null_benchmark(n_trials: int = 200, p_ref: float = 100.0) -> dict:
    apply_pub_style()
    print(f"\n[Exp 01] Running Null Hypothesis Benchmark ({n_trials} trials each)...")
    results = []

    for type_idx, n_type in enumerate(["drw", "poisson_flares"]):
        for i in tqdm(range(n_trials), desc=f"Null: {n_type}"):
            rng = make_rng(101, type_idx, i)
            t_obs = ztf_cadence(duration=1000.0, step=3.0, rng=rng)
            flux, flux_err = generate_null_lightcurve(t_obs, null_type=n_type, noise_sigma=0.08, rng=rng)

            ls_res = run_lomb_scargle(t_obs, flux, flux_err, p_min=30.0, p_max=300.0)
            ls_ind = compute_detection_indicators(
                fap=ls_res["fap"],
                p_hat=ls_res["best_period"],
                p_true=p_ref,
                fap_threshold=0.01,
                epsilon=0.15,
            )

            pk_res = run_peak_interval(t_obs, flux, prominence=float(np.std(flux) * 0.75))
            pk_p = pk_res["period_median"]
            pk_ind = compute_detection_indicators(
                fap=0.0 if pk_res["n_peaks"] >= 3 else 1.0,
                p_hat=pk_p,
                p_true=p_ref,
                fap_threshold=0.01,
                epsilon=0.15,
            )

            results.append({
                "null_type": n_type,
                "trial_id": i,
                "ls_fap": ls_res["fap"],
                "ls_period": ls_res["best_period"],
                "ls_d_sig": ls_ind["d_sig"],
                "ls_d_correct": ls_ind["d_correct"],
                "ls_d_reliable": ls_ind["d_reliable"],
                "peak_n_peaks": pk_res["n_peaks"],
                "peak_period": pk_p,
                "peak_detected": pk_ind["d_reliable"],
            })

    df = pd.DataFrame(results)
    df.to_csv(OUT_DATA / "null_benchmark_results.csv", index=False)

    summary_rows = []
    summary_dict = {}
    for n_type in ["drw", "poisson_flares"]:
        sub = df[df["null_type"] == n_type]
        n = len(sub)
        r_n, n_lo, n_hi = wilson_score_interval(int(sub["ls_d_sig"].sum()), n)
        r_s, s_lo, s_hi = wilson_score_interval(int(sub["ls_d_reliable"].sum()), n)
        r_p, p_lo, p_hi = wilson_score_interval(int(sub["peak_detected"].sum()), n)
        summary_rows.append({
            "null_type": n_type,
            "n_trials": n,
            "naive_fap_rate": r_n, "naive_lo": n_lo, "naive_hi": n_hi,
            "strict_ls_rate": r_s, "strict_lo": s_lo, "strict_hi": s_hi,
            "peak_rate": r_p, "peak_lo": p_lo, "peak_hi": p_hi,
        })
        summary_dict[n_type] = {
            "n_trials": n,
            "naive_fap_alarm_rate_pct": round(r_n * 100.0, 2),
            "naive_fap_ci95_pct": [round(n_lo * 100.0, 2), round(n_hi * 100.0, 2)],
            "strict_ls_rate_pct": round(r_s * 100.0, 2),
            "strict_ls_ci95_pct": [round(s_lo * 100.0, 2), round(s_hi * 100.0, 2)],
            "peak_spacing_rate_pct": round(r_p * 100.0, 2),
            "peak_spacing_ci95_pct": [round(p_lo * 100.0, 2), round(p_hi * 100.0, 2)],
        }

    summary_df = pd.DataFrame(summary_rows)
    print("\n--> Null Hypothesis Summary:")
    print(summary_df.to_string(index=False))

    _plot_null_results(summary_df)
    return summary_dict


def _plot_null_results(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    x = np.arange(len(summary))
    width = 0.26

    bars_spec = [
        ("naive_fap_rate", "naive_lo", "naive_hi", -width, PALETTE["red"], "Naive Lomb-Scargle (FAP < 0.01 alone)"),
        ("strict_ls_rate", "strict_lo", "strict_hi", 0.0, PALETTE["blue"], r"Strict LS (FAP < 0.01 & $|\hat{P}-P_0|/P_0 < 0.15$)"),
        ("peak_rate", "peak_lo", "peak_hi", width, PALETTE["orange"], r"Peak Spacing ($\geq 3$ peaks & $|\hat{P}-P_0|/P_0 < 0.15$)"),
    ]

    for col, lo_col, hi_col, offset, color, label in bars_spec:
        vals = summary[col].values * 100.0
        yerr_lo = np.maximum(0.0, vals - summary[lo_col].values * 100.0)
        yerr_hi = np.maximum(0.0, summary[hi_col].values * 100.0 - vals)
        rects = ax.bar(
            x + offset, vals, width, yerr=[yerr_lo, yerr_hi],
            capsize=4, error_kw={"lw": 1.2, "ecolor": "#263238"},
            label=label, color=color, alpha=0.88,
        )
        for rect, yh in zip(rects, yerr_hi):
            h = rect.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2.0, h + yh),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([
        "Damped Random Walk\n(AGN Red Noise, $\\tau=150$ d)",
        "Poisson Random Bursts\n(Stationary Point Process)",
    ], fontsize=10, fontweight="bold")
    ax.set_ylabel("Empirical False Alarm Rate (%)")
    ax.set_title("Figure 3: Null Hypothesis Benchmark — The Naive FAP Trap\n(With Wilson 95% Confidence Intervals; N = 200 trials per process)")
    ax.set_ylim(0, 118)
    ax.legend(fontsize=8.5, loc="upper right")

    fig_path = OUT_FIGS / "fig3_null_false_alarms.png"
    save_pub_figure(fig, fig_path)
    print(f"  + Saved: {fig_path}")


if __name__ == "__main__":
    res = run_null_benchmark(n_trials=200)
    print(json.dumps(res, indent=2))
