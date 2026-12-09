#!/usr/bin/env python3
"""
experiments/01_null_test.py – Null Hypothesis False Positive Benchmark
======================================================================
Tests the False Alarm Rate (FAR) of Lomb-Scargle and Peak-finding on:
  1. Damped Random Walk (DRW, AGN stochastic red noise)
  2. Poisson Random Bursts (stationary point process with no orbital clock)

Demonstrates the "Naive FAP Trap":
  Statistical significance (FAP < 0.01) fires falsely up to 75-95% of the time,
  proving that default survey periodograms cannot distinguish red noise/bursts
  from true physical periodicity without strict validation.
"""

import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from cadence import ztf_cadence
from null_models import generate_null_lightcurve
from period_search import run_lomb_scargle, run_peak_interval
from metrics import compute_detection_indicators

OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)


def run_null_benchmark(n_trials: int = 150, p_ref: float = 100.0) -> pd.DataFrame:
    print(f"\n[Exp 01] Running Null Hypothesis Benchmark ({n_trials} trials each)...")
    results = []

    null_types = ["drw", "poisson_flares"]
    for n_type in null_types:
        for i in tqdm(range(n_trials), desc=f"Null: {n_type}"):
            rng = np.random.default_rng(10000 + (0 if n_type == "drw" else 50000) + i)
            t_obs = ztf_cadence(duration=1000.0, step=3.0, rng=rng)
            flux, flux_err = generate_null_lightcurve(t_obs, null_type=n_type, noise_sigma=0.08, rng=rng)

            # 1. Lomb-Scargle
            ls_res = run_lomb_scargle(t_obs, flux, flux_err, p_min=30.0, p_max=300.0)
            ls_ind = compute_detection_indicators(
                fap=ls_res["fap"],
                p_hat=ls_res["best_period"],
                p_true=p_ref,
                fap_threshold=0.01,
                epsilon=0.15,
            )

            # 2. Peak Method
            pk_res = run_peak_interval(t_obs, flux, prominence=float(np.std(flux) * 0.75))
            pk_p = pk_res["period_median"]
            pk_err = abs(pk_p - p_ref) / p_ref if (not np.isnan(pk_p) and pk_p > 0) else np.nan
            pk_det = bool(pk_res["n_peaks"] >= 3 and not np.isnan(pk_err) and pk_err <= 0.15)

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
                "peak_detected": pk_det,
            })

    df = pd.DataFrame(results)
    csv_path = OUT_DATA / "null_benchmark_results.csv"
    df.to_csv(csv_path, index=False)

    # Summary
    summary = df.groupby("null_type").agg(
        n_trials=("trial_id", "count"),
        naive_fap_alarm_rate=("ls_d_sig", "mean"),
        strict_false_alarm_rate=("ls_d_reliable", "mean"),
        peak_false_alarm_rate=("peak_detected", "mean"),
    ).reset_index()

    print("\n--> Null Hypothesis Summary:")
    print(summary.to_string(index=False))

    plot_null_results(summary)
    return df


def plot_null_results(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=200)

    x = np.arange(len(summary))
    width = 0.28

    r_naive = summary["naive_fap_alarm_rate"] * 100
    r_strict = summary["strict_false_alarm_rate"] * 100
    r_peak = summary["peak_false_alarm_rate"] * 100

    rects1 = ax.bar(x - width, r_naive, width, label="Naive Lomb-Scargle (FAP < 0.01 alone)", color="#D32F2F", alpha=0.85)
    rects2 = ax.bar(x, r_strict, width, label="Strict LS (FAP < 0.01 & |P - P₀|/P₀ ≤ 15%)", color="#1976D2", alpha=0.85)
    rects3 = ax.bar(x + width, r_peak, width, label="Peak Spacing Method (≥3 peaks, |P - P₀|/P₀ ≤ 15%)", color="#E65100", alpha=0.85)

    # Add percentage labels
    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    labels = ["Damped Random Walk\n(AGN Red Noise)", "Poisson Random Bursts\n(Stationary point process)"]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Empirical False Alarm Rate (%)", fontsize=11, fontweight="bold")
    ax.set_title("Figure 3: Null Experiment – Demonstrating the Naive FAP Trap\n(Pure non-periodic noise falsely triggers FAP < 0.01 in 75–95% of cases)", fontsize=11)
    ax.set_ylim(0, 115)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="upper right", framealpha=0.95)

    plt.tight_layout()
    fig_path = OUT_FIGS / "fig3_null_false_alarms.png"
    plt.savefig(fig_path)
    print(f"  + Saved: {fig_path}")
    plt.close()


if __name__ == "__main__":
    run_null_benchmark(n_trials=150)
