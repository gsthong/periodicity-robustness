#!/usr/bin/env python3
"""
experiments/04_window_aliasing.py — Sampling Window Function & 1-Year Alias Trap
=================================================================================

Demonstrates the Convolution Theorem mechanism ``P_obs(f) = P_true(f) * |W(f)|^2``.
Generates Figure 5.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.timeseries import LombScargle

from periodicity_bench.seeding import make_rng
from periodicity_bench.cadence import ztf_cadence, window_function, predict_aliases
from periodicity_bench.simulator import SimulationConfig, simulate_dataset
from periodicity_bench.plotting import apply_pub_style, save_pub_figure, PALETTE

ROOT = Path(__file__).resolve().parent.parent
OUT_FIGS = ROOT / "figures"
OUT_FIGS.mkdir(parents=True, exist_ok=True)


def run_window_aliasing_analysis(T0: float = 100.0, duration: float = 1000.0) -> dict:
    apply_pub_style()
    print(f"\n[Exp 04] Running Sampling Window & Aliasing Analysis (T0 = {T0} d)...")

    rng = make_rng(404)
    t_obs = ztf_cadence(duration=duration, step=3.0, dropout_fraction=0.30, seasonal_gap=True, rng=rng)
    freqs = np.linspace(1e-4, 0.025, 4000)
    _, p_win = window_function(t_obs, freqs=freqs)

    f0 = 1.0 / T0
    f_yr = 1.0 / 365.25
    aliases_1 = [a for a in predict_aliases(T0, max_order=1)]
    p_a1_m = [a["period_days"] for a in aliases_1 if "f0 - 1" in a["label"]][0]
    p_a1_p = [a["period_days"] for a in aliases_1 if "f0 + 1" in a["label"]][0]
    alias_m1_minus = 1.0 / p_a1_m
    alias_m1_plus = 1.0 / p_a1_p

    cfg = SimulationConfig(
        P0=T0,
        n_flares=int(duration / T0),
        duration=duration,
        jitter_sigma=4.0,
        jitter_model="accumulating",
        cadence_type="ztf",
        seasonal_gaps=True,
        dropout_fraction=0.30,
        photometric_noise=0.08,
        seed=4123,
    )
    ds = simulate_dataset(cfg)
    ls = LombScargle(ds["t_obs"], ds["flux"], ds["flux_err"])
    p_ls = ls.power(freqs)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    ax = axes[0]
    ax.vlines(t_obs, 0, 1, color=PALETTE["blue"], lw=0.6, alpha=0.55)
    for yr in range(int(duration / 365.25) + 1):
        g_start = yr * 365.25 + 200.0
        g_end = yr * 365.25 + 280.0
        ax.axvspan(g_start, g_end, color="#FFCDD2", alpha=0.55,
                   label="Seasonal Solar Gap (80 d/yr)" if yr == 0 else "")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Observation Mask")
    ax.set_title("1. Ground-Based Survey Cadence (ZTF-like)")
    ax.set_xlim(0, duration)
    ax.set_ylim(0, 1.2)
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[1]
    ax.plot(freqs, p_win, color=PALETTE["slate"], lw=1.3, label=r"Window Power $|W(f)|^2$")
    ax.axvline(f_yr, color=PALETTE["red"], ls="--", lw=1.6, label=f"1-Year Peak: {f_yr:.4f} d$^{{-1}}$ (365.25 d)")
    ax.axvline(2 * f_yr, color=PALETTE["orange"], ls=":", lw=1.3, label=f"2-Year Harmonic: {2*f_yr:.4f} d$^{{-1}}$")
    ax.set_xlabel("Frequency f (1/day)")
    ax.set_ylabel(r"Window Power $|W(f)|^2$")
    ax.set_title("2. Spectral Window Power (1-Year Alias)")
    ax.set_xlim(0, 0.02)
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[2]
    ax.plot(freqs, p_ls, color=PALETTE["navy"], lw=1.3, label="Observed Lomb-Scargle")
    ax.axvline(f0, color=PALETTE["green"], ls="-", lw=2.0, label=f"True $f_0$ = {f0:.4f} d$^{{-1}}$ ($P_0$ = {T0:.0f} d)")
    ax.axvline(alias_m1_minus, color=PALETTE["red"], ls="--", lw=1.4,
               label=f"Alias $f_0 - f_{{yr}}$ (P = {p_a1_m:.1f} d, +{abs(p_a1_m-T0)/T0*100:.1f}%)")
    ax.axvline(alias_m1_plus, color=PALETTE["orange"], ls=":", lw=1.4,
               label=f"Alias $f_0 + f_{{yr}}$ (P = {p_a1_p:.1f} d, -{abs(p_a1_p-T0)/T0*100:.1f}%)")
    ax.set_xlabel("Frequency f (1/day)")
    ax.set_ylabel("Lomb-Scargle Power")
    ax.set_title("3. Convolution Aliasing Trap")
    ax.set_xlim(0, 0.02)
    ax.legend(fontsize=8.0, loc="upper right")

    fig_path = OUT_FIGS / "fig5_window_aliasing.png"
    save_pub_figure(fig, fig_path)
    print(f"  + Saved Figure 5: {fig_path}")

    # Measure window power precisely at f_yr
    idx_yr = int(np.argmin(np.abs(freqs - f_yr)))
    return {
        "true_period_days": T0,
        "f_yr_inv_days": round(f_yr, 6),
        "window_power_at_1yr": round(float(p_win[idx_yr]), 4),
        "alias_minus_days": round(float(p_a1_m), 2),
        "alias_minus_error_pct": round(float((p_a1_m - T0) / T0 * 100.0), 2),
        "alias_plus_days": round(float(p_a1_p), 2),
        "alias_plus_error_pct": round(float((p_a1_p - T0) / T0 * 100.0), 2),
    }


if __name__ == "__main__":
    res = run_window_aliasing_analysis(T0=100.0)
    print(json.dumps(res, indent=2))
