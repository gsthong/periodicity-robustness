#!/usr/bin/env python3
"""
experiments/04_window_aliasing.py – Sampling Window Function & The 1-Year Alias Trap
=====================================================================================
Demonstrates the Convolution Theorem mechanism:
  P_obs(f) = P_true(f) * |W(f)|^2

Ground-based optical surveys (ZTF, Rubin LSST) cannot observe near the Sun,
inducing seasonal gaps (~80 days every year) that produce intense spectral peaks
in the window function |W(f)|^2 at f_yr = 1/365.25 d^-1.
These convolve with the true signal f0 = 1/P0 to generate spurious aliases at:
  f_alias = |f0 +/- m * f_yr|

Outputs:
  - figures/fig5_window_aliasing.png
"""

import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt
from astropy.timeseries import LombScargle

from cadence import ztf_cadence, window_function
from simulator import SimulationConfig, simulate_dataset

OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)


def run_window_aliasing_analysis(T0: float = 100.0, duration: float = 1000.0) -> None:
    print(f"\n[Exp 04] Running Sampling Window & Aliasing Analysis (T0 = {T0} d)...")

    rng = np.random.default_rng(42)
    t_obs = ztf_cadence(duration=duration, step=3.0, dropout_fraction=0.30, seasonal_gap=True, rng=rng)

    # Window Function Spectrum
    freqs = np.linspace(1e-4, 0.025, 4000)
    _, p_win = window_function(t_obs, freqs=freqs)

    f0 = 1.0 / T0
    f_yr = 1.0 / 365.25

    # Simulated transient with slight jitter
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
        seed=123,
    )
    ds = simulate_dataset(cfg)

    ls = LombScargle(ds["t_obs"], ds["flux"], ds["flux_err"])
    p_ls = ls.power(freqs)

    # Calculate aliases
    alias_m1_minus = abs(f0 - f_yr)
    alias_m1_plus = abs(f0 + f_yr)
    alias_m2_minus = abs(f0 - 2 * f_yr)

    p_a1_m = 1.0 / alias_m1_minus
    p_a1_p = 1.0 / alias_m1_plus

    # Three-panel publication plot
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)

    # Panel 1: Cadence Timeline
    ax = axes[0]
    ax.vlines(t_obs, 0, 1, color="#1976D2", lw=0.6, alpha=0.5)
    for yr in range(int(duration / 365.25) + 1):
        g_start = yr * 365.25 + 200.0
        g_end = yr * 365.25 + 280.0
        ax.axvspan(g_start, g_end, color="#FFCDD2", alpha=0.5,
                   label="Seasonal Solar Gap (80 d/yr)" if yr == 0 else "")
    ax.set_xlabel("Time (days)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Observation Mask", fontsize=10.5, fontweight="bold")
    ax.set_title("1. Ground-based Survey Cadence (ZTF-like)", fontsize=11, fontweight="bold")
    ax.set_xlim(0, duration)
    ax.set_ylim(0, 1.2)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Panel 2: Window Function Power |W(f)|^2
    ax = axes[1]
    ax.plot(freqs, p_win, color="#37474F", lw=1.2, label=r"Window Power $|W(f)|^2$")
    ax.axvline(f_yr, color="#D32F2F", ls="--", lw=1.5, label=f"1-Year Peak: {f_yr:.4f} d⁻¹ (365.25 d)")
    ax.axvline(2 * f_yr, color="#FF8F00", ls=":", lw=1.2, label=f"2-Year Harmonic: {2*f_yr:.4f} d⁻¹")
    ax.set_xlabel("Frequency f (1/day)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel(r"Window Power $|W(f)|^2$", fontsize=10.5, fontweight="bold")
    ax.set_title("2. Spectral Window Power (Strong 1-Year Alias)", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 0.02)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Panel 3: Lomb-Scargle Convolved Spectrum
    ax = axes[2]
    ax.plot(freqs, p_ls, color="#1565C0", lw=1.3, label="Observed Lomb-Scargle")
    ax.axvline(f0, color="#2E7D32", ls="-", lw=2.0, label=f"True f₀ = {f0:.4f} d⁻¹ (P₀ = {T0:.0f} d)")
    ax.axvline(alias_m1_minus, color="#D32F2F", ls="--", lw=1.3,
               label=f"Alias f₀ - f_yr (P = {p_a1_m:.1f} d, +{abs(p_a1_m-T0)/T0*100:.1f}%)")
    ax.axvline(alias_m1_plus, color="#E65100", ls=":", lw=1.3,
               label=f"Alias f₀ + f_yr (P = {p_a1_p:.1f} d, -{abs(p_a1_p-T0)/T0*100:.1f}%)")
    ax.set_xlabel("Frequency f (1/day)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Lomb-Scargle Power", fontsize=10.5, fontweight="bold")
    ax.set_title("3. Aliasing Trap: Sampling Convolves with Signal", fontsize=11, fontweight="bold")
    ax.set_xlim(0, 0.02)
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig5_path = OUT_FIGS / "fig5_window_aliasing.png"
    plt.savefig(fig5_path)
    print(f"  + Saved Figure 5: {fig5_path}")
    plt.close()


if __name__ == "__main__":
    run_window_aliasing_analysis(T0=100.0)
