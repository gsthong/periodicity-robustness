#!/usr/bin/env python3
"""
experiments/10_period_drift_ablation.py – Period Drift & Secular Timing Evolution
================================================================================
Scientific Context:
  Astrophysical repeaters are rarely stationary oscillators. In repeating partial
  TDEs (like ASASSN-14ko, dP/dt = -0.00312) or extreme mass-ratio inspirals (EMRIs),
  the orbital period evolves secularly over time:
    P(t) = P0 + (dP/dt) * t
    t_n = t0 + n*P0 + 0.5 * (dP/dt) * P0 * n^2 + epsilon_n

Key Scientific Questions:
  1. What effective period does standard Lomb-Scargle recover when P evolves?
  2. How do period drift (dP/dt) and stochastic timing jitter (sigma / P0)
     interact to destroy period recovery?
  3. Where is the critical failure boundary in the (sigma/P0, dP/dt) parameter space?

Outputs:
  - data/processed/period_drift_grid_results.csv
  - figures/fig11_period_drift_phase_diagram.png
"""

import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from simulator import generate_burst_times, flare_lightcurve_profile
from cadence import ztf_cadence
from period_search import run_lomb_scargle
from metrics import compute_detection_indicators

OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)

DRIFT_VALS = np.linspace(-0.006, 0.006, 11)  # Includes ASASSN-14ko at -0.00312
JITTER_RATIOS = np.linspace(0.0, 0.25, 9)     # sigma / P0


def run_period_drift_ablation(n_trials: int = 25) -> pd.DataFrame:
    print(f"\n[Exp 10] Running Period Drift Ablation ({len(JITTER_RATIOS)} x {len(DRIFT_VALS)} grid, {n_trials} trials/cell)...")

    P0 = 100.0
    n_flares = 10
    duration = 1100.0

    results = []
    pbar = tqdm(total=len(JITTER_RATIOS) * len(DRIFT_VALS), desc="Drift Sweep")

    for jr in JITTER_RATIOS:
        jit_sigma = jr * P0
        for pdot in DRIFT_VALS:
            # Theoretical effective period over observation window
            p_eff = P0 + 0.5 * pdot * (n_flares * P0)

            rel_count = 0
            sig_count = 0
            errors = []

            for trial in range(n_trials):
                rng = np.random.default_rng(int(jr * 10000 + abs(pdot) * 100000 + trial))
                bt = generate_burst_times(
                    P0=P0,
                    n_flares=n_flares,
                    jitter_sigma=jit_sigma,
                    jitter_model="accumulating",
                    period_drift=pdot,
                    rng=rng,
                )

                t_obs = ztf_cadence(duration=duration, step=3.0, seasonal_gap=True, dropout_fraction=0.30, rng=rng)
                flux_obs = flare_lightcurve_profile(t_obs, bt, t_rise=3.0, t_decay=15.0, baseline=0.0)
                flux_obs += rng.normal(0.0, 0.08, size=len(t_obs))
                flux_err = np.full_like(flux_obs, 0.08)

                ls_res = run_lomb_scargle(t_obs, flux_obs, flux_err, p_min=30.0, p_max=300.0)
                p_hat = ls_res["best_period"]
                fap = ls_res["fap"]

                # Recovery evaluated against effective physical period
                ind = compute_detection_indicators(fap=fap, p_hat=p_hat, p_true=p_eff, fap_threshold=0.01, epsilon=0.15)
                if ind["d_reliable"]:
                    rel_count += 1
                if ind["d_sig"]:
                    sig_count += 1

                errors.append(abs(p_hat - p_eff) / p_eff)

            results.append({
                "jitter_ratio": jr,
                "pdot": pdot,
                "p_eff": p_eff,
                "r_reliable": rel_count / n_trials,
                "r_sig": sig_count / n_trials,
                "mean_fractional_error": float(np.mean(errors)),
            })
            pbar.update(1)

    pbar.close()
    df = pd.DataFrame(results)
    out_csv = OUT_DATA / "period_drift_grid_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"  + Saved drift grid results -> {out_csv}")

    render_drift_figures(df)
    return df


def render_drift_figures(df: pd.DataFrame) -> None:
    fig, (ax_contour, ax_slices) = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=200)

    # 1. 2D Contour Phase Diagram
    j_vals = sorted(df["jitter_ratio"].unique())
    pdot_vals = sorted(df["pdot"].unique())
    J, P = np.meshgrid(j_vals, pdot_vals)

    Z_rel = np.zeros_like(J)
    for i, pdot in enumerate(pdot_vals):
        for j, jr in enumerate(j_vals):
            sub = df[(df["pdot"] == pdot) & (df["jitter_ratio"] == jr)]
            Z_rel[i, j] = sub["r_reliable"].values[0] * 100.0

    cp = ax_contour.contourf(J, P * 1000.0, Z_rel, levels=np.linspace(0, 100, 11), cmap="RdYlBu")
    cbar = fig.colorbar(cp, ax=ax_contour)
    cbar.set_label(r"Reliable Recovery Rate $R_{\rm reliable}$ (%)", fontsize=10, fontweight="bold")

    # Critical 50% contour boundary
    cs = ax_contour.contour(J, P * 1000.0, Z_rel, levels=[50.0], colors="black", linewidths=2.0, linestyles="--")
    ax_contour.clabel(cs, fmt="50%% Boundary", fontsize=9)

    # Highlight ASASSN-14ko position
    ax_contour.scatter([0.0438], [-3.12], color="black", s=70, marker="*", zorder=10,
                       label=r"ASASSN-14ko ($\dot{P} = -3.12\times 10^{-3}, \sigma/P_0 = 0.044$)")

    ax_contour.set_xlabel(r"Stochastic Timing Jitter $\sigma / P_0$", fontsize=10.5, fontweight="bold")
    ax_contour.set_ylabel(r"Secular Period Drift $\dot{P} = dP/dt$ ($\times 10^{-3}$)", fontsize=10.5, fontweight="bold")
    ax_contour.set_title("A. 2D Phase Diagram: Periodicity Recovery Boundary\n"
                         r"Coupling between stochastic jitter and secular drift $\dot{P}$", fontsize=10.5)
    ax_contour.legend(loc="lower left", fontsize=8.5, framealpha=0.9)
    ax_contour.grid(True, alpha=0.3, ls=":")

    # 2. 1D Cross-Sections
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    selected_jitters = [0.0, 0.0625, 0.125, 0.1875]

    for idx, j_sel in enumerate(selected_jitters):
        sub = df[np.isclose(df["jitter_ratio"], j_sel, atol=0.01)]
        sub = sub.sort_values("pdot")
        col = colors[idx % len(colors)]
        ax_slices.plot(sub["pdot"] * 1000.0, sub["r_reliable"] * 100.0, marker="o", lw=1.8,
                       color=col, label=f"$\sigma/P_0 = {j_sel:.3f}$")

    ax_slices.axvline(-3.12, color="purple", ls=":", lw=1.5, label=r"ASASSN-14ko Drift ($\dot{P} = -3.12\times 10^{-3}$)")
    ax_slices.set_xlabel(r"Period Drift $\dot{P} = dP/dt$ ($\times 10^{-3}$)", fontsize=10.5, fontweight="bold")
    ax_slices.set_ylabel(r"Reliable Recovery Rate $R_{\rm reliable}$ (%)", fontsize=10.5, fontweight="bold")
    ax_slices.set_ylim(-5, 105)
    ax_slices.grid(True, alpha=0.3, ls="--")
    ax_slices.set_title("B. Recovery Degradation Across Drift Rates\n"
                        "Higher drift accelerates the destruction of Fourier coherence", fontsize=10.5)
    ax_slices.legend(loc="lower center", fontsize=8.5, framealpha=0.9)

    fig.suptitle("Figure 11: The Impact of Secular Period Evolution (dP/dt) on Periodicity Detection\n"
                 "Demonstrates how orbital decay and timing jitter jointly compress the reliable parameter envelope",
                 fontsize=12, fontweight="bold", y=0.995)

    plt.tight_layout()
    fig11_path = OUT_FIGS / "fig11_period_drift_phase_diagram.png"
    plt.savefig(fig11_path)
    print(f"  + Saved Figure 11: {fig11_path}")
    plt.close()


if __name__ == "__main__":
    run_period_drift_ablation(n_trials=25)
