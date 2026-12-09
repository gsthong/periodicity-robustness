#!/usr/bin/env python3
"""
experiments/10_period_drift_ablation.py — Period Drift & Secular Timing Evolution
=================================================================================

Maps the joint failure envelope in ``(sigma/P0, dP/dt)`` parameter space with
collision-free SeedSequence RNGs (35 trials/cell, 3,465 simulations).
Generates Figure 11 and exports ``web/public/data/period_drift_grid.json``.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from periodicity_bench.seeding import make_rng
from periodicity_bench.simulator import generate_burst_times, flare_lightcurve_profile
from periodicity_bench.cadence import ztf_cadence
from periodicity_bench.period_search import run_lomb_scargle
from periodicity_bench.metrics import compute_detection_indicators
from periodicity_bench.plotting import apply_pub_style, save_pub_figure, PALETTE

ROOT = Path(__file__).resolve().parent.parent
OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
WEB_DATA = ROOT / "web" / "public" / "data"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)
WEB_DATA.mkdir(parents=True, exist_ok=True)

DRIFT_VALS = np.linspace(-0.012, 0.012, 13)
JITTER_RATIOS = np.linspace(0.0, 0.25, 9)


def run_period_drift_ablation(n_trials: int = 35) -> dict:
    apply_pub_style()
    print(f"\n[Exp 10] Running Period Drift Ablation ({len(JITTER_RATIOS)} x {len(DRIFT_VALS)} grid, {n_trials} trials/cell)...")

    P0 = 100.0
    n_flares = 10
    duration = 1100.0
    results = []
    pbar = tqdm(total=len(JITTER_RATIOS) * len(DRIFT_VALS), desc="Drift Sweep")

    for jr_idx, jr in enumerate(JITTER_RATIOS):
        jit_sigma = float(jr * P0)
        for p_idx, pdot in enumerate(DRIFT_VALS):
            p_eff = P0 + 0.5 * float(pdot) * (n_flares * P0)
            rel_count = 0
            sig_count = 0
            errors = []

            for trial in range(n_trials):
                rng = make_rng(1000, jr_idx, p_idx, trial)
                bt = generate_burst_times(
                    P0=P0, n_flares=n_flares, jitter_sigma=jit_sigma,
                    jitter_model="accumulating", period_drift=float(pdot), rng=rng,
                )
                t_obs = ztf_cadence(duration=duration, step=3.0, seasonal_gap=True, dropout_fraction=0.30, rng=rng)
                flux_obs = flare_lightcurve_profile(t_obs, bt, t_rise=3.0, t_decay=15.0, baseline=0.0)
                flux_obs += rng.normal(0.0, 0.08, size=len(t_obs))
                flux_err = np.full_like(flux_obs, 0.08)

                ls_res = run_lomb_scargle(t_obs, flux_obs, flux_err, p_min=30.0, p_max=300.0)
                p_hat = ls_res["best_period"]
                ind = compute_detection_indicators(fap=ls_res["fap"], p_hat=p_hat, p_true=p_eff)
                if ind["d_reliable"]:
                    rel_count += 1
                if ind["d_sig"]:
                    sig_count += 1
                errors.append(abs(p_hat - p_eff) / p_eff)

            results.append({
                "jitter_ratio": float(jr),
                "pdot": float(pdot),
                "p_eff": float(p_eff),
                "r_reliable": rel_count / n_trials,
                "r_sig": sig_count / n_trials,
                "mean_fractional_error": float(np.mean(errors)),
            })
            pbar.update(1)

    pbar.close()
    df = pd.DataFrame(results)
    df.to_csv(OUT_DATA / "period_drift_grid_results.csv", index=False)

    # Read ASASSN-14ko coordinates if exported by Exp 05, otherwise use measured optical default
    as_json = WEB_DATA / "asassn14ko.json"
    as_jr, as_pdot = 0.0438, -0.00312
    if as_json.exists():
        with open(as_json, "r", encoding="utf-8") as f:
            d = json.load(f)
            as_jr = float(d.get("jitter_ratio_optical", as_jr))
            as_pdot = float(d.get("pdot", as_pdot))

    _render_drift_figures(df, as_jr=as_jr, as_pdot=as_pdot)
    _export_web_json(df, n_trials)

    sub_zero_jr = df[np.isclose(df["jitter_ratio"], 0.0)]
    r_at_pdot0 = float(sub_zero_jr[np.isclose(sub_zero_jr["pdot"], 0.0)]["r_reliable"].iloc[0] * 100.0)
    r_at_pdot_m012 = float(sub_zero_jr[np.isclose(sub_zero_jr["pdot"], -0.012)]["r_reliable"].iloc[0] * 100.0)
    r_at_pdot_p012 = float(sub_zero_jr[np.isclose(sub_zero_jr["pdot"], 0.012)]["r_reliable"].iloc[0] * 100.0)

    return {
        "n_trials_per_cell": n_trials,
        "total_simulations": int(len(df) * n_trials),
        "r_reliable_jr0_pdot0_pct": round(r_at_pdot0, 2),
        "r_reliable_jr0_pdot_m012_pct": round(r_at_pdot_m012, 2),
        "r_reliable_jr0_pdot_p012_pct": round(r_at_pdot_p012, 2),
    }


def _export_web_json(df: pd.DataFrame, n_trials: int) -> None:
    z_grid = []
    for pdot in DRIFT_VALS:
        row = []
        for jr in JITTER_RATIOS:
            val = float(df[np.isclose(df["pdot"], pdot) & np.isclose(df["jitter_ratio"], jr)]["r_reliable"].iloc[0] * 100.0)
            row.append(round(val, 2))
        z_grid.append(row)
    payload = {
        "jitter_ratios": [round(float(x), 4) for x in JITTER_RATIOS],
        "pdot_vals": [round(float(x), 5) for x in DRIFT_VALS],
        "n_trials_per_cell": n_trials,
        "r_reliable_pct": z_grid,
    }
    with open(WEB_DATA / "period_drift_grid.json", "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"  + Exported web JSON -> {WEB_DATA / 'period_drift_grid.json'}")


def _render_drift_figures(df: pd.DataFrame, as_jr: float, as_pdot: float) -> None:
    fig, (ax_contour, ax_slices) = plt.subplots(1, 2, figsize=(13.6, 5.5))

    J, P = np.meshgrid(JITTER_RATIOS, DRIFT_VALS)
    Z_rel = np.zeros_like(J)
    for i, pdot in enumerate(DRIFT_VALS):
        for j, jr in enumerate(JITTER_RATIOS):
            Z_rel[i, j] = float(df[np.isclose(df["pdot"], pdot) & np.isclose(df["jitter_ratio"], jr)]["r_reliable"].iloc[0] * 100.0)

    cp = ax_contour.contourf(J, P * 1000.0, Z_rel, levels=np.linspace(0, 100, 11), cmap="RdYlBu")
    cbar = fig.colorbar(cp, ax=ax_contour)
    cbar.set_label(r"Reliable Recovery Rate $R_{\rm reliable}$ (%)")

    cs = ax_contour.contour(J, P * 1000.0, Z_rel, levels=[50.0], colors="black", linewidths=2.0, linestyles="--")
    ax_contour.clabel(cs, fmt="50%% Boundary", fontsize=8.8)

    ax_contour.scatter([as_jr], [as_pdot * 1000.0], color="black", s=95, marker="*", zorder=10,
                       label=rf"ASASSN-14ko ($\dot{{P}}={as_pdot:.5f}, \sigma/P_0={as_jr:.3f}$)")
    ax_contour.set_xlabel(r"Stochastic Timing Jitter $\sigma / P_0$")
    ax_contour.set_ylabel(r"Secular Period Drift $\dot{P} = dP/dt$ ($\times 10^{-3}$)")
    ax_contour.set_title("A. 2D Phase Diagram: Joint Jitter–Drift Recovery Boundary")
    ax_contour.legend(loc="lower left", fontsize=8.4)

    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["red"]]
    for idx, j_sel in enumerate([0.0, 0.0625, 0.125, 0.1875]):
        sub = df[np.isclose(df["jitter_ratio"], j_sel, atol=0.01)].sort_values("pdot")
        ax_slices.plot(sub["pdot"] * 1000.0, sub["r_reliable"] * 100.0, marker="o", lw=1.9,
                       color=colors[idx], label=rf"$\sigma/P_0 = {j_sel:.3f}$")

    ax_slices.axvline(as_pdot * 1000.0, color=PALETTE["purple"], ls=":", lw=1.6,
                      label=rf"ASASSN-14ko ($\dot{{P}} = {as_pdot*1000:.2f}\times 10^{{-3}}$)")
    ax_slices.set_xlabel(r"Period Drift $\dot{P} = dP/dt$ ($\times 10^{-3}$)")
    ax_slices.set_ylabel(r"Reliable Recovery Rate $R_{\rm reliable}$ (%)")
    ax_slices.set_ylim(-5, 105)
    ax_slices.set_title("B. Recovery Degradation Across Secular Drift Rates")
    ax_slices.legend(loc="lower center", fontsize=8.4)

    fig.suptitle("Figure 11: Secular Period Evolution (dP/dt) Jointly Compresses the Reliable Envelope",
                 fontsize=12, fontweight="bold", y=1.01)
    save_pub_figure(fig, OUT_FIGS / "fig11_period_drift_phase_diagram.png")
    print(f"  + Saved Figure 11: {OUT_FIGS / 'fig11_period_drift_phase_diagram.png'}")


if __name__ == "__main__":
    res = run_period_drift_ablation(n_trials=35)
    print(json.dumps(res, indent=2))
