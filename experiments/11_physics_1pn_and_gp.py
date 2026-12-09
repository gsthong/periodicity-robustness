#!/usr/bin/env python3
"""
experiments/11_physics_1pn_and_gp.py — 1PN Relativistic Orbit & Blind GP Recovery
===================================================================================

Integrates a continuous 1PN Schwarzschild rosette orbit (REBOUND + REBOUNDx)
for an ASASSN-14ko-like repeating partial TDE (M_BH = 10^7 M_sun, P0 = 115.2 d,
beta = 0.90) and compares **blind** ``celerite2`` quasi-periodic GP regression
against Lomb-Scargle on the resulting physical light curve under ZTF cadence.

Saves Figure 12 and exports ``web/public/data/rebound_1pn_orbit.json``.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.timeseries import LombScargle

from periodicity_bench.seeding import make_rng
from periodicity_bench.rebound_orbit import simulate_rebound_precession
from periodicity_bench.simulator import flare_lightcurve_profile
from periodicity_bench.cadence import ztf_cadence
from periodicity_bench.gp_period import fit_gp_period, gp_period_scan
from periodicity_bench.plotting import apply_pub_style, save_pub_figure, PALETTE

ROOT = Path(__file__).resolve().parent.parent
OUT_FIGS = ROOT / "figures"
WEB_DATA = ROOT / "web" / "public" / "data"
OUT_FIGS.mkdir(parents=True, exist_ok=True)
WEB_DATA.mkdir(parents=True, exist_ok=True)


def run_1pn_and_gp_benchmark() -> dict:
    apply_pub_style()
    print("\n[Exp 11] Running 1PN Relativistic Orbit (REBOUNDx) & Blind celerite2 GP Comparison...")

    rng = make_rng(1100)
    orb = simulate_rebound_precession(
        M_bh_msun=1e7,
        P_days=115.2,
        n_orbits=10,
        beta=0.90,
        energy_loss_fraction=0.00208,
        turbulence_jitter_frac=0.008,
        rng=rng,
    )
    p = orb["params"]
    flares = orb["flare_times_days"]
    duration = float(flares[-1] + 50.0)

    # Observe physical 1PN flare train through ZTF-like cadence + photometric noise
    t_obs = ztf_cadence(duration=duration, step=3.0, seasonal_gap=True, dropout_fraction=0.30, rng=make_rng(1101))
    clean_flux = flare_lightcurve_profile(t_obs, flares, t_rise=3.0, t_decay=16.0, baseline=0.0)
    noise_sigma = 0.07
    flux_obs = clean_flux + make_rng(1102).normal(0.0, noise_sigma, len(t_obs))
    flux_err = np.full_like(flux_obs, noise_sigma)

    # Blind GP period fit (no true period passed!)
    gp_res = fit_gp_period(t_obs, flux_obs, flux_err, p_bounds=(40.0, 260.0), n_grid=55, n_starts=3)
    p_gp = gp_res["best_period"]
    p_grid, gp_lls = gp_period_scan(t_obs, flux_obs, flux_err, p_min=40.0, p_max=260.0, n_periods=85)
    delta_log_l = gp_lls - np.nanmax(gp_lls)

    # Lomb-Scargle on identical period grid
    ls = LombScargle(t_obs, flux_obs, flux_err)
    ls_power = ls.power(1.0 / p_grid)
    p_ls = float(p_grid[int(np.argmax(ls_power))])

    p_ref = p["P_days"]
    err_gp = abs(p_gp - p_ref) / p_ref * 100.0
    err_ls = abs(p_ls - p_ref) / p_ref * 100.0

    print(f"  + 1PN Precession: {orb['mean_precession_deg']:.2f} deg/orbit | Pdot(peri) = {orb['pdot_pericenter']:.5f}")
    print(f"  + Blind GP Period: {p_gp:.2f} d (err {err_gp:.2f}%) | LS Period: {p_ls:.2f} d (err {err_ls:.2f}%)")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))

    # Panel 1: 1PN Rosette Orbit
    ax = axes[0, 0]
    ax.plot(orb["x_history_au"], orb["y_history_au"], color=PALETTE["blue"], lw=1.0, alpha=0.82, label="1PN Star Trajectory (IAS15)")
    ax.plot(0, 0, "ko", ms=8, label=rf"SMBH ($10^7 M_\odot$)")
    c_rt = plt.Circle((0, 0), p["r_t_au"], color=PALETTE["red"], fill=False, ls="--", lw=1.3, label=f"Tidal $r_t$ ({p['r_t_au']:.2f} AU)")
    c_rsi = plt.Circle((0, 0), p["r_si_au"], color=PALETTE["orange"], fill=False, ls=":", lw=1.4, label=f"Stream Self-Int. $r_{{si}}$ ({p['r_si_au']:.1f} AU)")
    ax.add_patch(c_rt)
    ax.add_patch(c_rsi)
    ax.set_aspect("equal", "datalim")
    ax.set_xlabel("X (AU)")
    ax.set_ylabel("Y (AU)")
    ax.set_title(rf"A. 1PN Schwarzschild Rosette Orbit ($\Delta\omega = {orb['mean_precession_deg']:.1f}^\circ$/orbit)")
    ax.legend(fontsize=8.0, loc="upper right")

    # Panel 2: Orbital Decay from Periapsis Passages
    ax = axes[0, 1]
    epochs = np.arange(1, len(orb["pericenter_times_days"]))
    peri_intervals = np.diff(orb["pericenter_times_days"])
    flare_intervals = np.diff(flares)
    ax.plot(epochs, peri_intervals, "o-", color=PALETTE["navy"], lw=2.0, ms=5.5,
            label=rf"Periapsis Intervals ($\dot{{P}}_{{\rm peri}} = {orb['pdot_pericenter']:.5f}$)")
    ax.plot(epochs, flare_intervals, "s--", color=PALETTE["orange"], lw=1.5, ms=4.5, alpha=0.85,
            label=rf"Stream-Shock Flare Intervals ($\dot{{P}}_{{\rm flare}} = {orb['pdot_measured']:.5f}$)")
    ax.set_xlabel("Orbit Epoch $n$")
    ax.set_ylabel("Inter-Passage Period (days)")
    ax.set_title(r"B. Physical Secular Period Contraction ($\dot{P} < 0$)")
    ax.legend(fontsize=8.2, loc="lower left")

    # Panel 3: Observed Light Curve + Blind GP Fit
    ax = axes[1, 0]
    ax.errorbar(t_obs, flux_obs, yerr=flux_err, fmt=".k", ms=3.2, alpha=0.55, lw=0.6, label="ZTF-Sampled 1PN Light Curve")
    ax.plot(gp_res["t_pred"], gp_res["mu_pred"], color=PALETTE["blue"], lw=1.8, label=f"Blind GP Fit (P = {p_gp:.1f} d)")
    ax.fill_between(gp_res["t_pred"], gp_res["mu_pred"] - gp_res["std_pred"], gp_res["mu_pred"] + gp_res["std_pred"],
                    color=PALETTE["blue"], alpha=0.20, label=r"$1\sigma$ GP Credible Band")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Flux (Normalized)")
    ax.set_title("C. Blind Quasi-Periodic GP Regression (celerite2)")
    ax.legend(fontsize=8.2, loc="upper right")

    # Panel 4: GP Marginal Log-Likelihood vs Lomb-Scargle
    ax = axes[1, 1]
    ax.plot(p_grid, delta_log_l, "-", color=PALETTE["green"], lw=2.0, label=r"GP $\Delta\ln\mathcal{L}(P)$ (Left)")
    ax.axvline(p_ref, color="black", ls="--", lw=1.5, label=f"Initial $P_0$ = {p_ref:.1f} d")
    ax.axvline(p_gp, color=PALETTE["blue"], ls=":", lw=1.8, label=f"GP Best = {p_gp:.1f} d ({err_gp:.1f}%)")
    ax.set_xlabel("Trial Period (days)")
    ax.set_ylabel(r"GP $\Delta\ln\mathcal{L}$", color=PALETTE["green"])
    ax.set_ylim(-40, 3)

    ax2 = ax.twinx()
    ax2.plot(p_grid, ls_power, "-", color=PALETTE["red"], lw=1.4, alpha=0.75, label=f"LS Best = {p_ls:.1f} d ({err_ls:.1f}%)")
    ax2.set_ylabel("Lomb-Scargle Power", color=PALETTE["red"])
    ax2.spines["top"].set_visible(False)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.8, loc="lower right")
    ax.set_title("D. GP Log-Likelihood vs. Lomb-Scargle Spectrum")

    fig.suptitle("Figure 12: 1PN Relativistic Partial-TDE Mechanics & Blind GP Period Recovery",
                 fontsize=12, fontweight="bold", y=1.01)
    save_pub_figure(fig, OUT_FIGS / "fig12_1pn_rebound_and_gp.png")
    print(f"  + Saved Figure 12: {OUT_FIGS / 'fig12_1pn_rebound_and_gp.png'}")

    # Export downsampled orbit trajectory for web verification/reference
    step = max(1, len(orb["x_history_au"]) // 700)
    web_payload = {
        "params": {k: round(float(v), 5) for k, v in p.items()},
        "mean_precession_deg": round(orb["mean_precession_deg"], 3),
        "pdot_pericenter": round(orb["pdot_pericenter"], 5),
        "pdot_measured": round(orb["pdot_measured"], 5),
        "theoretical_pdot": round(orb["theoretical_pdot"], 5),
        "gp_period_days": round(float(p_gp), 2),
        "gp_error_pct": round(float(err_gp), 2),
        "ls_period_days": round(float(p_ls), 2),
        "ls_error_pct": round(float(err_ls), 2),
        "x_au": [round(float(v), 3) for v in orb["x_history_au"][::step]],
        "y_au": [round(float(v), 3) for v in orb["y_history_au"][::step]],
        "pericenter_times_days": [round(float(v), 2) for v in orb["pericenter_times_days"]],
        "flare_times_days": [round(float(v), 2) for v in flares],
    }
    with open(WEB_DATA / "rebound_1pn_orbit.json", "w", encoding="utf-8") as f:
        json.dump(web_payload, f)
    print(f"  + Exported web JSON -> {WEB_DATA / 'rebound_1pn_orbit.json'}")

    return {
        "mean_precession_deg": web_payload["mean_precession_deg"],
        "pdot_pericenter": web_payload["pdot_pericenter"],
        "pdot_measured": web_payload["pdot_measured"],
        "theoretical_pdot": web_payload["theoretical_pdot"],
        "gp_period_days": web_payload["gp_period_days"],
        "gp_error_pct": web_payload["gp_error_pct"],
        "ls_period_days": web_payload["ls_period_days"],
        "ls_error_pct": web_payload["ls_error_pct"],
    }


if __name__ == "__main__":
    res = run_1pn_and_gp_benchmark()
    print(json.dumps(res, indent=2))
