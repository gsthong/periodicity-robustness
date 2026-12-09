#!/usr/bin/env python3
"""
experiments/05_real_data_asassn14ko.py — Real-World Validation on ASASSN-14ko
=============================================================================

Runs the identical benchmark pipeline on 895 real ASAS-SN V & g optical epochs
spanning 6.1 years (Payne et al. 2021), computes quadratic O-C ephemeris with
500-sample bootstrap uncertainties, generates Figure 6, and exports
``web/public/data/asassn14ko.json``.
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from periodicity_bench.real_data import (
    load_asassn14ko_optical,
    fit_asassn14ko_ephemeris,
    load_targets_catalog,
)
from periodicity_bench.period_search import run_lomb_scargle
from periodicity_bench.metrics import compute_detection_indicators
from periodicity_bench.plotting import apply_pub_style, save_pub_figure, PALETTE

ROOT = Path(__file__).resolve().parent.parent
OUT_FIGS = ROOT / "figures"
WEB_DATA = ROOT / "web" / "public" / "data"
OUT_FIGS.mkdir(parents=True, exist_ok=True)
WEB_DATA.mkdir(parents=True, exist_ok=True)


def run_asassn14ko_benchmark() -> dict:
    apply_pub_style()
    print("\n[Exp 05] Running Identical Benchmark Pipeline on ASASSN-14ko...")

    ds = load_asassn14ko_optical()
    t_days, flux, flux_err = ds["t_days"], ds["flux"], ds["flux_err"]
    duration = ds["duration"]

    p_ref_payne = 115.2
    ls_res = run_lomb_scargle(t_days, flux, flux_err, p_min=40.0, p_max=250.0)
    ls_ind = compute_detection_indicators(
        fap=ls_res["fap"],
        p_hat=ls_res["best_period"],
        p_true=p_ref_payne,
        fap_threshold=0.01,
        epsilon=0.15,
    )

    eph = fit_asassn14ko_ephemeris(t_days, flux, p_ref=p_ref_payne, n_bootstrap=500, seed=42)

    print(f"  + Observed baseline: {duration:.1f} days ({ds['n_epochs']} points)")
    print(f"  + Lomb-Scargle: P = {ls_res['best_period']:.2f} d | FAP = {ls_res['fap']:.2e} | D_reliable = {ls_ind['d_reliable']}")
    print(f"  + Quadratic Ephemeris: P = {eph['P_quad']:.2f} +/- {eph['P_quad_err']:.2f} d | "
          f"Pdot = {eph['Pdot_quad']:.5f} +/- {eph['Pdot_quad_err']:.5f} | RMS O-C = {eph['rms_quad']:.2f} d")
    print(f"  + Measured optical jitter ratio: sigma/P0 = {eph['jitter_ratio']:.4f} +/- {eph['jitter_ratio_err']:.4f}")

    # Plot 4-panel publication figure
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.0))

    ax = axes[0, 0]
    ax.errorbar(t_days, flux, yerr=flux_err, fmt=".k", ms=2.8, alpha=0.48, lw=0.5, label="ASAS-SN (V & g)")
    for idx_pt, pt in enumerate(eph["peak_t"]):
        ax.axvline(pt, color=PALETTE["red"], ls="--", lw=0.8, alpha=0.45,
                   label="Detected Outburst Peak" if idx_pt == 0 else "")
    ax.set_xlabel("Time from survey start (days)")
    ax.set_ylabel(r"Flux $F_\lambda$ ($10^{-15}\;{\rm erg\,s^{-1}\,cm^{-2}\,\AA^{-1}}$)")
    ax.set_title("1. ASAS-SN Optical Light Curve of ASASSN-14ko (6.1 yr)")
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[0, 1]
    ax.plot(1.0 / ls_res["freq"], ls_res["power"], color=PALETTE["navy"], lw=1.3)
    ax.axvline(ls_res["best_period"], color=PALETTE["red"], ls="--", lw=1.6,
               label=f"LS Peak: P = {ls_res['best_period']:.2f} d")
    ax.axvline(p_ref_payne, color=PALETTE["green"], ls=":", lw=1.7,
               label=f"Payne+ (2021) $P_0$: {p_ref_payne:.1f} d")
    ax.axvline(ls_res["best_period"] / 2.0, color=PALETTE["orange"], ls="-.", lw=1.0,
               label=f"Harmonic (P/2 = {ls_res['best_period']/2.0:.1f} d)")
    ax.set_xlabel("Period (days)")
    ax.set_ylabel("Lomb-Scargle Power")
    ax.set_title(f"2. Lomb-Scargle Periodogram (FAP = {ls_res['fap']:.1e})")
    ax.set_xlim(30, 220)
    ax.legend(fontsize=8.5, loc="upper right")

    ax = axes[1, 0]
    ax.plot(eph["n_cycle"], eph["omc_lin"], "o", color=PALETTE["red"], ms=6,
            label=f"Linear Residuals (RMS = {eph['rms_lin']:.2f} d)")
    ax.plot(eph["n_fine"], eph["quad_model_vs_lin"], "-", color=PALETTE["navy"], lw=1.8,
            label=rf"Quadratic Model ($\dot{{P}} = {eph['Pdot_quad']:.5f} \pm {eph['Pdot_quad_err']:.5f}$)")
    ax.plot(eph["n_cycle"], eph["omc_quad"], "s", color=PALETTE["green"], ms=5,
            label=f"Quadratic Residuals (RMS = {eph['rms_quad']:.2f} d)")
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("Cycle Number (Epoch n)")
    ax.set_ylabel("O - C Residuals (days)")
    ax.set_title(rf"3. Downward O-C Curvature: Secular Decay ($\dot{{P}} = {eph['Pdot_quad']:.4f}$)")
    ax.legend(fontsize=8.2, loc="lower left")

    ax = axes[1, 1]
    phase = (t_days % ls_res["best_period"]) / ls_res["best_period"]
    ax.scatter(phase, flux, s=5, color="#4527A0", alpha=0.5, label="Phase [0, 1)")
    ax.scatter(phase + 1.0, flux, s=5, color=PALETTE["purple"], alpha=0.28, label="Phase [1, 2)")
    ax.set_xlabel(f"Orbital Phase (P = {ls_res['best_period']:.2f} d)")
    ax.set_ylabel(r"Flux $F_\lambda$")
    ax.set_title("4. Phase-Folded Light Curve")
    ax.set_xlim(0, 2.0)
    ax.legend(fontsize=8.5, loc="upper right")

    save_pub_figure(fig, OUT_FIGS / "fig6_asassn14ko_validation.png")
    print(f"  + Saved Figure 6: {OUT_FIGS / 'fig6_asassn14ko_validation.png'}")

    cat = load_targets_catalog()
    summary = {
        "n_epochs": ds["n_epochs"],
        "baseline_days": round(duration, 2),
        "baseline_years": round(duration / 365.25, 2),
        "n_flares_detected": eph["n_flares_detected"],
        "lomb_scargle_period_days": round(float(ls_res["best_period"]), 3),
        "lomb_scargle_fap": float(ls_res["fap"]),
        "d_reliable": bool(ls_ind["d_reliable"]),
        "linear_period_days": round(eph["P_lin"], 3),
        "linear_rms_days": round(eph["rms_lin"], 3),
        "quad_period_days": round(eph["P_quad"], 3),
        "quad_period_err_days": round(eph["P_quad_err"], 3),
        "pdot": round(eph["Pdot_quad"], 5),
        "pdot_err": round(eph["Pdot_quad_err"], 5),
        "quad_rms_days": round(eph["rms_quad"], 3),
        "jitter_ratio_optical": round(eph["jitter_ratio"], 4),
        "jitter_ratio_optical_err": round(eph["jitter_ratio_err"], 4),
        "catalog_targets": cat[["target", "category", "period_days", "period_dot", "jitter_rel", "offset_kpc"]].fillna(0.0).to_dict(orient="records"),
    }

    web_payload = {
        **summary,
        "t_days": [round(float(x), 2) for x in t_days],
        "flux": [round(float(x), 4) for x in flux],
        "peak_t": [round(float(x), 2) for x in eph["peak_t"]],
        "n_cycle": [int(x) for x in eph["n_cycle"]],
        "omc_lin": [round(float(x), 3) for x in eph["omc_lin"]],
        "omc_quad": [round(float(x), 3) for x in eph["omc_quad"]],
        "n_fine": [round(float(x), 2) for x in eph["n_fine"]],
        "quad_model_vs_lin": [round(float(x), 3) for x in eph["quad_model_vs_lin"]],
    }
    with open(WEB_DATA / "asassn14ko.json", "w", encoding="utf-8") as f:
        json.dump(web_payload, f)
    print(f"  + Exported web JSON -> {WEB_DATA / 'asassn14ko.json'}")

    return summary


if __name__ == "__main__":
    res = run_asassn14ko_benchmark()
    print(json.dumps(res, indent=2))
