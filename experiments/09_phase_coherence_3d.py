#!/usr/bin/env python3
"""
experiments/09_phase_coherence_3d.py – 3D Phase Space Geometry & Phase Coherence
================================================================================
Scientific Thesis:
  Orbital periodicity detection fails because physical timing irregularities
  (accumulating random-walk jitter and secular period drift) disrupt phase coherence:
    phi_i = (t_i / P0) mod 1

This experiment visualizes and quantifies the destruction of phase coherence:
  1. 3D Event-Time Geometry: (x = t / P0, y = phi, z = flux)
     - Clockwork: Bursts line up at exact identical phase (R = 1.0)
     - Stationary Jitter: Bursts fluctuate around mean phase
     - Accumulating Jitter: Bursts diffuse randomly across [0, 1) phase space
     - Orbital Decay (dP/dt < 0): Bursts drift along a parabolic phase trajectory
  2. Quantitative Phase Coherence Sweep:
     sigma/P0  -->  Phase Vector Strength (Rayleigh R)  -->  Lomb-Scargle R_reliable
  3. Outputs:
     - figures/fig10_3d_phase_coherence.png (Publication 4-panel figure)
     - figures/hero_phase_coherence_3d.html (Interactive Plotly 3D trajectory)
"""

import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go

from simulator import SimulationConfig, generate_burst_times, flare_lightcurve_profile, simulate_dataset
from cadence import uniform_cadence, ztf_cadence
from period_search import run_lomb_scargle
from phase_space import compute_phase, phase_coherence_metric, generate_3d_phase_trajectory
from metrics import compute_detection_indicators

OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)


def run_phase_coherence_experiment(n_trials: int = 20) -> None:
    print(f"\n[Exp 09] Running Phase Coherence & 3D Phase Space Experiment...")

    P0 = 100.0
    n_flares = 10
    duration = 1100.0

    # 1. Generate 4 dynamical scenarios for 3D trajectory
    scenarios = [
        {
            "name": "Clockwork Orbit (Ideal)",
            "short": "Ideal (sigma=0, dP=0)",
            "color": "#1f77b4",
            "sigma": 0.0,
            "model": "none",
            "drift": 0.0,
        },
        {
            "name": "Stationary Jitter (Model A)",
            "short": "Stationary (sigma=0.08 P0)",
            "color": "#2ca02c",
            "sigma": 8.0,
            "model": "non_accumulating",
            "drift": 0.0,
        },
        {
            "name": "Accumulating Random Walk (Model B)",
            "short": "Random Walk (sigma=0.15 P0)",
            "color": "#d62728",
            "sigma": 15.0,
            "model": "accumulating",
            "drift": 0.0,
        },
        {
            "name": "Secular Orbital Decay (ASASSN-14ko-like)",
            "short": "Decay (dP/dt = -0.003)",
            "color": "#9467bd",
            "sigma": 4.0,
            "model": "accumulating",
            "drift": -0.00312,
        },
    ]

    t_fine = np.linspace(0.0, duration, 3500)
    data_scenarios = []

    for sc in scenarios:
        rng = np.random.default_rng(123)
        b_times = generate_burst_times(
            P0=P0,
            n_flares=n_flares,
            jitter_sigma=sc["sigma"],
            jitter_model=sc["model"],
            period_drift=sc["drift"],
            rng=rng,
        )
        flux_fine = flare_lightcurve_profile(t_fine, b_times, t_rise=3.0, t_decay=15.0, baseline=0.0)
        cycle_fine, phase_fine, flux_3d = generate_3d_phase_trajectory(t_fine, flux_fine, P0)

        # Burst peak phases
        b_phases = compute_phase(b_times, P0)
        b_cycles = b_times / P0
        coherence = phase_coherence_metric(b_times, P0)

        data_scenarios.append({
            "meta": sc,
            "burst_times": b_times,
            "b_phases": b_phases,
            "b_cycles": b_cycles,
            "coherence": coherence,
            "cycle_fine": cycle_fine,
            "phase_fine": phase_fine,
            "flux_fine": flux_3d,
        })
        print(f"  + {sc['name']}: Rayleigh Vector Strength R = {coherence['vector_strength']:.3f}, Circ Std = {coherence['circular_std']:.3f} rad")

    # 2. Quantitative Sweep: sigma / P0 -> Vector Strength R vs R_reliable
    print("  + Performing quantitative phase coherence sweep...")
    jitter_sweep = np.linspace(0.0, 0.35, 12)
    sweep_results = []

    for jr in jitter_sweep:
        j_sig = jr * P0
        r_vals = []
        rel_vals = []
        for trial in range(n_trials):
            rng_trial = np.random.default_rng(int(jr * 1000 + trial + 500))
            bt = generate_burst_times(
                P0=P0,
                n_flares=n_flares,
                jitter_sigma=j_sig,
                jitter_model="accumulating",
                rng=rng_trial,
            )
            coh = phase_coherence_metric(bt, P0)
            r_vals.append(coh["vector_strength"])

            # Simulate observation
            t_obs = ztf_cadence(duration=duration, step=3.0, seasonal_gap=True, dropout_fraction=0.30, rng=rng_trial)
            f_obs = flare_lightcurve_profile(t_obs, bt, t_rise=3.0, t_decay=15.0, baseline=0.0)
            f_obs += rng_trial.normal(0.0, 0.08, size=len(t_obs))
            ls_res = run_lomb_scargle(t_obs, f_obs, np.full_like(f_obs, 0.08), p_min=30.0, p_max=300.0)
            ind = compute_detection_indicators(fap=ls_res["fap"], p_hat=ls_res["best_period"], p_true=P0)
            rel_vals.append(1.0 if ind["d_reliable"] else 0.0)

        sweep_results.append({
            "jitter_ratio": jr,
            "mean_vector_strength": float(np.mean(r_vals)),
            "r_reliable": float(np.mean(rel_vals)),
        })

    df_sweep = pd.DataFrame(sweep_results)
    df_sweep.to_csv(OUT_DATA / "phase_coherence_sweep_results.csv", index=False)
    print(f"  + Saved sweep results -> {OUT_DATA / 'phase_coherence_sweep_results.csv'}")

    # 3. Render Publication Figure 10
    render_publication_figure(data_scenarios, df_sweep)

    # 4. Render Interactive 3D Plotly Figure
    render_interactive_plotly(data_scenarios)


def render_publication_figure(scenarios: list, df_sweep: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(14, 10), dpi=200)

    # 3D Trajectories (Top Left & Top Right)
    ax_3d_1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax_3d_2 = fig.add_subplot(2, 2, 2, projection="3d")

    # Panel 1: Ideal Clockwork in 3D
    s_ideal = scenarios[0]
    ax_3d_1.plot(s_ideal["cycle_fine"], s_ideal["phase_fine"], s_ideal["flux_fine"],
                 color=s_ideal["meta"]["color"], alpha=0.85, lw=1.2)
    ax_3d_1.scatter(s_ideal["b_cycles"], s_ideal["b_phases"], np.ones_like(s_ideal["b_cycles"]),
                    color="crimson", s=40, edgecolors="black", label=f"Burst Peaks (R = {s_ideal['coherence']['vector_strength']:.2f})")
    ax_3d_1.set_xlabel(r"Epoch Cycle $t / P_0$", fontsize=9, labelpad=5)
    ax_3d_1.set_ylabel(r"Phase $\phi = (t/P_0)\ \mathrm{mod}\ 1$", fontsize=9, labelpad=5)
    ax_3d_1.set_zlabel("Flux", fontsize=9, labelpad=5)
    ax_3d_1.set_title(f"A. Ideal Clockwork: Phase Coherent ($R = 1.00$)\nPeaks align at constant phase", fontsize=10.5, pad=10)
    ax_3d_1.view_init(elev=24, azim=-120)
    ax_3d_1.legend(loc="upper left", fontsize=8)

    # Panel 2: Accumulating Random Walk Jitter in 3D
    s_chaos = scenarios[2]
    ax_3d_2.plot(s_chaos["cycle_fine"], s_chaos["phase_fine"], s_chaos["flux_fine"],
                 color=s_chaos["meta"]["color"], alpha=0.75, lw=1.0)
    ax_3d_2.scatter(s_chaos["b_cycles"], s_chaos["b_phases"], np.ones_like(s_chaos["b_cycles"]),
                    color="black", s=40, edgecolors="white", label=f"Burst Peaks (R = {s_chaos['coherence']['vector_strength']:.2f})")
    ax_3d_2.set_xlabel(r"Epoch Cycle $t / P_0$", fontsize=9, labelpad=5)
    ax_3d_2.set_ylabel(r"Phase $\phi = (t/P_0)\ \mathrm{mod}\ 1$", fontsize=9, labelpad=5)
    ax_3d_2.set_zlabel("Flux", fontsize=9, labelpad=5)
    ax_3d_2.set_title(f"B. Random Walk Jitter: Phase Decoherence ($R = {s_chaos['coherence']['vector_strength']:.2f}$)\nPhase drifts and wraps randomly across [0, 1)", fontsize=10.5, pad=10)
    ax_3d_2.view_init(elev=24, azim=-120)
    ax_3d_2.legend(loc="upper left", fontsize=8)

    # Panel 3: 2D Unfolded Phase Drift (Bottom Left)
    ax_phase = fig.add_subplot(2, 2, 3)
    for sc in scenarios:
        burst_idx = np.arange(len(sc["burst_times"]))
        ax_phase.plot(burst_idx, sc["b_phases"], marker="o", lw=1.8,
                      color=sc["meta"]["color"], label=f"{sc['meta']['short']} (R={sc['coherence']['vector_strength']:.2f})")
    ax_phase.set_xlabel("Burst Number $n$", fontsize=10)
    ax_phase.set_ylabel(r"Orbital Phase $\phi_n = (t_n / P_0)\ \mathrm{mod}\ 1$", fontsize=10)
    ax_phase.set_ylim(-0.05, 1.05)
    ax_phase.grid(True, alpha=0.3, ls="--")
    ax_phase.set_title("C. Flare Phase Tracking Across Epochs\n(Strict constancy vs Random Walk vs Parabolic Orbital Decay)", fontsize=10.5)
    ax_phase.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    # Panel 4: Quantitative Phase Coherence vs Detection Reliability (Bottom Right)
    ax_quant = fig.add_subplot(2, 2, 4)
    ax_quant.plot(df_sweep["jitter_ratio"], df_sweep["mean_vector_strength"], color="#1f77b4", marker="s",
                  lw=2.0, label="Mean Phase Vector Strength $R$")
    ax_quant.plot(df_sweep["jitter_ratio"], df_sweep["r_reliable"], color="#d62728", marker="o",
                  lw=2.0, ls="--", label=r"Lomb-Scargle Recovery $R_{\rm reliable}$")
    ax_quant.axhline(0.50, color="gray", ls=":", alpha=0.7, label=r"Critical Coherence Threshold ($R=0.5$)")
    ax_quant.set_xlabel(r"Timing Jitter Level $\sigma / P_0$", fontsize=10)
    ax_quant.set_ylabel("Metric Value [0, 1]", fontsize=10)
    ax_quant.set_ylim(-0.05, 1.05)
    ax_quant.grid(True, alpha=0.3, ls="--")
    ax_quant.set_title("D. Mechanism: Phase Decoherence Collapses Recovery\n"
                       r"$\sigma / P_0 \rightarrow \mathrm{Vector\ Strength}\ R \rightarrow R_{\rm reliable}$", fontsize=10.5)
    ax_quant.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    fig.suptitle("Figure 10: 3D Phase-Time-Flux Geometry & The Mechanism of Periodicity Breakdown\n"
                 "Demonstrates how orbital timing jitter and period evolution physically disrupt phase coherence",
                 fontsize=12, fontweight="bold", y=0.99)

    plt.tight_layout()
    fig10_path = OUT_FIGS / "fig10_3d_phase_coherence.png"
    plt.savefig(fig10_path)
    print(f"  + Saved Figure 10: {fig10_path}")
    plt.close()


def render_interactive_plotly(scenarios: list) -> None:
    fig = go.Figure()

    for idx, sc in enumerate(scenarios):
        vis = (idx == 0)
        color = sc["meta"]["color"]
        name = sc["meta"]["name"]
        r_val = sc["coherence"]["vector_strength"]

        # Trajectory line
        fig.add_trace(go.Scatter3d(
            x=sc["cycle_fine"],
            y=sc["phase_fine"],
            z=sc["flux_fine"],
            mode="lines",
            line=dict(color=color, width=3.5),
            name=f"{name} (Trail)",
            visible=vis,
            hoverinfo="skip",
        ))

        # Flare Peak Points
        fig.add_trace(go.Scatter3d(
            x=sc["b_cycles"],
            y=sc["b_phases"],
            z=np.ones_like(sc["b_cycles"]) * 1.0,
            mode="markers+text",
            marker=dict(size=6, color="crimson", line=dict(color="black", width=1.5)),
            text=[f"Flare #{i+1}" for i in range(len(sc["b_cycles"]))],
            textposition="top center",
            name=f"{name} (Peaks, R={r_val:.2f})",
            visible=vis,
            hovertemplate="Cycle: %{x:.2f}<br>Phase: %{y:.3f}<br>Flux: %{z:.2f}<extra></extra>",
        ))

    # Dropdown menu to toggle dynamical regimes
    buttons = []
    n_sc = len(scenarios)
    for idx, sc in enumerate(scenarios):
        vis_mask = [False] * (n_sc * 2)
        vis_mask[2 * idx] = True
        vis_mask[2 * idx + 1] = True
        buttons.append(dict(
            label=sc["meta"]["name"],
            method="update",
            args=[
                {"visible": vis_mask},
                {"title": f"3D Phase Space Geometry: {sc['meta']['name']} (Rayleigh R = {sc['coherence']['vector_strength']:.3f})"}
            ]
        ))

    fig.update_layout(
        title="Hero 3D: Phase-Time-Flux Trajectory Engine (t/P0, Phase, Flux)",
        template="plotly_white",
        font=dict(family="Georgia, serif", size=12),
        scene=dict(
            xaxis=dict(title="Epoch Cycle (t / P0)", range=[0, 11]),
            yaxis=dict(title="Orbital Phase phi in [0, 1)", range=[0, 1]),
            zaxis=dict(title="Flux", range=[-0.2, 1.4]),
            camera=dict(eye=dict(x=-1.5, y=-1.6, z=1.1)),
        ),
        updatemenus=[dict(
            type="dropdown",
            direction="down",
            x=0.01, y=0.99,
            showactive=True,
            buttons=buttons,
        )],
        margin=dict(l=20, r=20, t=60, b=20),
        height=680,
    )

    out_html = OUT_FIGS / "hero_phase_coherence_3d.html"
    fig.write_html(out_html)
    print(f"  + Saved Hero Phase Coherence 3D (HTML) -> {out_html}")


if __name__ == "__main__":
    run_phase_coherence_experiment(n_trials=20)
