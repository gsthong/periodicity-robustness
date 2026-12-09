#!/usr/bin/env python3
"""
experiments/09_phase_coherence_3d.py — 3D Phase Space Geometry & Phase Coherence
================================================================================

Quantifies how timing jitter and secular period drift destroy Rayleigh phase
coherence ``R = (1/N) |sum exp(2*pi*i*phi_j)|``, collapsing Fourier recovery.
Saves Figure 10, interactive Plotly HTML, and ``web/public/data/phase_coherence_3d.json``.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go

from periodicity_bench.seeding import make_rng
from periodicity_bench.simulator import generate_burst_times, flare_lightcurve_profile
from periodicity_bench.cadence import ztf_cadence
from periodicity_bench.period_search import run_lomb_scargle
from periodicity_bench.phase_space import compute_phase, phase_coherence_metric, generate_3d_phase_trajectory
from periodicity_bench.metrics import compute_detection_indicators
from periodicity_bench.plotting import apply_pub_style, save_pub_figure, PALETTE

ROOT = Path(__file__).resolve().parent.parent
OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
WEB_DATA = ROOT / "web" / "public" / "data"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)
WEB_DATA.mkdir(parents=True, exist_ok=True)


def run_phase_coherence_experiment(n_trials: int = 50) -> dict:
    apply_pub_style()
    print(f"\n[Exp 09] Running Phase Coherence & 3D Phase Space Experiment ({n_trials} trials/point)...")

    P0 = 100.0
    n_flares = 10
    duration = 1100.0

    scenarios = [
        {"key": "clockwork", "name": "Clockwork Orbit (Ideal)", "short": "Ideal (sigma=0, dP=0)", "color": PALETTE["blue"], "sigma": 0.0, "model": "none", "drift": 0.0},
        {"key": "stationary", "name": "Stationary Jitter (Model A)", "short": "Stationary (sigma=0.08 P0)", "color": PALETTE["green"], "sigma": 8.0, "model": "non_accumulating", "drift": 0.0},
        {"key": "random_walk", "name": "Accumulating Random Walk (Model B)", "short": "Random Walk (sigma=0.15 P0)", "color": PALETTE["red"], "sigma": 15.0, "model": "accumulating", "drift": 0.0},
        {"key": "decay", "name": "Secular Orbital Decay (ASASSN-14ko)", "short": "Decay (dP/dt = -0.00312)", "color": PALETTE["purple"], "sigma": 4.38, "model": "accumulating", "drift": -0.00312},
    ]

    t_fine = np.linspace(0.0, duration, 1200)
    data_scenarios = []

    for s_idx, sc in enumerate(scenarios):
        rng = make_rng(900, s_idx)
        b_times = generate_burst_times(
            P0=P0, n_flares=n_flares, jitter_sigma=sc["sigma"],
            jitter_model=sc["model"], period_drift=sc["drift"], rng=rng,
        )
        flux_fine = flare_lightcurve_profile(t_fine, b_times, t_rise=3.0, t_decay=15.0, baseline=0.0)
        cycle_fine, phase_fine, flux_3d = generate_3d_phase_trajectory(t_fine, flux_fine, P0)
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
        print(f"  + {sc['name']}: Rayleigh R = {coherence['vector_strength']:.3f}, p = {coherence['rayleigh_p_value']:.2e}")

    jitter_sweep = np.linspace(0.0, 0.35, 12)
    sweep_results = []
    for jr_idx, jr in enumerate(jitter_sweep):
        j_sig = float(jr * P0)
        r_vals, rel_vals = [], []
        for trial in range(n_trials):
            rng_trial = make_rng(910, jr_idx, trial)
            bt = generate_burst_times(
                P0=P0, n_flares=n_flares, jitter_sigma=j_sig, jitter_model="accumulating", rng=rng_trial,
            )
            coh = phase_coherence_metric(bt, P0)
            r_vals.append(coh["vector_strength"])

            t_obs = ztf_cadence(duration=duration, step=3.0, seasonal_gap=True, dropout_fraction=0.30, rng=rng_trial)
            f_obs = flare_lightcurve_profile(t_obs, bt, t_rise=3.0, t_decay=15.0, baseline=0.0)
            f_obs += rng_trial.normal(0.0, 0.08, size=len(t_obs))
            ls_res = run_lomb_scargle(t_obs, f_obs, np.full_like(f_obs, 0.08), p_min=30.0, p_max=300.0)
            ind = compute_detection_indicators(fap=ls_res["fap"], p_hat=ls_res["best_period"], p_true=P0)
            rel_vals.append(1.0 if ind["d_reliable"] else 0.0)

        sweep_results.append({
            "jitter_ratio": float(jr),
            "mean_vector_strength": float(np.mean(r_vals)),
            "r_reliable": float(np.mean(rel_vals)),
        })

    df_sweep = pd.DataFrame(sweep_results)
    df_sweep.to_csv(OUT_DATA / "phase_coherence_sweep_results.csv", index=False)

    _render_publication_figure(data_scenarios, df_sweep)
    _render_interactive_plotly(data_scenarios)
    _export_web_json(data_scenarios, df_sweep)

    return {
        "n_trials_per_point": n_trials,
        "scenario_rayleigh_r": {
            sc["meta"]["key"]: round(sc["coherence"]["vector_strength"], 4)
            for sc in data_scenarios
        },
        "sweep_r_at_jr0": round(float(df_sweep.iloc[0]["mean_vector_strength"]), 4),
        "sweep_r_at_jr035": round(float(df_sweep.iloc[-1]["mean_vector_strength"]), 4),
    }


def _export_web_json(scenarios: list, df_sweep: pd.DataFrame) -> None:
    sc_out = []
    for sc in scenarios:
        # Downsample trajectory points cleanly while preserving peaks
        step = 2
        sc_out.append({
            "key": sc["meta"]["key"],
            "name": sc["meta"]["name"],
            "short": sc["meta"]["short"],
            "color": sc["meta"]["color"],
            "vector_strength": round(float(sc["coherence"]["vector_strength"]), 4),
            "circular_std": round(float(sc["coherence"]["circular_std"]), 4),
            "mean_phase": round(float(sc["coherence"]["mean_phase"]), 4),
            "rayleigh_p_value": float(sc["coherence"]["rayleigh_p_value"]),
            "burst_cycles": [round(float(x), 3) for x in sc["b_cycles"]],
            "burst_phases": [round(float(x), 4) for x in sc["b_phases"]],
            "cycle_fine": [round(float(x), 3) for x in sc["cycle_fine"][::step]],
            "phase_fine": [round(float(x), 4) for x in sc["phase_fine"][::step]],
            "flux_fine": [round(float(x), 4) for x in sc["flux_fine"][::step]],
        })
    payload = {
        "scenarios": sc_out,
        "sweep": df_sweep.round(4).to_dict(orient="records"),
    }
    with open(WEB_DATA / "phase_coherence_3d.json", "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"  + Exported web JSON -> {WEB_DATA / 'phase_coherence_3d.json'}")


def _render_publication_figure(scenarios: list, df_sweep: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(14, 10))
    ax_3d_1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax_3d_2 = fig.add_subplot(2, 2, 2, projection="3d")

    s_ideal = scenarios[0]
    ax_3d_1.plot(s_ideal["cycle_fine"], s_ideal["phase_fine"], s_ideal["flux_fine"], color=s_ideal["meta"]["color"], alpha=0.85, lw=1.2)
    ax_3d_1.scatter(s_ideal["b_cycles"], s_ideal["b_phases"], np.ones_like(s_ideal["b_cycles"]),
                    color="crimson", s=40, edgecolors="black", label=f"Burst Peaks (R = {s_ideal['coherence']['vector_strength']:.2f})")
    ax_3d_1.set_xlabel(r"Epoch Cycle $t / P_0$", labelpad=5)
    ax_3d_1.set_ylabel(r"Phase $\phi$", labelpad=5)
    ax_3d_1.set_zlabel("Flux", labelpad=5)
    ax_3d_1.set_title("A. Ideal Clockwork: Phase Coherent (R = 1.00)")
    ax_3d_1.view_init(elev=24, azim=-120)
    ax_3d_1.legend(loc="upper left", fontsize=8)

    s_chaos = scenarios[2]
    ax_3d_2.plot(s_chaos["cycle_fine"], s_chaos["phase_fine"], s_chaos["flux_fine"], color=s_chaos["meta"]["color"], alpha=0.75, lw=1.0)
    ax_3d_2.scatter(s_chaos["b_cycles"], s_chaos["b_phases"], np.ones_like(s_chaos["b_cycles"]),
                    color="black", s=40, edgecolors="white", label=f"Burst Peaks (R = {s_chaos['coherence']['vector_strength']:.2f})")
    ax_3d_2.set_xlabel(r"Epoch Cycle $t / P_0$", labelpad=5)
    ax_3d_2.set_ylabel(r"Phase $\phi$", labelpad=5)
    ax_3d_2.set_zlabel("Flux", labelpad=5)
    ax_3d_2.set_title(f"B. Random Walk Jitter: Decoherence (R = {s_chaos['coherence']['vector_strength']:.2f})")
    ax_3d_2.view_init(elev=24, azim=-120)
    ax_3d_2.legend(loc="upper left", fontsize=8)

    ax_phase = fig.add_subplot(2, 2, 3)
    for sc in scenarios:
        burst_idx = np.arange(len(sc["burst_times"]))
        ax_phase.plot(burst_idx, sc["b_phases"], marker="o", lw=1.8, color=sc["meta"]["color"],
                      label=f"{sc['meta']['short']} (R={sc['coherence']['vector_strength']:.2f})")
    ax_phase.set_xlabel("Burst Number $n$")
    ax_phase.set_ylabel(r"Orbital Phase $\phi_n$")
    ax_phase.set_ylim(-0.05, 1.05)
    ax_phase.set_title("C. Flare Phase Tracking Across Epochs")
    ax_phase.legend(loc="upper right", fontsize=8.3)

    ax_quant = fig.add_subplot(2, 2, 4)
    ax_quant.plot(df_sweep["jitter_ratio"], df_sweep["mean_vector_strength"], color=PALETTE["blue"], marker="s", lw=2.1, label="Mean Rayleigh Vector Strength $R$")
    ax_quant.plot(df_sweep["jitter_ratio"], df_sweep["r_reliable"], color=PALETTE["red"], marker="o", lw=2.1, ls="--", label=r"Lomb-Scargle Recovery $R_{\rm reliable}$")
    ax_quant.axhline(0.50, color="gray", ls=":", alpha=0.75, label="Critical Coherence ($R = 0.5$)")
    ax_quant.set_xlabel(r"Timing Jitter Level $\sigma / P_0$")
    ax_quant.set_ylabel("Metric Value [0, 1]")
    ax_quant.set_ylim(-0.05, 1.05)
    ax_quant.set_title(r"D. Mechanism: $\sigma / P_0 \rightarrow R \rightarrow R_{\rm reliable}$")
    ax_quant.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Figure 10: 3D Phase–Time–Flux Geometry & Phase Decoherence", fontsize=12, fontweight="bold", y=1.01)
    save_pub_figure(fig, OUT_FIGS / "fig10_3d_phase_coherence.png")
    print(f"  + Saved Figure 10: {OUT_FIGS / 'fig10_3d_phase_coherence.png'}")


def _render_interactive_plotly(scenarios: list) -> None:
    fig = go.Figure()
    for idx, sc in enumerate(scenarios):
        vis = (idx == 0)
        fig.add_trace(go.Scatter3d(
            x=sc["cycle_fine"], y=sc["phase_fine"], z=sc["flux_fine"],
            mode="lines", line=dict(color=sc["meta"]["color"], width=3.5),
            name=f"{sc['meta']['name']} (Trail)", visible=vis, hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter3d(
            x=sc["b_cycles"], y=sc["b_phases"], z=np.ones_like(sc["b_cycles"]),
            mode="markers+text", marker=dict(size=6, color="crimson", line=dict(color="black", width=1.5)),
            text=[f"Flare #{i+1}" for i in range(len(sc["b_cycles"]))], textposition="top center",
            name=f"{sc['meta']['name']} (R={sc['coherence']['vector_strength']:.2f})", visible=vis,
        ))
    buttons = []
    n_sc = len(scenarios)
    for idx, sc in enumerate(scenarios):
        vis_mask = [False] * (n_sc * 2)
        vis_mask[2 * idx] = True
        vis_mask[2 * idx + 1] = True
        buttons.append(dict(label=sc["meta"]["name"], method="update",
                            args=[{"visible": vis_mask}, {"title": f"3D Phase Space: {sc['meta']['name']} (R = {sc['coherence']['vector_strength']:.3f})"}]))
    fig.update_layout(
        title="Hero 3D: Phase-Time-Flux Trajectory Engine (t/P0, Phase, Flux)",
        template="plotly_white",
        scene=dict(xaxis=dict(title="Epoch Cycle (t / P0)", range=[0, 11]), yaxis=dict(title="Phase phi in [0, 1)", range=[0, 1]), zaxis=dict(title="Flux", range=[-0.2, 1.4])),
        updatemenus=[dict(type="dropdown", direction="down", x=0.01, y=0.99, showactive=True, buttons=buttons)],
        margin=dict(l=20, r=20, t=60, b=20), height=680,
    )
    fig.write_html(OUT_FIGS / "hero_phase_coherence_3d.html")
    print(f"  + Saved Hero Phase Coherence HTML: {OUT_FIGS / 'hero_phase_coherence_3d.html'}")


if __name__ == "__main__":
    res = run_phase_coherence_experiment(n_trials=50)
    print(json.dumps(res, indent=2))
