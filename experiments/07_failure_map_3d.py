#!/usr/bin/env python3
"""
experiments/07_failure_map_3d.py — 3D Failure Map & Reliability Landscape
==========================================================================

Maps ``(sigma_jitter / P0, SNR, N_bursts) -> R_reliable`` across 120 cells
(8 jitter x 5 SNR x 3 burst counts) with 35 collision-free trials/cell (4,200 runs).
Saves Figure 8, interactive Plotly HTML, and ``web/public/data/failure_map_3d.json``.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import plotly.graph_objects as go

from periodicity_bench.simulator import SimulationConfig, simulate_dataset
from periodicity_bench.period_search import run_lomb_scargle, run_peak_interval
from periodicity_bench.metrics import compute_detection_indicators
from periodicity_bench.plotting import apply_pub_style, save_pub_figure

ROOT = Path(__file__).resolve().parent.parent
OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
WEB_DATA = ROOT / "web" / "public" / "data"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)
WEB_DATA.mkdir(parents=True, exist_ok=True)

JITTER_RATIOS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
SNRS = [3.0, 5.0, 8.0, 15.0, 25.0]
BURST_COUNTS = [5, 8, 12]


def run_3d_failure_map(n_trials: int = 35) -> dict:
    apply_pub_style()
    print(f"\n[Exp 07] Computing 3D Failure Map ({len(JITTER_RATIOS)} x {len(SNRS)} x {len(BURST_COUNTS)} grid, {n_trials} trials/cell)...")

    results = []
    pbar = tqdm(total=len(JITTER_RATIOS) * len(SNRS) * len(BURST_COUNTS), desc="3D Grid Sweep")

    for nb_idx, n_b in enumerate(BURST_COUNTS):
        for snr_idx, snr in enumerate(SNRS):
            noise_sigma = 1.0 / snr
            for jr_idx, jr in enumerate(JITTER_RATIOS):
                p0 = 100.0
                jit_sigma = jr * p0
                ls_reliable_count = 0
                ls_sig_count = 0
                pk_reliable_count = 0

                for trial in range(n_trials):
                    seed = 7000000 + nb_idx * 100000 + snr_idx * 10000 + jr_idx * 500 + trial
                    cfg = SimulationConfig(
                        P0=p0,
                        n_flares=n_b,
                        duration=max(1000.0, n_b * p0 * 1.3),
                        jitter_sigma=jit_sigma,
                        jitter_model="accumulating",
                        cadence_type="ztf",
                        seasonal_gaps=True,
                        dropout_fraction=0.30,
                        photometric_noise=noise_sigma,
                        seed=seed,
                    )
                    ds = simulate_dataset(cfg)
                    t_obs, flux, flux_err = ds["t_obs"], ds["flux"], ds["flux_err"]

                    ls_res = run_lomb_scargle(t_obs, flux, flux_err, p_min=30.0, p_max=300.0)
                    ls_ind = compute_detection_indicators(fap=ls_res["fap"], p_hat=ls_res["best_period"], p_true=p0)
                    if ls_ind["d_reliable"]:
                        ls_reliable_count += 1
                    if ls_ind["d_sig"]:
                        ls_sig_count += 1

                    pk_res = run_peak_interval(t_obs, flux, prominence=float(np.std(flux) * 0.70))
                    pk_ind = compute_detection_indicators(
                        fap=0.0 if pk_res["n_peaks"] >= 3 else 1.0,
                        p_hat=pk_res["period_median"],
                        p_true=p0,
                    )
                    if pk_ind["d_reliable"]:
                        pk_reliable_count += 1

                results.append({
                    "n_bursts": n_b,
                    "snr": snr,
                    "noise_sigma": noise_sigma,
                    "jitter_ratio": jr,
                    "r_reliable_ls": ls_reliable_count / n_trials,
                    "r_sig_ls": ls_sig_count / n_trials,
                    "r_reliable_pk": pk_reliable_count / n_trials,
                })
                pbar.update(1)

    pbar.close()
    df = pd.DataFrame(results)
    df.to_csv(OUT_DATA / "failure_map_3d_data.csv", index=False)

    _render_static_3d_plot(df)
    _render_interactive_plotly_3d(df)
    _export_web_json(df, n_trials)

    sub_n8_high_snr = df[(df["n_bursts"] == 8) & (df["snr"] == 25.0)]
    r_rel_at_0 = float(sub_n8_high_snr[sub_n8_high_snr["jitter_ratio"] == 0.0]["r_reliable_ls"].iloc[0] * 100.0)
    r_rel_at_35 = float(sub_n8_high_snr[sub_n8_high_snr["jitter_ratio"] == 0.35]["r_reliable_ls"].iloc[0] * 100.0)
    r_sig_at_35 = float(sub_n8_high_snr[sub_n8_high_snr["jitter_ratio"] == 0.35]["r_sig_ls"].iloc[0] * 100.0)

    return {
        "n_trials_per_cell": n_trials,
        "total_simulations": int(len(df) * n_trials),
        "n8_snr25_r_reliable_jr0_pct": round(r_rel_at_0, 2),
        "n8_snr25_r_reliable_jr035_pct": round(r_rel_at_35, 2),
        "n8_snr25_r_sig_jr035_pct": round(r_sig_at_35, 2),
    }


def _export_web_json(df: pd.DataFrame, n_trials: int) -> None:
    surfaces = {}
    for nb in BURST_COUNTS:
        sub = df[df["n_bursts"] == nb]
        z_ls, z_pk, z_sig = [], [], []
        for s in SNRS:
            row_ls, row_pk, row_sig = [], [], []
            for jr in JITTER_RATIOS:
                m = sub[(sub["snr"] == s) & (sub["jitter_ratio"] == jr)].iloc[0]
                row_ls.append(round(float(m["r_reliable_ls"] * 100.0), 2))
                row_pk.append(round(float(m["r_reliable_pk"] * 100.0), 2))
                row_sig.append(round(float(m["r_sig_ls"] * 100.0), 2))
            z_ls.append(row_ls)
            z_pk.append(row_pk)
            z_sig.append(row_sig)
        surfaces[str(nb)] = {"r_reliable_ls": z_ls, "r_reliable_pk": z_pk, "r_sig_ls": z_sig}

    payload = {
        "jitter_ratios": JITTER_RATIOS,
        "snrs": SNRS,
        "burst_counts": BURST_COUNTS,
        "n_trials_per_cell": n_trials,
        "surfaces": surfaces,
    }
    with open(WEB_DATA / "failure_map_3d.json", "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print(f"  + Exported web JSON -> {WEB_DATA / 'failure_map_3d.json'}")


def _render_static_3d_plot(df: pd.DataFrame) -> None:
    df_slice = df[df["n_bursts"] == 8]
    J, S = np.meshgrid(JITTER_RATIOS, SNRS)
    Z_ls = np.zeros_like(J)
    for i, snr in enumerate(SNRS):
        for j, jr in enumerate(JITTER_RATIOS):
            Z_ls[i, j] = float(df_slice[(df_slice["snr"] == snr) & (df_slice["jitter_ratio"] == jr)]["r_reliable_ls"].iloc[0] * 100.0)

    fig = plt.figure(figsize=(10.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(J, S, Z_ls, cmap="viridis", edgecolor="none", alpha=0.92, rstride=1, cstride=1, antialiased=True)
    ax.set_xlabel(r"Jitter Level $\sigma / P_0$", labelpad=8)
    ax.set_ylabel("Photometric S/N", labelpad=8)
    ax.set_zlabel("Reliable Recovery Rate (%)", labelpad=8)
    ax.set_title("Figure 8: 3D Periodicity Recovery Failure Landscape (N = 8 bursts)")
    ax.set_zlim(0, 100)
    ax.view_init(elev=26, azim=-125)
    cbar = fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, pad=0.08)
    cbar.set_label(r"$R_{\rm reliable}$ (%)")
    save_pub_figure(fig, OUT_FIGS / "fig8_failure_map_3d.png")
    print(f"  + Saved Figure 8: {OUT_FIGS / 'fig8_failure_map_3d.png'}")


def _render_interactive_plotly_3d(df: pd.DataFrame) -> None:
    fig = go.Figure()
    traces_meta = []
    trace_idx = 0
    for nb in BURST_COUNTS:
        for method, col_name, m_name in [("ls", "r_reliable_ls", "Lomb-Scargle"), ("pk", "r_reliable_pk", "Peak Method")]:
            sub = df[df["n_bursts"] == nb]
            z_grid = np.zeros((len(SNRS), len(JITTER_RATIOS)))
            hover_text = []
            for i, s in enumerate(SNRS):
                row_text = []
                for j, jr in enumerate(JITTER_RATIOS):
                    match = sub[(sub["snr"] == s) & (sub["jitter_ratio"] == jr)]
                    val = float(match[col_name].iloc[0] * 100.0)
                    sig_val = float(match["r_sig_ls"].iloc[0] * 100.0)
                    z_grid[i, j] = val
                    row_text.append(
                        f"N_bursts: {nb}<br>Method: {m_name}<br>sigma/P0: {jr:.2f}<br>SNR: {s:.0f}<br>"
                        f"R_reliable: {val:.1f}%<br>R_sig: {sig_val:.1f}%"
                    )
                hover_text.append(row_text)
            fig.add_trace(go.Surface(
                x=JITTER_RATIOS, y=SNRS, z=z_grid, colorscale="Viridis",
                colorbar=dict(title="R_reliable (%)", x=1.02),
                text=hover_text, hoverinfo="text",
                name=f"{m_name} (N={nb})", visible=(nb == 8 and method == "ls"), cmin=0, cmax=100,
            ))
            traces_meta.append({"index": trace_idx, "name": f"{m_name} (N={nb})"})
            trace_idx += 1

    buttons = []
    for meta in traces_meta:
        vis = [False] * len(traces_meta)
        vis[meta["index"]] = True
        buttons.append(dict(label=meta["name"], method="update", args=[{"visible": vis}, {"title": f"3D Periodicity Reliability Surface: {meta['name']}"}]))

    fig.update_layout(
        title="Hero 3D: Periodicity Reliability Surface (sigma/P0 x SNR x N_bursts)",
        template="plotly_white",
        scene=dict(
            xaxis=dict(title="Timing Jitter sigma / P0", range=[0, 0.35]),
            yaxis=dict(title="Photometric S/N", range=[2, 26]),
            zaxis=dict(title="Reliable Recovery R_reliable (%)", range=[0, 100]),
            camera=dict(eye=dict(x=-1.6, y=-1.5, z=1.2)),
        ),
        updatemenus=[dict(type="dropdown", direction="down", x=0.01, y=0.99, showactive=True, buttons=buttons)],
        margin=dict(l=20, r=20, t=60, b=20), height=680,
    )
    fig.write_html(OUT_FIGS / "hero_reliability_surface_3d.html")
    print(f"  + Saved Hero 3D HTML: {OUT_FIGS / 'hero_reliability_surface_3d.html'}")


if __name__ == "__main__":
    res = run_3d_failure_map(n_trials=35)
    print(json.dumps(res, indent=2))
