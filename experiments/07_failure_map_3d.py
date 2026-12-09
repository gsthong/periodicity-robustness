#!/usr/bin/env python3
"""
experiments/07_failure_map_3d.py – 3D Failure Map & Reliability Landscape
==========================================================================
The Signature / Hero 3D Visualization of the Repository:
  Maps the complete 3D parameter space:
    (sigma_jitter / P0,  SNR,  N_bursts)  -->  R_reliable

Reveals the exact boundaries where astronomical periodicity detection breaks down:
  - High SNR cannot rescue periods when timing jitter exceeds sigma/P0 ~ 0.20.
  - Low burst counts (N=5) collapse rapidly under modest jitter.
  - Generates both an interactive 3D HTML (Plotly) and publication PNG (Matplotlib).
"""

import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from tqdm import tqdm
import plotly.graph_objects as go

from simulator import SimulationConfig, simulate_dataset
from period_search import run_lomb_scargle, run_peak_interval
from metrics import compute_detection_indicators

OUT_DATA = ROOT / "data" / "processed"
OUT_FIGS = ROOT / "figures"
OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)

JITTER_RATIOS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
SNRS = [3.0, 5.0, 8.0, 15.0, 25.0]
BURST_COUNTS = [5, 8, 12]


def run_3d_failure_map(n_trials: int = 25) -> pd.DataFrame:
    print(f"\n[Exp 07] Computing 3D Failure Map ({len(JITTER_RATIOS)} x {len(SNRS)} x {len(BURST_COUNTS)} grid, {n_trials} trials/cell)...")

    results = []
    total_cells = len(JITTER_RATIOS) * len(SNRS) * len(BURST_COUNTS)
    pbar = tqdm(total=total_cells, desc="3D Grid Sweep")

    for n_b in BURST_COUNTS:
        for snr in SNRS:
            noise_sigma = 1.0 / snr  # peak_amplitude = 1.0 -> SNR = 1.0 / noise_sigma
            for jr in JITTER_RATIOS:
                p0 = 100.0
                jit_sigma = jr * p0

                ls_reliable_count = 0
                ls_sig_count = 0
                pk_reliable_count = 0

                for trial in range(n_trials):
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
                        seed=int(n_b * 10000 + snr * 100 + jr * 1000 + trial),
                    )
                    ds = simulate_dataset(cfg)
                    t_obs, flux, flux_err = ds["t_obs"], ds["flux"], ds["flux_err"]

                    # LS
                    ls_res = run_lomb_scargle(t_obs, flux, flux_err, p_min=30.0, p_max=300.0)
                    ls_ind = compute_detection_indicators(
                        fap=ls_res["fap"],
                        p_hat=ls_res["best_period"],
                        p_true=p0,
                        fap_threshold=0.01,
                        epsilon=0.15,
                    )
                    if ls_ind["d_reliable"]:
                        ls_reliable_count += 1
                    if ls_ind["d_sig"]:
                        ls_sig_count += 1

                    # Peak
                    pk_res = run_peak_interval(t_obs, flux, prominence=float(np.std(flux) * 0.70))
                    pk_p = pk_res["period_median"]
                    pk_ind = compute_detection_indicators(
                        fap=0.0 if pk_res["n_peaks"] >= 3 else 1.0,
                        p_hat=pk_p,
                        p_true=p0,
                        fap_threshold=0.01,
                        epsilon=0.15,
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
    out_csv = OUT_DATA / "failure_map_3d_data.csv"
    df.to_csv(out_csv, index=False)
    print(f"  + Saved 3D data grid -> {out_csv}")

    render_static_3d_plot(df)
    render_interactive_plotly_3d(df)
    return df


def render_static_3d_plot(df: pd.DataFrame) -> None:
    """Renders Matplotlib publication 3D surface for N_bursts = 8."""
    df_slice = df[df["n_bursts"] == 8]

    # Create meshgrid
    j_vals = sorted(df_slice["jitter_ratio"].unique())
    snr_vals = sorted(df_slice["snr"].unique())
    J, S = np.meshgrid(j_vals, snr_vals)

    Z_ls = np.zeros_like(J)
    for i, snr in enumerate(snr_vals):
        for j, jr in enumerate(j_vals):
            match = df_slice[(df_slice["snr"] == snr) & (df_slice["jitter_ratio"] == jr)]
            Z_ls[i, j] = match["r_reliable_ls"].values[0] * 100

    fig = plt.figure(figsize=(10.5, 6.5), dpi=200)
    ax = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(J, S, Z_ls, cmap="viridis", edgecolor="none", alpha=0.92,
                           rstride=1, cstride=1, antialiased=True)

    ax.set_xlabel(r"Jitter Level $\sigma / P_0$", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Photometric S/N", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_zlabel("Reliable Recovery Rate (%)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_title("Figure 8: 3D Periodicity Recovery Failure Landscape\n(Lomb-Scargle Recovery as a function of Timing Jitter and Signal-to-Noise, N=8 bursts)",
                 fontsize=11.5, pad=12)

    ax.set_zlim(0, 100)
    ax.view_init(elev=26, azim=-125)

    cbar = fig.colorbar(surf, ax=ax, shrink=0.55, aspect=12, pad=0.08)
    cbar.set_label(r"$R_{\rm reliable}$ (%)", fontsize=10, fontweight="bold")

    plt.tight_layout()
    fig8_path = OUT_FIGS / "fig8_failure_map_3d.png"
    plt.savefig(fig8_path)
    print(f"  + Saved Figure 8 (PNG): {fig8_path}")
    plt.close()


def render_interactive_plotly_3d(df: pd.DataFrame) -> None:
    """
    Renders standalone interactive Plotly 3D HTML with dropdown controls
    to switch between burst counts (N=5, 8, 12) and methods (LS vs Peak).
    """
    j_vals = sorted(df["jitter_ratio"].unique())
    snr_vals = sorted(df["snr"].unique())

    fig = go.Figure()

    # Pre-generate surfaces for all (N_bursts, method) combinations
    traces_meta = []
    trace_idx = 0

    for nb in BURST_COUNTS:
        for method, col_name, m_name in [("ls", "r_reliable_ls", "Lomb-Scargle"), ("pk", "r_reliable_pk", "Peak Method")]:
            sub = df[df["n_bursts"] == nb]
            z_grid = np.zeros((len(snr_vals), len(j_vals)))
            hover_text = []

            for i, s in enumerate(snr_vals):
                row_text = []
                for j, jr in enumerate(j_vals):
                    match = sub[(sub["snr"] == s) & (sub["jitter_ratio"] == jr)]
                    val = float(match[col_name].values[0] * 100)
                    sig_val = float(match["r_sig_ls"].values[0] * 100) if "r_sig_ls" in match else val
                    z_grid[i, j] = val
                    row_text.append(
                        f"N_bursts: {nb}<br>Method: {m_name}<br>sigma/P0: {jr:.3f}<br>SNR: {s:.0f}<br>"
                        f"Reliable Rate: {val:.1f}%<br>Significance Rate: {sig_val:.1f}%"
                    )
                hover_text.append(row_text)

            is_visible = (nb == 8 and method == "ls")
            fig.add_trace(go.Surface(
                x=j_vals,
                y=snr_vals,
                z=z_grid,
                colorscale="Viridis",
                colorbar=dict(title="R_reliable (%)", x=1.02),
                text=hover_text,
                hoverinfo="text",
                name=f"{m_name} (N={nb})",
                visible=is_visible,
                cmin=0, cmax=100,
            ))

            traces_meta.append({"nb": nb, "method": method, "index": trace_idx, "name": f"{m_name} (N={nb})"})
            trace_idx += 1

    # Dropdown menu buttons
    buttons = []
    for meta in traces_meta:
        vis = [False] * len(traces_meta)
        vis[meta["index"]] = True
        buttons.append(dict(
            label=meta["name"],
            method="update",
            args=[
                {"visible": vis},
                {"title": f"3D Periodicity Reliability Surface: {meta['name']}"}
            ]
        ))

    fig.update_layout(
        title="Hero 3D: Periodicity Reliability Surface (sigma/P0 x SNR x N_bursts)",
        template="plotly_white",
        font=dict(family="Georgia, serif", size=12),
        scene=dict(
            xaxis=dict(title="Timing Jitter sigma / P0", range=[0, 0.35]),
            yaxis=dict(title="Photometric S/N", range=[2, 26]),
            zaxis=dict(title="Reliable Recovery R_reliable (%)", range=[0, 100]),
            camera=dict(eye=dict(x=-1.6, y=-1.5, z=1.2)),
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

    out_html = OUT_FIGS / "hero_reliability_surface_3d.html"
    fig.write_html(out_html)
    print(f"  + Saved Hero Interactive 3D (HTML) -> {out_html}")


if __name__ == "__main__":
    run_3d_failure_map(n_trials=25)
