"""
dashboard.py -- Recoiling SMBH / Repeating TDE -- Scientific Explorer
Streamlit app: clean academic style, no icons, focus on results + explanation.
Run: streamlit run app/dashboard.py
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from pathlib import Path
import sys

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from simulate import ztf_like_cadence, make_flare_times, simulate_lightcurve
from detect import lomb_scargle_detect, find_flare_peaks, peak_based_period, o_minus_c
from spectra import fake_spectrum, fake_spectrum_binary, velocity_time_series

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Recoiling SMBH -- Repeating TDE",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:ital,wght@0,400;0,600;1,400&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Source Serif 4', Georgia, serif;
    color: #1a1a2e;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #f5f5f0;
    border-right: 1px solid #ddd;
}

/* Section headers */
h1 { font-size: 1.55rem; font-weight: 600; color: #1a1a2e; border-bottom: 2px solid #1a1a2e; padding-bottom: 0.4rem; margin-bottom: 0.6rem; }
h2 { font-size: 1.15rem; font-weight: 600; color: #1a1a2e; margin-top: 1.4rem; margin-bottom: 0.3rem; }
h3 { font-size: 1.0rem; font-weight: 600; color: #444; margin-top: 1rem; margin-bottom: 0.2rem; }

/* Caption / annotation boxes */
.annotation {
    background: #f0f0eb;
    border-left: 3px solid #555;
    padding: 0.6rem 0.9rem;
    font-size: 0.88rem;
    line-height: 1.55;
    margin: 0.5rem 0 1rem 0;
    font-family: 'Source Serif 4', serif;
    color: #333;
}
.result-box {
    background: #e8f0fe;
    border-left: 3px solid #2a56c6;
    padding: 0.6rem 0.9rem;
    font-size: 0.88rem;
    margin: 0.5rem 0 1rem 0;
    color: #1a1a2e;
}
.warn-box {
    background: #fff8e1;
    border-left: 3px solid #b8860b;
    padding: 0.6rem 0.9rem;
    font-size: 0.85rem;
    margin: 0.5rem 0 0.8rem 0;
    color: #5a4000;
}

/* Metric override */
[data-testid="metric-container"] {
    background: #f9f9f7;
    border: 1px solid #ddd;
    border-radius: 4px;
    padding: 0.5rem 0.8rem;
}

/* Monospace numbers */
.mono { font-family: 'JetBrains Mono', monospace; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar -- Parameters
# ---------------------------------------------------------------------------
st.sidebar.markdown("## Simulation parameters")
st.sidebar.markdown("---")

st.sidebar.markdown("**Orbit and flares**")
T0         = st.sidebar.slider("Nominal period T0 (days)",    20,  400, 100, step=5)
jitter     = st.sidebar.slider("Jitter sigma (days)",          0,  120,   8, step=1)
drift      = st.sidebar.slider("Drift (x1e-3 per orbit)",   -10,   10,   0, step=1)
n_flares   = st.sidebar.slider("Number of flares",             3,   20,  10)
noise      = st.sidebar.slider("Photometric noise sigma",    0.01, 0.25, 0.06, step=0.01)

st.sidebar.markdown("---")
st.sidebar.markdown("**Spectral model**")
v_kick     = st.sidebar.slider("Recoil velocity v_kick (km/s)", -3000, 3000, 1500, step=50)
v_osc      = st.sidebar.slider("Oscillation amplitude (km/s)",      0, 2000,  400, step=50)
spec_phase = st.sidebar.slider("Observation phase [0-1]",         0.0,  1.0,  0.0, step=0.05)

st.sidebar.markdown("---")
st.sidebar.markdown("**Detection settings**")
p_min      = st.sidebar.slider("Period search min (days)",  5,  100,  20)
p_max      = st.sidebar.slider("Period search max (days)", 50, 1000, 500)
prominence = st.sidebar.slider("Peak prominence threshold", 0.05, 1.0, 0.25, step=0.05)

seed       = int(st.sidebar.number_input("Random seed", 0, 9999, 42, step=1))

# ---------------------------------------------------------------------------
# Generate data (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def gen(T0, jitter, drift, n_flares, noise, seed):
    dur = max(T0 * n_flares * 1.4, 1000.0)
    rc  = np.random.default_rng(seed)
    rf  = np.random.default_rng(seed + 1)
    rl  = np.random.default_rng(seed + 2)
    t   = ztf_like_cadence(duration=dur, rng=rc)
    ft  = make_flare_times(T0, n_flares, jitter, drift=drift * 1e-3, rng=rf)
    fl, fe = simulate_lightcurve(t, ft, noise_sigma=noise, rng=rl)
    return t, fl, fe, ft

t_obs, flux, flux_e, ft = gen(T0, jitter, drift, n_flares, noise, seed)

@st.cache_data(show_spinner=False)
def detect(tb, fb, pmin, pmax, prom):
    t  = np.frombuffer(tb, dtype=np.float64)
    f  = np.frombuffer(fb, dtype=np.float64)
    ls = lomb_scargle_detect(t, f, p_min=pmin, p_max=pmax, fap_method="baluev")
    pk = find_flare_peaks(t, f, prominence=prom)
    Pp, Ps = peak_based_period(pk)
    return ls, pk, Pp, Ps

ls_res, peaks, P_pk, P_std = detect(
    t_obs.tobytes(), flux.tobytes(), p_min, p_max, prominence
)

PLOT_THEME = dict(
    template="plotly_white",
    font=dict(family="Source Serif 4, Georgia, serif", size=12, color="#1a1a2e"),
    margin=dict(l=55, r=20, t=45, b=45),
    paper_bgcolor="#ffffff",
    plot_bgcolor="#fafaf8",
)

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
st.markdown("# Recoiling SMBH -- Repeating Partial TDE Simulation Framework")
st.markdown(
    '<div class="warn-box">Disclaimer: This is a simulation and pipeline-testing framework. '
    'The combined three-phenomenon scenario is a hypothesis; no confirmed observation exists. '
    'All spectral velocity parameters are model assumptions, not measurements.</div>',
    unsafe_allow_html=True,
)

tab_lc, tab_det, tab_spec, tab_mc = st.tabs([
    "1. Light Curve",
    "2. Period Detection",
    "3. Spectral Model",
    "4. Monte Carlo Results",
])

# ============================================================
# Tab 1 -- Light Curve
# ============================================================
with tab_lc:
    st.markdown("## Synthetic light curve (ZTF-like cadence)")
    st.markdown(
        '<div class="annotation">'
        'Each flare represents one close periapsis passage of the stellar remnant around '
        'the recoiling black hole. Flare times are drawn from a nominal period T0 perturbed '
        'by Gaussian jitter (orbital chaos) and a secular drift (energy dissipation). '
        'Red dashed lines mark the true flare times; the ZTF-like cadence has a seasonal '
        'gap every ~365 d and ~30% random dropout.'
        '</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Observations (N)", len(t_obs))
    col2.metric("Flares injected", len(ft))
    col3.metric("Duration (days)", f"{t_obs[-1]:.0f}")

    fig_lc = go.Figure()
    fig_lc.add_trace(go.Scatter(
        x=t_obs, y=flux,
        error_y=dict(array=flux_e, visible=True, thickness=0.8, width=0, color="#aaa"),
        mode="markers",
        marker=dict(size=3.5, color="#1a1a2e", opacity=0.65),
        name="Simulated photometry",
    ))
    for i, tf in enumerate(ft):
        fig_lc.add_vline(
            x=tf, line_dash="dash", line_color="#b22222", line_width=0.9,
            annotation_text=f"F{i+1}" if i < 3 else "",
            annotation_font_size=9, annotation_font_color="#b22222",
        )
    for pk in peaks:
        fig_lc.add_vline(x=pk, line_dash="dot", line_color="#2a56c6", line_width=1.2)

    fig_lc.update_layout(
        **PLOT_THEME, height=340,
        xaxis_title="Time (days)",
        yaxis_title="Flux (arbitrary units)",
        title=f"T0 = {T0} d  |  sigma_jitter = {jitter} d  |  noise = {noise:.2f}",
        showlegend=False,
    )
    st.plotly_chart(fig_lc, width="stretch")
    st.caption("Red dashed = injected flare times. Blue dotted = detected peaks. Seasonal gaps visible as empty stretches.")

    if jitter / T0 > 0.25:
        st.markdown(
            '<div class="warn-box">Jitter/T0 > 0.25 -- this is the regime where standard '
            'period-finding methods are expected to degrade (see Tab 2 and Tab 4).</div>',
            unsafe_allow_html=True,
        )

# ============================================================
# Tab 2 -- Period Detection
# ============================================================
with tab_det:
    st.markdown("## Period detection: Lomb-Scargle vs peak-interval method")
    st.markdown(
        '<div class="annotation">'
        'Two detection strategies are compared. (1) Lomb-Scargle periodogram: '
        'suitable for unevenly sampled data; evaluated via False Alarm Probability (FAP). '
        '(2) Peak-interval method: identifies individual flare peaks, then estimates the period '
        'from median inter-peak spacing. The O-C (Observed minus Calculated) diagram shows '
        'how the residuals from a fixed-period model evolve with time.'
        '</div>',
        unsafe_allow_html=True,
    )

    col_a, col_b, col_c, col_d = st.columns(4)
    fap = ls_res["fap"]
    detected = ls_res["detected"]
    ls_err = abs(ls_res["best_period"] - T0) / T0 * 100

    col_a.metric("LS best period (d)", f"{ls_res['best_period']:.1f}")
    col_b.metric("LS period error", f"{ls_err:.1f}%")
    col_c.metric("False alarm prob.", f"{fap:.2e}")
    col_d.metric("LS detected?", "Yes" if detected else "No")

    st.markdown(
        f'<div class="result-box">'
        f'Peak method: {len(peaks)} flares found. '
        f'Estimated period = {P_pk:.1f} +/- {P_std:.1f} d '
        f'(error = {abs(P_pk - T0)/T0*100:.1f}% from true T0 = {T0} d).'
        f'</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)

    # Periodogram
    with c1:
        st.markdown("### Lomb-Scargle periodogram")
        fig_ls = go.Figure()
        fig_ls.add_trace(go.Scatter(
            x=1/ls_res["freq"], y=ls_res["power"],
            mode="lines", line=dict(color="#1a1a2e", width=1.0), name="LS power"
        ))
        fig_ls.add_vline(x=T0, line_dash="dash", line_color="#b22222", line_width=1.5,
                         annotation_text=f"True T0={T0}d", annotation_font_size=9)
        fig_ls.add_vline(x=ls_res["best_period"], line_dash="dot", line_color="#2a56c6", line_width=1.2,
                         annotation_text=f"LS={ls_res['best_period']:.0f}d",
                         annotation_font_size=9, annotation_position="top left")
        fig_ls.update_layout(
            **PLOT_THEME, height=300,
            xaxis_title="Period (days)", yaxis_title="LS power",
            xaxis_type="log",
            title=f"FAP = {fap:.2e}  |  Detected = {detected}",
        )
        st.plotly_chart(fig_ls, width="stretch")
        st.caption(
            "Red dashed = true period. Blue dotted = LS peak. "
            "FAP < 0.01 is the detection threshold. "
            "When jitter is large, the LS peak broadens and may shift."
        )

    # O-C diagram
    with c2:
        st.markdown("### O-C diagram (Observed minus Calculated)")
        if len(peaks) >= 3 and not np.isnan(P_pk):
            ep, omc = o_minus_c(peaks, P_pk)
            rms_omc = float(np.sqrt(np.mean(omc**2)))

            fig_oc = go.Figure()
            fig_oc.add_trace(go.Scatter(
                x=ep, y=omc, mode="lines+markers",
                marker=dict(size=7, color="#1a1a2e", symbol="circle"),
                line=dict(color="#1a1a2e", width=1.2),
                name="O-C",
            ))
            if len(ep) >= 3:
                poly = np.polyfit(ep, omc, 2)
                ep_fit = np.linspace(ep.min(), ep.max(), 100)
                fig_oc.add_trace(go.Scatter(
                    x=ep_fit, y=np.polyval(poly, ep_fit),
                    mode="lines", line=dict(color="#888", dash="dot", width=1.2),
                    name=f"Quadratic fit (drift ~{poly[0]:.2f} d/orbit^2)",
                ))
            fig_oc.add_hline(y=0, line_dash="dash", line_color="#aaa", line_width=0.8)
            fig_oc.update_layout(
                **PLOT_THEME, height=300,
                xaxis_title="Epoch (orbit number)",
                yaxis_title="O-C (days)",
                title=f"O-C RMS = {rms_omc:.2f} d  |  sigma/T0 = {jitter/T0:.2f}",
                showlegend=False,
            )
            st.plotly_chart(fig_oc, width="stretch")
            st.caption(
                "Flat O-C = stable period. Parabolic = secular drift. "
                "Scattered = chaotic orbit (signature of this scenario). "
                "RMS O-C quantifies how much each flare deviates from a fixed-period prediction."
            )
        else:
            st.info("Fewer than 3 peaks detected. Lower the prominence threshold or increase flare count.")

# ============================================================
# Tab 3 -- Spectral Model
# ============================================================
with tab_spec:
    st.markdown("## Spectral model: recoiling BH vs binary SMBH")
    st.markdown(
        '<div class="annotation">'
        'A recoiling black hole produces a broad emission line (BLR) that is '
        'systematically offset from the host galaxy systemic velocity by v_kick, '
        'with a superimposed oscillation of amplitude v_osc at the orbital period. '
        'This can mimic a binary SMBH, which shows two symmetric BLR components '
        'oscillating about zero velocity. The key diagnostic: '
        'the recoil model has a non-zero mean velocity, while a symmetric binary does not.'
        '</div>',
        unsafe_allow_html=True,
    )

    vel = np.linspace(-6000, 6000, 600)
    f_recoil = fake_spectrum(vel, v_kick=v_kick, v_osc=v_osc, phase=spec_phase,
                             noise=0.012, rng=np.random.default_rng(7))
    f_binary = fake_spectrum_binary(vel, v_sep=abs(v_kick) * 1.3 + 500, phase=spec_phase,
                                    noise=0.012, rng=np.random.default_rng(8))

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### Ha line profile (simulated)")
        fig_sp = go.Figure()
        fig_sp.add_trace(go.Scatter(
            x=vel, y=f_recoil, mode="lines",
            line=dict(color="#1a1a2e", width=1.5), name="Recoiling BH"
        ))
        fig_sp.add_trace(go.Scatter(
            x=vel, y=f_binary, mode="lines",
            line=dict(color="#888", width=1.2, dash="dash"), name="Binary SMBH (comparison)"
        ))
        fig_sp.add_vline(x=0, line_dash="dot", line_color="#aaa", line_width=0.8,
                         annotation_text="Host galaxy v_sys", annotation_font_size=9)
        fig_sp.add_vline(x=v_kick, line_dash="dash", line_color="#b22222", line_width=1.0,
                         annotation_text=f"v_kick={v_kick} km/s", annotation_font_size=9)
        fig_sp.update_layout(
            **PLOT_THEME, height=320,
            xaxis_title="Velocity (km/s)",
            yaxis_title="Flux (arbitrary)",
            title=f"Phase={spec_phase:.2f}  |  v_kick={v_kick} km/s  |  v_osc={v_osc} km/s",
            legend=dict(x=0.01, y=0.99, font_size=10),
        )
        st.plotly_chart(fig_sp, width="stretch")
        st.caption(
            "Solid = recoil model. Dashed = binary SMBH comparison. "
            "The recoil broad component is offset from zero; binary components are symmetric about zero."
        )

    with c2:
        st.markdown("### Broad-line velocity vs. orbital phase")
        phases_arr = np.linspace(0, 1, 60)
        v_recoil_series = velocity_time_series(phases_arr, v_kick=v_kick, v_osc=v_osc,
                                               noise_vel=30, rng=np.random.default_rng(9))
        v_binary_series = (abs(v_kick) * 0.65) * np.sin(2 * np.pi * phases_arr)

        fig_vt = go.Figure()
        fig_vt.add_trace(go.Scatter(
            x=phases_arr, y=v_recoil_series, mode="lines+markers",
            marker=dict(size=4, color="#1a1a2e"),
            line=dict(color="#1a1a2e", width=1.4), name="Recoil model"
        ))
        fig_vt.add_trace(go.Scatter(
            x=phases_arr, y=v_binary_series, mode="lines",
            line=dict(color="#888", width=1.2, dash="dash"), name="Symmetric binary"
        ))
        fig_vt.add_hline(y=0, line_dash="dot", line_color="#aaa", line_width=0.8)
        fig_vt.add_hline(y=v_kick, line_dash="dash", line_color="#b22222", line_width=0.8,
                         annotation_text=f"Mean offset {v_kick} km/s", annotation_font_size=9)
        fig_vt.update_layout(
            **PLOT_THEME, height=320,
            xaxis_title="Orbital phase",
            yaxis_title="Broad-line centroid velocity (km/s)",
            title="Velocity diagnostic: recoil oscillates around v_kick (non-zero mean)",
            legend=dict(x=0.01, y=0.99, font_size=10),
        )
        st.plotly_chart(fig_vt, width="stretch")
        st.caption(
            "Recoil (solid): oscillates about v_kick -- non-zero mean. "
            "Symmetric binary (dashed): oscillates about 0. "
            "If observed mean velocity >> 0, the recoil interpretation is favored."
        )

    mean_v = float(np.mean(v_recoil_series))
    st.markdown(
        f'<div class="result-box">'
        f'Simulated mean broad-line velocity = {mean_v:.0f} km/s. '
        f'Detection threshold assumed = 200 km/s. '
        f'{"Recoil model distinguishable from symmetric binary." if abs(mean_v) > 200 else "Mean velocity too low -- ambiguous with symmetric binary."}'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="warn-box">'
        'Caveat: v_osc = ' + str(v_osc) + ' km/s is a free model parameter, not an observed value. '
        'Real confirmation requires multi-epoch spectroscopy over at least one full orbital period.'
        '</div>',
        unsafe_allow_html=True,
    )

# ============================================================
# Tab 4 -- Monte Carlo Results
# ============================================================
with tab_mc:
    st.markdown("## Monte Carlo detection experiment (RQ1)")
    st.markdown(
        '<div class="annotation">'
        'Research question: at what jitter level (sigma_jitter / T0) does standard '
        'period-finding lose sensitivity? '
        'Setup: 200 realizations per jitter level, ZTF-like cadence, n_flares and noise '
        'as configured in the run. '
        'Two methods compared: Lomb-Scargle (FAP threshold 0.01) and the peak-interval method '
        '(detection = estimated period within 30% of true T0). '
        'Run <code>python src/experiments.py</code> to regenerate.'
        '</div>',
        unsafe_allow_html=True,
    )

    mc_path = ROOT / "data" / "processed" / "mc_results.csv"
    if mc_path.exists():
        df = pd.read_csv(mc_path)
        summary = df.groupby("jitter_ratio")[["ls_detected", "peak_detected"]].mean().reset_index()

        fig_mc = go.Figure()
        fig_mc.add_trace(go.Scatter(
            x=summary["jitter_ratio"],
            y=summary["ls_detected"] * 100,
            mode="lines+markers",
            name="Lomb-Scargle  (FAP < 0.01)",
            line=dict(color="#1a1a2e", width=2),
            marker=dict(size=6, color="#1a1a2e"),
        ))
        fig_mc.add_trace(go.Scatter(
            x=summary["jitter_ratio"],
            y=summary["peak_detected"] * 100,
            mode="lines+markers",
            name="Peak-interval method  (error < 30%)",
            line=dict(color="#555", width=1.8, dash="dash"),
            marker=dict(size=6, color="#555", symbol="square"),
        ))
        fig_mc.add_hline(y=50, line_dash="dot", line_color="#aaa", line_width=1.0,
                         annotation_text="50% detection rate", annotation_font_size=9)

        fig_mc.update_layout(
            **PLOT_THEME, height=400,
            xaxis_title="sigma_jitter / T0   (relative orbital chaos)",
            yaxis_title="Detection rate (%)",
            yaxis_range=[0, 105],
            title="Detection rate vs. orbital chaos level",
            legend=dict(x=0.55, y=0.98, font_size=11,
                        bgcolor="rgba(255,255,255,0.8)",
                        bordercolor="#ccc", borderwidth=1),
        )
        st.plotly_chart(fig_mc, width="stretch")

        # Find crossover points
        ls_fail = summary.loc[summary["ls_detected"] < 0.5, "jitter_ratio"]
        pk_fail = summary.loc[summary["peak_detected"] < 0.5, "jitter_ratio"]
        ls_cross = f"{ls_fail.min():.3f}" if not ls_fail.empty else "> {:.3f} (not reached)".format(summary["jitter_ratio"].max())
        pk_cross = f"{pk_fail.min():.3f}" if not pk_fail.empty else "> {:.3f} (not reached)".format(summary["jitter_ratio"].max())

        st.markdown(
            f'<div class="result-box">'
            f'Lomb-Scargle drops below 50% detection at sigma/T0 = {ls_cross}. '
            f'Peak-interval method drops below 50% at sigma/T0 = {pk_cross}. '
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("### Summary table")
        disp = summary.copy()
        disp.columns = ["sigma / T0", "LS detection rate", "Peak detection rate"]
        disp["LS detection rate"] = (disp["LS detection rate"] * 100).map("{:.1f}%".format)
        disp["Peak detection rate"] = (disp["Peak detection rate"] * 100).map("{:.1f}%".format)
        st.dataframe(disp.set_index("sigma / T0"), width="stretch")

        st.caption(
            "Table shows mean detection rate over 200 Monte Carlo realizations per row. "
            "Detection criterion -- LS: FAP < 0.01. "
            "Peak method: estimated period within 30% of true T0."
        )
    else:
        st.info(
            "No Monte Carlo results found. Run the following command to generate them:\n\n"
            "```\n.venv/bin/python src/experiments.py\n```\n\n"
            "This takes approximately 10 minutes and saves mc_results.csv "
            "to data/processed/."
        )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    '<p style="font-size:0.8rem; color:#888; font-family:monospace;">'
    'Recoiling SMBH / Repeating TDE Framework -- NASA Space Apps 2026 -- '
    'Simulation and pipeline-testing tool only. Not a confirmed detection.'
    '</p>',
    unsafe_allow_html=True,
)
