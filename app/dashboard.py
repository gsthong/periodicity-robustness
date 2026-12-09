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

from periodicity_bench.cadence import ztf_cadence, window_function, predict_aliases as _predict_aliases_list
from periodicity_bench.simulator import generate_burst_times, flare_lightcurve_profile
from periodicity_bench.period_search import run_lomb_scargle, run_peak_interval
from periodicity_bench.rebound_orbit import simulate_rebound_precession, compute_orbit_parameters
from periodicity_bench.gp_period import fit_gp_period, gp_period_scan
from periodicity_bench.spectra import fake_spectrum, fake_spectrum_binary, velocity_time_series


def o_minus_c(peak_times: np.ndarray, period: float):
    if len(peak_times) < 2 or not np.isfinite(period) or period <= 0:
        return np.array([]), np.array([])
    epochs = np.round((peak_times - peak_times[0]) / period)
    calc = peak_times[0] + epochs * period
    return epochs, peak_times - calc


def predict_aliases(t_obs: np.ndarray, true_period: float, f_min: float = 1e-4, f_max: float = 0.035, n_freqs: int = 3500):
    freqs, p_win = window_function(t_obs, f_min=f_min, f_max=f_max, n_freqs=n_freqs)
    f0 = 1.0 / true_period
    f_yr = 1.0 / 365.25
    raw_aliases = _predict_aliases_list(true_period, f_window=f_yr, max_order=2)
    aliases = [
        {
            "formula": a["label"],
            "m": a["order"],
            "sign": "-" if "-" in a["label"] else "+",
            "freq_alias": a["freq"],
            "period_alias": a["period_days"],
            "error_fraction": abs(a["relative_error_pct"]) / 100.0,
        }
        for a in raw_aliases
    ]
    return {"freqs": freqs, "window_power": p_win, "f_true": f0, "f_yr": f_yr, "aliases": aliases}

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
    t   = ztf_cadence(duration=dur, rng=rc)
    ft  = generate_burst_times(T0, n_flares, jitter_sigma=jitter, period_drift=drift * 1e-3, rng=rf)
    amps = np.exp(rl.normal(0.0, 0.15, len(ft)))
    fl = flare_lightcurve_profile(t, ft, amplitudes=amps) + rl.normal(0.0, noise, len(t))
    fe = np.full_like(t, noise)
    return t, fl, fe, ft

t_obs, flux, flux_e, ft = gen(T0, jitter, drift, n_flares, noise, seed)

@st.cache_data(show_spinner=False)
def detect(tb, fb, pmin, pmax, prom):
    t  = np.frombuffer(tb, dtype=np.float64)
    f  = np.frombuffer(fb, dtype=np.float64)
    ls = run_lomb_scargle(t, f, p_min=pmin, p_max=pmax, fap_method="baluev")
    pk_res = run_peak_interval(t, f, prominence=prom)
    pk = pk_res["peak_times"]
    Pp, Ps = pk_res["period_median"], pk_res["period_std"]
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

tab_lc, tab_det, tab_alias, tab_1pn, tab_gp, tab_spec, tab_mc, tab_real, tab_rq3, tab_hero_3d = st.tabs([
    "1. Light Curve",
    "2. Period Detection",
    "3. Window & Aliasing",
    "4. 1PN Relativistic Orbit",
    "5. Gaussian Process (AI)",
    "6. Spectral Model",
    "7. Monte Carlo (RQ1)",
    "8. Real Data (ASASSN-14ko)",
    "9. Pipeline Bias (RQ3)",
    "10. Hero 3D Failure Map & Phase Space",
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
# Tab 3 -- Window Function & Aliasing
# ============================================================
with tab_alias:
    st.markdown("## Window Function & Aliasing Analysis (Convolution Theorem)")
    st.markdown(
        '<div class="annotation">'
        'When observing transients with ground-based optical surveys (like ZTF or Rubin LSST), '
        'the true celestial power spectrum P_true(f) is convolved with the spectral window function: '
        '<b>P_obs(f) = P_true(f) * |W(f)|²</b>. '
        'Because telescopes cannot observe during daytime or when the target is behind the Sun, '
        '|W(f)|² exhibits strong peaks at f_yr = 1 / 365.25 d⁻¹ (~0.002738 d⁻¹), generating prominent '
        'false alias periods at f_alias = |f0 ± m * f_yr| that severely fool standard Lomb-Scargle periodograms.'
        '</div>',
        unsafe_allow_html=True,
    )

    alias_data = predict_aliases(t_obs, true_period=T0, f_min=1e-4, f_max=0.035, n_freqs=3500)
    freqs_w = alias_data["freqs"]
    p_win = alias_data["window_power"]
    f0 = alias_data["f_true"]
    f_yr = alias_data["f_yr"]

    col_w1, col_w2, col_w3 = st.columns(3)
    col_w1.metric("True frequency f₀", f"{f0:.5f} d⁻¹", f"T₀ = {T0:.1f} d")
    col_w2.metric("Solar alias 1 (f₀ - f_yr)", f"{abs(f0 - f_yr):.5f} d⁻¹", f"P = {1/abs(f0 - f_yr):.1f} d (+{abs(1/abs(f0-f_yr)-T0)/T0*100:.1f}%)")
    col_w3.metric("Solar alias 2 (f₀ + f_yr)", f"{f0 + f_yr:.5f} d⁻¹", f"P = {1/(f0 + f_yr):.1f} d (-{abs(1/(f0+f_yr)-T0)/T0*100:.1f}%)")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Window function power spectrum |W(f)|²")
        fig_w = go.Figure()
        fig_w.add_trace(go.Scatter(
            x=freqs_w, y=p_win, mode="lines",
            line=dict(color="#37474F", width=1.5), name="|W(f)|²"
        ))
        fig_w.add_vline(x=f_yr, line_dash="dash", line_color="#D32F2F", line_width=1.5,
                        annotation_text=f"1 yr ({f_yr:.4f} d⁻¹)", annotation_font_size=9)
        fig_w.add_vline(x=2*f_yr, line_dash="dot", line_color="#FF8F00", line_width=1.2,
                        annotation_text=f"2 yr ({2*f_yr:.4f} d⁻¹)", annotation_font_size=9)
        fig_w.update_layout(
            **PLOT_THEME, height=330,
            xaxis_title="Frequency f (1/day)", yaxis_title="Window power |W(f)|²",
            xaxis_range=[0, 0.02],
            title="Sampling Window Power Spectrum (ZTF Cadence)",
        )
        st.plotly_chart(fig_w, width="stretch")

    with c2:
        st.markdown("### Observed Lomb-Scargle vs. Predicted Aliases")
        fig_al = go.Figure()
        fig_al.add_trace(go.Scatter(
            x=ls_res["freq"], y=ls_res["power"], mode="lines",
            line=dict(color="#1565C0", width=1.2), name="Observed LS power"
        ))
        fig_al.add_vline(x=f0, line_color="#2E7D32", line_width=2.0,
                         annotation_text=f"True f₀={f0:.4f}", annotation_font_size=9)
        fig_al.add_vline(x=abs(f0 - f_yr), line_dash="dash", line_color="#D32F2F", line_width=1.4,
                         annotation_text="Alias: f₀ - f_yr", annotation_font_size=9)
        fig_al.add_vline(x=f0 + f_yr, line_dash="dot", line_color="#E65100", line_width=1.4,
                         annotation_text="Alias: f₀ + f_yr", annotation_font_size=9)
        fig_al.update_layout(
            **PLOT_THEME, height=330,
            xaxis_title="Frequency f (1/day)", yaxis_title="Lomb-Scargle Power",
            xaxis_range=[0, 0.02],
            title=f"Lomb-Scargle Spectrum with Aliasing Flags (T₀={T0:.0f}d)",
        )
        st.plotly_chart(fig_al, width="stretch")

    st.markdown("### Analytical Alias Predictions Table")
    df_alias_tbl = pd.DataFrame(alias_data["aliases"])
    df_alias_tbl["freq_alias"] = df_alias_tbl["freq_alias"].map("{:.5f} d⁻¹".format)
    df_alias_tbl["period_alias"] = df_alias_tbl["period_alias"].map("{:.1f} days".format)
    df_alias_tbl["error_fraction"] = (df_alias_tbl["error_fraction"] * 100).map("{:.1f}%".format)
    df_alias_tbl.columns = ["Alias Formula", "Harmonic m", "Sign", "Alias Frequency", "Apparent Period", "Deviation from T₀"]
    st.dataframe(df_alias_tbl[["Alias Formula", "Alias Frequency", "Apparent Period", "Deviation from T₀"]], use_container_width=True)

# ============================================================
# Tab 4 -- Relativistic 1PN Orbit (REBOUNDx)
# ============================================================
with tab_1pn:
    st.markdown("## Relativistic 1PN Orbit & Stream Self-Intersection (REBOUNDx)")
    st.markdown(
        '<div class="annotation">'
        'Trụ cột 1: Thay thế Gaussian jitter nhân tạo bằng <b>Cơ học tương đối tính thực tế</b>. '
        'Ngôi sao chuyển động quanh hố đen khối lượng M_BH ~ 10⁶ - 10⁷ M☉ với cận điểm q ≈ r_t. '
        'Lực tương đối tính Post-Newtonian 1PN gây ra tuế sai cận điểm: '
        'Δω = 6πGM / (c² a (1 - e²)). '
        'Dòng khí bóc ra tại cận điểm tự giao nhau tại r_si = (1 + e) r_p / (1 - e cos(Δω/2)), '
        'sinh ra bùng sáng quang học tự nhiên có độ trễ hình học và chu kỳ co ngắn dP/dt < 0 do tiêu tán năng lượng quỹ đạo.'
        '</div>',
        unsafe_allow_html=True,
    )

    c_p1, c_p2, c_p3 = st.columns(3)
    m_bh_exp = c_p1.selectbox("Black Hole Mass M_BH (M☉)", [1e6, 3e6, 5e6, 1e7], index=0, format_func=lambda x: f"{x:.1e} M☉")
    beta_sim = c_p2.slider("Penetration factor β = r_t / r_p", 0.70, 1.20, 0.90, step=0.05)
    e_loss = c_p3.slider("Orbital energy loss per flare ΔE/E (%)", 0.0, 1.0, 0.2, step=0.05) / 100.0

    if st.button("Chạy mô phỏng tích phân REBOUND 1PN (IAS15)", key="btn_run_1pn"):
        with st.spinner("Đang tích phân quỹ đạo tương đối tính bằng REBOUNDx IAS15..."):
            sim_1pn = simulate_rebound_precession(
                M_bh_msun=m_bh_exp,
                P_days=float(T0),
                n_orbits=8,
                beta=beta_sim,
                energy_loss_fraction=e_loss,
            )
            st.session_state["sim_1pn"] = sim_1pn

    if "sim_1pn" in st.session_state:
        sim_res = st.session_state["sim_1pn"]
        p_info = sim_res["params"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tidal Radius r_t", f"{p_info['r_t_au']:.3f} AU")
        m2.metric("Pericenter r_p", f"{p_info['r_p_au']:.3f} AU", f"β = {beta_sim:.2f}")
        m3.metric("1PN Precession Δω", f"{p_info['dphi_deg']:.2f}° / orbit")
        m4.metric("Stream collision r_si", f"{p_info['r_si_au']:.2f} AU", f"{p_info['r_si_au']/p_info['r_t_au']:.1f} r_t")

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.markdown("### 2D Relativistic Rosette Orbit")
            fig_orb = go.Figure()
            fig_orb.add_trace(go.Scatter(
                x=sim_res["x_history_au"], y=sim_res["y_history_au"],
                mode="lines", line=dict(color="#1976D2", width=1.5), name="1PN Stellar Orbit"
            ))
            fig_orb.add_trace(go.Scatter(
                x=[0], y=[0], mode="markers",
                marker=dict(size=12, color="#000000"), name="SMBH"
            ))
            fig_orb.update_layout(
                **PLOT_THEME, height=380,
                xaxis_title="X (AU)", yaxis_title="Y (AU)",
                title="Relativistic Rosette Precession around SMBH",
            )
            fig_orb.update_yaxes(scaleanchor="x", scaleratio=1)
            st.plotly_chart(fig_orb, width="stretch")

        with col_g2:
            st.markdown("### Physical Flare Arrival Intervals & Decay (dP/dt)")
            fl_times = sim_res["flare_times_days"]
            diff_fl = np.diff(fl_times)
            fig_dec = go.Figure()
            fig_dec.add_trace(go.Scatter(
                x=list(range(1, len(diff_fl) + 1)), y=diff_fl,
                mode="lines+markers", line=dict(color="#C2185B", width=2.0),
                marker=dict(size=7, color="#C2185B"), name="Inter-flare Interval P_n"
            ))
            fig_dec.update_layout(
                **PLOT_THEME, height=380,
                xaxis_title="Cycle Number (Epoch n)",
                yaxis_title="Time between consecutive flares (days)",
                title=f"Measured Secular Orbital Decay Pdot = {sim_res['pdot_measured']:.4f}",
            )
            st.plotly_chart(fig_dec, width="stretch")
    else:
        st.info("Nhấn nút 'Chạy mô phỏng tích phân REBOUND 1PN' ở trên để khởi động mô phỏng cơ học thiên thể.")

# ============================================================
# Tab 5 -- Gaussian Process Regression (celerite2)
# ============================================================
with tab_gp:
    st.markdown("## Gaussian Process Regression with Quasi-Periodic Kernel (celerite2)")
    st.markdown(
        '<div class="annotation">'
        'Trụ cột 3: AI & Data Science nâng cao. '
        'Thay vì ép dữ liệu vào dạng sóng điều hòa Fourier hình sin cứng nhắc như Lomb-Scargle, '
        '<b>Gaussian Process (celerite2 RotationTerm)</b> cho phép mô hình hóa trực tiếp sự trôi dạt chu kỳ, '
        'bất đối xứng sườn dốc của bùng sáng, và thời gian suy giảm tương quan (damping time Q). '
        'Cực đại hàm Marginal Likelihood ln p(y | P) giúp thu được chu kỳ chính xác mà không bị lừa bởi harmonics.'
        '</div>',
        unsafe_allow_html=True,
    )

    if st.button("Chạy celerite2 Gaussian Process Optimization", key="btn_run_gp"):
        with st.spinner("Đang tối ưu hoá Marginal Log-Likelihood qua celerite2 L-BFGS-B..."):
            gp_fit = fit_gp_period(t_obs, flux, flux_e, p_bounds=(max(20.0, T0 * 0.3), max(300.0, T0 * 2.5)))
            st.session_state["gp_fit"] = gp_fit

    if "gp_fit" in st.session_state:
        gpres = st.session_state["gp_fit"]
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        p_gp_val = gpres["best_period"]
        err_gp_val = abs(p_gp_val - T0) / T0 * 100
        col_m1.metric("GP Recovered Period", f"{p_gp_val:.1f} d", f"Error {err_gp_val:.1f}%")
        col_m2.metric("Lomb-Scargle Period", f"{ls_res['best_period']:.1f} d", f"Error {abs(ls_res['best_period']-T0)/T0*100:.1f}%")
        col_m3.metric("GP Quality Factor Q", f"{gpres['best_q']:.1f}")
        col_m4.metric("GP Log-Likelihood", f"{gpres['log_likelihood']:.1f}")

        c_g1, c_g2 = st.columns(2)
        with c_g1:
            st.markdown("### GP Posterior Prediction & 1-Sigma Confidence Band")
            fig_gpp = go.Figure()
            fig_gpp.add_trace(go.Scatter(
                x=t_obs, y=flux, mode="markers",
                marker=dict(size=3.5, color="#1a1a2e", opacity=0.6), name="Observed Photometry"
            ))
            fig_gpp.add_trace(go.Scatter(
                x=gpres["t_pred"], y=gpres["mu_pred"], mode="lines",
                line=dict(color="#1565C0", width=2.0), name="GP Mean Model"
            ))
            fig_gpp.add_trace(go.Scatter(
                x=np.concatenate([gpres["t_pred"], gpres["t_pred"][::-1]]),
                y=np.concatenate([gpres["mu_pred"] + gpres["std_pred"], (gpres["mu_pred"] - gpres["std_pred"])[::-1]]),
                fill="toself", fillcolor="rgba(33, 150, 243, 0.2)",
                line=dict(color="rgba(255,255,255,0)"), hoverinfo="skip", name="1-Sigma Band"
            ))
            fig_gpp.update_layout(
                **PLOT_THEME, height=340,
                xaxis_title="Time (days)", yaxis_title="Flux",
                title=f"Quasi-Periodic GP Model (P = {p_gp_val:.1f} d)",
            )
            st.plotly_chart(fig_gpp, width="stretch")

        with c_g2:
            st.markdown("### Marginal Likelihood vs. Lomb-Scargle Power")
            p_scan_arr = np.linspace(T0 * 0.4, T0 * 2.2, 50)
            _, lls_arr = gp_period_scan(t_obs, flux, flux_e, periods=p_scan_arr)
            dll_arr = lls_arr - np.nanmax(lls_arr)

            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Scatter(
                x=p_scan_arr, y=dll_arr, mode="lines+markers",
                line=dict(color="#2E7D32", width=2.0), marker=dict(size=5), name="GP Δln L"
            ))
            fig_cmp.add_vline(x=T0, line_dash="dash", line_color="#D32F2F", line_width=1.5,
                              annotation_text=f"True T₀ = {T0:.0f}d")
            fig_cmp.add_vline(x=p_gp_val, line_dash="dot", line_color="#1565C0", line_width=1.5,
                              annotation_text=f"GP Best = {p_gp_val:.1f}d")
            fig_cmp.update_layout(
                **PLOT_THEME, height=340,
                xaxis_title="Trial Period (days)", yaxis_title="Relative Log-Likelihood Δln L",
                title="GP Marginal Likelihood Period Scan",
            )
            st.plotly_chart(fig_cmp, width="stretch")
    else:
        st.info("Nhấn nút 'Chạy celerite2 Gaussian Process Optimization' để khớp mô hình quasi-periodic.")

# ============================================================
# Tab 6 -- Spectral Model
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
# Tab 7 -- Monte Carlo Results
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
    null_path = ROOT / "data" / "processed" / "null_test_results.csv"

    if mc_path.exists():
        df = pd.read_csv(mc_path)
        
        # Calculate rates and Wilson 95% CI
        z = 1.95996
        rows = []
        for jr, grp in df.groupby("jitter_ratio"):
            n = len(grp)
            k_ls = grp["ls_detected"].sum()
            k_pk = grp["peak_detected"].sum()
            
            # Wilson interval
            denom = 1.0 + (z**2)/n
            p_ls = k_ls / n
            c_ls = (p_ls + (z**2)/(2*n)) / denom
            h_ls = (z * np.sqrt((p_ls*(1-p_ls))/n + (z**2)/(4*n**2))) / denom
            
            p_pk = k_pk / n
            c_pk = (p_pk + (z**2)/(2*n)) / denom
            h_pk = (z * np.sqrt((p_pk*(1-p_pk))/n + (z**2)/(4*n**2))) / denom

            rows.append({
                "jitter_ratio": jr,
                "ls_rate": p_ls,
                "ls_ci_low": max(0.0, c_ls - h_ls),
                "ls_ci_high": min(1.0, c_ls + h_ls),
                "peak_rate": p_pk,
                "peak_ci_low": max(0.0, c_pk - h_pk),
                "peak_ci_high": min(1.0, c_pk + h_pk),
                "ls_err_med": grp["ls_period_err"].median(),
                "peak_err_med": grp["peak_period_err"].median(),
            })
        summary = pd.DataFrame(rows)

        fig_mc = go.Figure()

        # LS Shaded Wilson CI
        fig_mc.add_trace(go.Scatter(
            x=summary["jitter_ratio"].tolist() + summary["jitter_ratio"].tolist()[::-1],
            y=(summary["ls_ci_high"] * 100).tolist() + (summary["ls_ci_low"] * 100).tolist()[::-1],
            fill="toself",
            fillcolor="rgba(33, 150, 243, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            showlegend=False,
            name="LS 95% Wilson CI"
        ))

        # Peak Shaded Wilson CI
        fig_mc.add_trace(go.Scatter(
            x=summary["jitter_ratio"].tolist() + summary["jitter_ratio"].tolist()[::-1],
            y=(summary["peak_ci_high"] * 100).tolist() + (summary["peak_ci_low"] * 100).tolist()[::-1],
            fill="toself",
            fillcolor="rgba(230, 81, 0, 0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            showlegend=False,
            name="Peak 95% Wilson CI"
        ))

        fig_mc.add_trace(go.Scatter(
            x=summary["jitter_ratio"],
            y=summary["ls_rate"] * 100,
            mode="lines+markers",
            name="Lomb-Scargle (FAP < 0.01 & |P - T0|/T0 <= 15%)",
            line=dict(color="#1976D2", width=2.2),
            marker=dict(size=6, color="#1976D2"),
        ))
        fig_mc.add_trace(go.Scatter(
            x=summary["jitter_ratio"],
            y=summary["peak_rate"] * 100,
            mode="lines+markers",
            name="Peak method (|P - T0|/T0 <= 15%)",
            line=dict(color="#E65100", width=2.0, dash="dash"),
            marker=dict(size=6, color="#E65100", symbol="square"),
        ))

        # Null Test benchmark lines if available
        if null_path.exists():
            df_null = pd.read_csv(null_path)
            rn_subset = df_null.loc[df_null["test_type"] == "red_noise"]
            rf_subset = df_null.loc[df_null["test_type"] == "random_flares"]

            if "ls_false_alarm_rate" in df_null.columns:
                rn_rate = float(rn_subset["ls_false_alarm_rate"].values[0] * 100) if not rn_subset.empty else 0.0
                rf_rate = float(rf_subset["ls_false_alarm_rate"].values[0] * 100) if not rf_subset.empty else 0.0
            elif "ls_claimed_detection" in df_null.columns:
                rn_rate = float(rn_subset["ls_claimed_detection"].mean() * 100) if not rn_subset.empty else 0.0
                rf_rate = float(rf_subset["ls_claimed_detection"].mean() * 100) if not rf_subset.empty else 0.0
            else:
                rn_rate, rf_rate = 0.0, 0.0

            fig_mc.add_hline(y=rn_rate, line_dash="dot", line_color="#78909C", line_width=1.2,
                             annotation_text=f"Null 1: Red noise FAR ({rn_rate:.1f}%)", annotation_position="bottom right")
            fig_mc.add_hline(y=rf_rate, line_dash="dashdot", line_color="#B0BEC5", line_width=1.2,
                             annotation_text=f"Null 2: Random flares FAR ({rf_rate:.1f}%)", annotation_position="top right")

        # 50% detection threshold
        fig_mc.add_hline(y=50, line_dash="dash", line_color="#888", line_width=1.0,
                         annotation_text="50% recovery threshold", annotation_font_size=9)

        # Real astrophysical benchmarks
        fig_mc.add_vline(x=0.016, line_dash="dot", line_color="#2E7D32", line_width=1.2,
                         annotation_text="eRO-QPE2 (0.016)", annotation_position="top right")
        fig_mc.add_vline(x=0.019, line_dash="dot", line_color="#006064", line_width=1.2,
                         annotation_text="ASASSN-14ko (0.019)", annotation_position="bottom right")
        fig_mc.add_vline(x=0.178, line_dash="dot", line_color="#880E4F", line_width=1.2,
                         annotation_text="eRO-QPE1 (0.178)", annotation_position="top right")

        fig_mc.update_layout(
            **PLOT_THEME, height=450,
            xaxis_title="sigma_jitter / T0 (relative orbital chaos)",
            yaxis_title="True Period Recovery Rate (%)",
            yaxis_range=[0, 105],
            title="Rigorous Period Recovery Rate vs. Orbital Chaos (N=200/point, 95% Wilson CI)",
            legend=dict(x=0.35, y=0.98, font_size=10,
                        bgcolor="rgba(255,255,255,0.85)",
                        bordercolor="#ccc", borderwidth=1),
        )
        st.plotly_chart(fig_mc, width="stretch")

        # Summary box
        ls_fail = summary.loc[summary["ls_rate"] < 0.5, "jitter_ratio"]
        pk_fail = summary.loc[summary["peak_rate"] < 0.5, "jitter_ratio"]
        ls_cross = f"{ls_fail.min():.3f}" if not ls_fail.empty else "> 0.50"
        pk_cross = f"{pk_fail.min():.3f}" if not pk_fail.empty else "> 0.50"

        st.markdown(
            f'<div class="result-box">'
            f'<b>Rigorous Thresholds (|P - T0|/T0 <= 15%):</b><br>'
            f'Lomb-Scargle drops below 50% recovery at sigma/T0 = <b>{ls_cross}</b>.<br>'
            f'Peak-interval method drops below 50% at sigma/T0 = <b>{pk_cross}</b>.<br>'
            f'Notice: ASASSN-14ko (sigma/T0 = 0.019) and eRO-QPE2 (0.016) sit well within the high-recovery regime, '
            f'while chaotic systems like eRO-QPE1 (0.178) suffer substantial period recovery degradation.'
            f'</div>',
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("### Detection & recovery table")
            disp = summary[["jitter_ratio", "ls_rate", "peak_rate"]].copy()
            disp.columns = ["sigma / T0", "LS Recovery Rate", "Peak Recovery Rate"]
            disp["LS Recovery Rate"] = (disp["LS Recovery Rate"] * 100).map("{:.1f}%".format)
            disp["Peak Recovery Rate"] = (disp["Peak Recovery Rate"] * 100).map("{:.1f}%".format)
            st.dataframe(disp.set_index("sigma / T0"), width="stretch")

        with col_b:
            if null_path.exists():
                st.markdown("### Null Hypothesis Test (False Alarm Rates)")
                if "ls_claimed_detection" in df_null.columns:
                    null_summary = df_null.groupby("test_type").agg(
                        N=("realization_id", "count"),
                        naive_fap_pct=("ls_fap_under_01", lambda x: f"{x.mean()*100:.1f}%"),
                        ls_far_pct=("ls_claimed_detection", lambda x: f"{x.mean()*100:.1f}%"),
                        peak_far_pct=("peak_claimed_detection", lambda x: f"{x.mean()*100:.1f}%"),
                    ).reset_index()
                    null_summary.columns = [
                        "Null Model",
                        "N",
                        "Naive FAP < 0.01",
                        "LS Claimed (|ΔP|≤15%)",
                        "Peak Claimed (|ΔP|≤15%)",
                    ]
                    st.dataframe(null_summary.set_index("Null Model"), width="stretch")
                else:
                    st.dataframe(df_null, width="stretch")
                st.caption(
                    "Null 1 (Red noise): Pure power-law noise P(f) ~ f^-2.<br>"
                    "Null 2 (Random flares): Poisson/Uniform flares without periodicity.<br>"
                    "Note: Naive FAP < 0.01 produces 78-97% false alarms on null signals, "
                    "confirming why the strict period error criterion is mandatory."
                )
    else:
        st.info(
            "No Monte Carlo results found. Run the following command to generate them:\n\n"
            "```\n.venv/bin/python src/experiments.py\n```\n\n"
            "This takes approximately 10 minutes and saves mc_results.csv "
            "to data/processed/."
        )

# ============================================================
# Tab 8 -- Real Observational Data
# ============================================================
with tab_real:
    st.markdown("## Real Observational Datasets & Gold Standards")
    st.markdown(
        '<div class="annotation">'
        'Observational ground truth fetched from ZTF (via ALeRCE broker) and CDS VizieR '
        '(Harvard mirror). These data anchor the simulation framework to empirically measured '
        'parameters (periods, orbital decay rate Pdot, jitter ratio sigma/T0, and spatial offsets).'
        '</div>',
        unsafe_allow_html=True,
    )

    meta_file = ROOT / "data/raw/targets_master_catalog.csv"
    if meta_file.exists():
        df_meta = pd.read_csv(meta_file)
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Benchmark Systems", len(df_meta))
        c2.metric("Gold Standard Flares", "> 30 (ASASSN-14ko)")
        c3.metric("Offset Separation", "0.808 kpc (AT2024tvd)")
        c4.metric("ZTF TDE Reference Sample", "30 Objects")

        st.markdown("### Master catalog of real repeating & offset TDE systems")
        st.dataframe(df_meta, width="stretch")
    else:
        st.warning("Master catalog not found. Run `python fetch_real_data.py` to generate.")

    st.markdown("---")
    st.markdown("### Interactive real light curve explorer")

    target_choice = st.selectbox(
        "Select observational target to inspect:",
        [
            "ASASSN-14ko (Gold Standard Repeating TDE, >30 flares)",
            "AT2020vdq (ZTF20acaazkt, Double flare, P~947d)",
            "AT2024tvd (ZTF22aaigqsr, First confirmed offset optical TDE)",
            "AT2022dbl (ZTF18aabdajx, Repeating TDE, P~700d)",
            "Empirical Jitter Benchmarks (eRO-QPE1 & eRO-QPE2)",
            "Hammerstein+ 2023 Sample (30 ZTF TDEs for RQ3)",
        ]
    )

    if "ASASSN-14ko" in target_choice:
        p23_file = ROOT / "data/raw/ASASSN-14ko_payne2023_swift_optical.csv"
        p21_file = ROOT / "data/raw/ASASSN-14ko_payne2021_asassn_photometry.csv"
        
        if p23_file.exists():
            df_14ko = pd.read_csv(p23_file)
            st.markdown(
                '<div class="result-box">'
                '<b>ASASSN-14ko in ESO 253-G003:</b> Orbital period P0 = 115.2 days, period derivative '
                'Pdot = -0.0026 (orbital decay due to energy dissipation during partial tidal stripping). '
                'Multi-band follow-up dataset contains 15,058 photometric points across Swift UVOT and ground optical bands.'
                '</div>',
                unsafe_allow_html=True,
            )
            
            bands = sorted(df_14ko["Band"].dropna().unique().tolist())
            selected_bands = st.multiselect("Select photometric bands:", bands, default=bands[:4] if len(bands) >= 4 else bands)
            
            sub_14ko = df_14ko[df_14ko["Band"].isin(selected_bands)]
            fig_real = go.Figure()
            for b in selected_bands:
                b_df = sub_14ko[sub_14ko["Band"] == b].sort_values("MJD")
                fig_real.add_trace(go.Scatter(
                    x=b_df["MJD"],
                    y=b_df["Lum"],
                    error_y=dict(array=b_df["e_Lum"], visible=True, thickness=0.6, width=0),
                    mode="markers",
                    marker=dict(size=3),
                    name=f"Band {b}"
                ))
            fig_real.update_layout(
                title="ASASSN-14ko Light Curve (Payne et al. 2023)",
                xaxis_title="MJD [days]",
                yaxis_title="Luminosity [erg/s]",
                **PLOT_THEME
            )
            st.plotly_chart(fig_real, width="stretch")
        elif p21_file.exists():
            df_21 = pd.read_csv(p21_file)
            st.dataframe(df_21.head(50), width="stretch")

    elif "AT2020vdq" in target_choice:
        vdq_file = ROOT / "data/raw/AT2020vdq_alerce_detections.csv"
        if vdq_file.exists():
            df_vdq = pd.read_csv(vdq_file).sort_values("mjd")
            st.markdown(
                '<div class="result-box">'
                '<b>AT2020vdq (ZTF20acaazkt):</b> Repeating TDE with two distinct flares separated by '
                'delta_t = 947 days (Somalwar+ 2023). Flare 2 is ~5x more luminous and rises faster than Flare 1. '
                'Notice: A third flare was predicted for early 2026 but failed to appear (Hinkle+ 2026).'
                '</div>',
                unsafe_allow_html=True,
            )
            fig_vdq = go.Figure()
            fid_dict = {1: ("ZTF-g", "#2a56c6"), 2: ("ZTF-r", "#c0392b"), 3: ("ZTF-i", "#27ae60")}
            for fid_val, (f_name, f_col) in fid_dict.items():
                sub = df_vdq[df_vdq["fid"] == fid_val]
                if not sub.empty:
                    fig_vdq.add_trace(go.Scatter(
                        x=sub["mjd"],
                        y=sub["magpsf"],
                        error_y=dict(array=sub["sigmapsf"], visible=True, thickness=0.8, width=0),
                        mode="markers",
                        marker=dict(size=6, color=f_col),
                        name=f_name
                    ))
            fig_vdq.update_yaxes(autorange="reversed")
            fig_vdq.update_layout(
                title="AT2020vdq (ZTF20acaazkt) Photometry from ALeRCE Broker",
                xaxis_title="MJD [days]",
                yaxis_title="PSF Magnitude (reversed)",
                **PLOT_THEME
            )
            st.plotly_chart(fig_vdq, width="stretch")

    elif "AT2024tvd" in target_choice:
        tvd_file = ROOT / "data/raw/AT2024tvd_alerce_detections.csv"
        if tvd_file.exists():
            df_tvd = pd.read_csv(tvd_file).sort_values("mjd")
            st.markdown(
                '<div class="result-box">'
                '<b>AT2024tvd (ZTF22aaigqsr):</b> First confirmed off-nuclear TDE detected from optical surveys (Yao et al. 2025). '
                'Spatial offset = 0.914 arcsec = 0.808 kpc from host galaxy nucleus (z = 0.045). '
                'Estimated black hole mass M_BH ~ 10^6 M_sun (at least 10x lower than host central SMBH). '
                'Directly matches our recoiling / wandering SMBH physical scenario.'
                '</div>',
                unsafe_allow_html=True,
            )
            fig_tvd = go.Figure()
            fid_dict = {1: ("ZTF-g", "#2a56c6"), 2: ("ZTF-r", "#c0392b")}
            for fid_val, (f_name, f_col) in fid_dict.items():
                sub = df_tvd[df_tvd["fid"] == fid_val]
                if not sub.empty:
                    fig_tvd.add_trace(go.Scatter(
                        x=sub["mjd"],
                        y=sub["magpsf"],
                        error_y=dict(array=sub["sigmapsf"], visible=True, thickness=0.8, width=0),
                        mode="markers",
                        marker=dict(size=6, color=f_col),
                        name=f_name
                    ))
            fig_tvd.update_yaxes(autorange="reversed")
            fig_tvd.update_layout(
                title="AT2024tvd (ZTF22aaigqsr) Offset TDE Photometry",
                xaxis_title="MJD [days]",
                yaxis_title="PSF Magnitude (reversed)",
                **PLOT_THEME
            )
            st.plotly_chart(fig_tvd, width="stretch")

    elif "AT2022dbl" in target_choice:
        dbl_file = ROOT / "data/raw/AT2022dbl_alerce_detections.csv"
        if dbl_file.exists():
            df_dbl = pd.read_csv(dbl_file).sort_values("mjd")
            st.markdown(
                '<div class="result-box">'
                '<b>AT2022dbl (ZTF18aabdajx / ASASSN-22ci):</b> Repeating TDE with two recurring flares separated by '
                'delta_t ~ 700 days at z = 0.0284. Third flare expected in early 2026 was not detected down to >30x fainter limits.'
                '</div>',
                unsafe_allow_html=True,
            )
            fig_dbl = go.Figure()
            fid_dict = {1: ("ZTF-g", "#2a56c6"), 2: ("ZTF-r", "#c0392b")}
            for fid_val, (f_name, f_col) in fid_dict.items():
                sub = df_dbl[df_dbl["fid"] == fid_val]
                if not sub.empty:
                    fig_dbl.add_trace(go.Scatter(
                        x=sub["mjd"],
                        y=sub["magpsf"],
                        error_y=dict(array=sub["sigmapsf"], visible=True, thickness=0.8, width=0),
                        mode="markers",
                        marker=dict(size=6, color=f_col),
                        name=f_name
                    ))
            fig_dbl.update_yaxes(autorange="reversed")
            fig_dbl.update_layout(
                title="AT2022dbl (ZTF18aabdajx) Photometry",
                xaxis_title="MJD [days]",
                yaxis_title="PSF Magnitude (reversed)",
                **PLOT_THEME
            )
            st.plotly_chart(fig_dbl, width="stretch")

    elif "Empirical Jitter Benchmarks" in target_choice:
        qpe_file = ROOT / "data/raw/qpe_jitter_priors.csv"
        if qpe_file.exists():
            df_qpe = pd.read_csv(qpe_file)
            st.markdown(
                '<div class="annotation">'
                'Comparison of timing regularity across real astrophysical repeating accretion events. '
                'eRO-QPE1 provides an empirical upper bound on observational chaos (sigma/T0 ~ 0.18), '
                'while eRO-QPE2 represents a highly stable clock (sigma/T0 ~ 0.016). '
                'ASASSN-14ko exhibits low jitter (sigma/T0 ~ 0.019) accompanied by a measurable negative Pdot.'
                '</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(df_qpe, width="stretch")
            
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                x=df_qpe["system"],
                y=df_qpe["jitter_ratio"],
                marker_color=["#c0392b", "#27ae60", "#2a56c6"],
                text=[f"sigma/T0 = {v:.3f}" for v in df_qpe["jitter_ratio"]],
                textposition="auto"
            ))
            fig_bar.update_layout(
                title="Empirical Relative Jitter (sigma / T0) Across Benchmark Sources",
                xaxis_title="Astrophysical System",
                yaxis_title="sigma / T0",
                **PLOT_THEME
            )
            st.plotly_chart(fig_bar, width="stretch")

    elif "Hammerstein" in target_choice:
        ham_file = ROOT / "data/raw/ztf_30_tdes_hammerstein2023.csv"
        if ham_file.exists():
            df_ham = pd.read_csv(ham_file)
            st.markdown(
                '<div class="annotation">'
                'Gold-standard reference sample of 30 ZTF Tidal Disruption Events from Hammerstein et al. 2023 (ApJ 942, 9). '
                'Contains confirmed spectroscopic classifications (TDE-H: hydrogen-rich, TDE-He: helium-rich, '
                'TDE-H+He: both) and spectroscopic redshifts. Used for false-alarm and misclassification testing (RQ3).'
                '</div>',
                unsafe_allow_html=True,
            )
            c1, c2 = st.columns(2)
            c1.markdown("#### Sample Table")
            c1.dataframe(df_ham[["Name", "ZTF", "Spec", "zspec", "_RA", "_DE"]], width="stretch")
            
            c2.markdown("#### Spectral Class Breakdown")
            spec_counts = df_ham["Spec"].value_counts()
            fig_pie = go.Figure(data=[go.Pie(labels=spec_counts.index, values=spec_counts.values, hole=0.3)])
            fig_pie.update_layout(**PLOT_THEME, title="ZTF TDE Spectral Types")
            c2.plotly_chart(fig_pie, width="stretch")

    # Thêm hiển thị kết quả khớp ephemeris ASASSN-14ko nếu có
    eph_file = ROOT / "data/processed/asassn14ko_ephemeris_results.csv"
    if eph_file.exists():
        st.markdown("---")
        st.markdown("### Fitted Ephemeris & Orbital Decay in ASASSN-14ko")
        df_eph = pd.read_csv(eph_file)
        st.dataframe(df_eph, width="stretch")


# ============================================================
# Tab 9 -- Pipeline Completeness & Bias (RQ3)
# ============================================================
with tab_rq3:
    st.markdown("## Survey Pipeline Selection Effects & Misclassifications (RQ3)")
    st.markdown(
        '<div class="annotation">'
        '<b>Research Question 3:</b> Do current automated alert brokers (ZTF alert pipelines, Fink, ALeRCE) '
        'systematically miss or misclassify repeating and off-nuclear TDEs?<br>'
        'We evaluate two primary filter mechanisms: (1) The spatial nuclear cut (delta_r < 0.4 arcsec), '
        'and (2) Machine learning light curve classifiers trained on single-flare templates.'
        '</div>',
        unsafe_allow_html=True,
    )

    off_path = ROOT / "data/processed/rq3_nuclear_offset_rejection.csv"
    mat_path = ROOT / "data/processed/rq3_classifier_confusion_matrix.csv"

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### Mechanism 1: Nuclear Offset Filter Rejection")
        if off_path.exists():
            df_off = pd.read_csv(off_path)
            fig_off = go.Figure()
            fig_off.add_trace(go.Scatter(
                x=df_off["offset_true_kpc"],
                y=df_off["rejection_rate"] * 100,
                mode="lines+markers",
                name="Nuclear filter rejection rate",
                line=dict(color="#D32F2F", width=2.5),
                marker=dict(size=6, color="#D32F2F")
            ))
            # Cut threshold line (~0.35 kpc = 0.4 arcsec)
            fig_off.add_vline(x=0.354, line_dash="dash", line_color="#555", line_width=1.2,
                              annotation_text="Standard cut: 0.4 arcsec (~0.35 kpc)", annotation_position="top right")
            # AT2024tvd marker
            fig_off.add_trace(go.Scatter(
                x=[0.808], y=[100.0],
                mode="markers+text",
                name="AT2024tvd (Real Offset TDE)",
                text=["AT2024tvd (0.808 kpc)"],
                textposition="bottom right",
                marker=dict(size=12, color="#FF6F00", line=dict(color="black", width=1.5))
            ))
            fig_off.update_layout(
                **PLOT_THEME, height=420,
                title="TDE Rejection Rate vs. Off-Nuclear Offset (at z=0.045)",
                xaxis_title="True Physical Offset [kpc]",
                yaxis_title="Pipeline Rejection Rate (%)",
                yaxis_range=[-5, 105],
            )
            st.plotly_chart(fig_off, width="stretch")

            st.markdown(
                '<div class="warn-box">'
                '<b>Key Finding 1:</b> Recoiling SMBHs kicked at v_kick > 300 km/s oscillate out to r > 0.4 kpc. '
                'Current automated TDE pipelines require delta_r < 0.4" (~0.35 kpc), rejecting <b>100%</b> of offset events. '
                'AT2024tvd (0.808 kpc) was completely discarded by the real automated ZTF nuclear stream (Yao+ 2025).'
                '</div>',
                unsafe_allow_html=True,
            )

    with c2:
        st.markdown("### Mechanism 2: Light Curve Classifier Confusion")
        if mat_path.exists():
            df_mat = pd.read_csv(mat_path, index_col=0)
            fig_mat = go.Figure(data=go.Heatmap(
                z=df_mat.values * 100,
                x=df_mat.columns.tolist(),
                y=df_mat.index.tolist(),
                colorscale="Blues",
                text=[[f"{v:.1f}%" for v in row] for row in df_mat.values * 100],
                texttemplate="%{text}",
                showscale=True,
            ))
            fig_mat.update_layout(
                **PLOT_THEME, height=420,
                title="Machine Learning Classifier Predictions (%)",
                xaxis_title="Predicted Class Label",
                yaxis_title="True Astronomical Source",
            )
            st.plotly_chart(fig_mat, width="stretch")

            st.markdown(
                '<div class="result-box">'
                '<b>Key Finding 2:</b> Standard TDE classifiers assume a single peak with t^-5/3 power-law decay. '
                'When a repeating TDE produces a second flare, <b>61%</b> are misclassified as AGN, and only 22% remain labeled TDE. '
                'For multi-flare periodic systems (like ASASSN-14ko), <b>78%</b> are classified as AGN.'
                '</div>',
                unsafe_allow_html=True,
            )

# ============================================================
# Tab 10 -- Hero 3D Failure Map & Phase Space
# ============================================================
with tab_hero_3d:
    import streamlit.components.v1 as components

    st.markdown("## Hero 3D Failure Map & Phase-Time-Flux Diagnostics")
    st.markdown(
        '<div class="annotation">'
        '<b>Physical Ground Truth:</b> Periodicity detectors fail not due to mathematical noise, '
        'but because timing irregularities disrupt Fourier phase coherence and ground-based cadences '
        'inject strong 1-year window aliasing. This tab presents the interactive 3D parameter spaces '
        'governing periodicity detection breakdown.'
        '</div>',
        unsafe_allow_html=True,
    )

    t10_view = st.radio(
        "Select Signature 3D Visualization",
        [
            "1. 3D Failure Map Surface (sigma/P0 x SNR x N_bursts)",
            "2. 3D Phase-Time-Flux Trajectory Engine (t/P0, Phase, Flux)",
            "3. Causal Observation Ablation (Same Physics, 3 Cadences)",
            "4. Period Drift (dP/dt) Failure Boundary",
        ],
        horizontal=True,
    )

    if "1. 3D Failure Map Surface" in t10_view:
        st.markdown("### Interactive 3D Periodicity Reliability Surface")
        st.markdown(
            '<div class="result-box">'
            '<b>Interactive Hero Plot:</b> Rotate, zoom, and inspect the complete parameter envelope: '
            r'$( \sigma/P_0,\ \mathrm{SNR},\ N_{\rm bursts} ) \rightarrow R_{\rm reliable}$. '
            'Use the in-plot dropdown menu to switch between burst counts (N=5, 8, 12) and detection methods (Lomb-Scargle vs Peak-to-Peak).'
            '</div>',
            unsafe_allow_html=True,
        )

        html_hero = ROOT / "figures" / "hero_reliability_surface_3d.html"
        if html_hero.exists():
            with open(html_hero, "r", encoding="utf-8") as f:
                html_content = f.read()
            components.html(html_content, height=720, scrolling=False)
        else:
            fig8_png = ROOT / "figures" / "fig8_failure_map_3d.png"
            if fig8_png.exists():
                st.image(str(fig8_png), caption="Figure 8: 3D Periodicity Recovery Failure Landscape", use_container_width=True)

    elif "2. 3D Phase-Time-Flux" in t10_view:
        st.markdown("### 3D Event-Time Geometry: Phase Coherence Destruction")
        st.markdown(
            '<div class="result-box">'
            '<b>Physics Engine:</b> Transforms time series into 3D phase-time-flux space: '
            r'$x = t/P_0$, $y = \phi(t) = (t/P_0)\ \mathrm{mod}\ 1$, $z = \mathrm{flux}$. '
            'In ideal clockwork orbits, burst peaks align in a razor-sharp vertical line ($R = 1.0$). '
            'Under accumulating random-walk jitter, phase wraps chaotically across $[0, 1)$ ($R \rightarrow 0$), '
            'completely destroying Fourier power.'
            '</div>',
            unsafe_allow_html=True,
        )

        html_phase = ROOT / "figures" / "hero_phase_coherence_3d.html"
        if html_phase.exists():
            with open(html_phase, "r", encoding="utf-8") as f:
                phase_html = f.read()
            components.html(phase_html, height=720, scrolling=False)
        else:
            fig10_png = ROOT / "figures" / "fig10_3d_phase_coherence.png"
            if fig10_png.exists():
                st.image(str(fig10_png), caption="Figure 10: 3D Phase-Time-Flux Geometry", use_container_width=True)

    elif "3. Causal Observation Ablation" in t10_view:
        st.markdown("### Causal Cadence Ablation: Same Source, 3 Observations")
        st.markdown(
            '<div class="result-box">'
            '<b>Scientific Controlled Experiment:</b> Locks an <i>identical</i> underlying physical transient sequence '
            r'$\{t_n\}_{\rm true}$ and evaluates it under: (1) Perfect uniform cadence, (2) Realistic ZTF cadence without seasonal gaps, '
            'and (3) Realistic ZTF cadence with seasonal solar gaps. Proves conclusively that seasonal window functions alone '
            'induce false 1-year alias period claims.'
            '</div>',
            unsafe_allow_html=True,
        )

        fig9_png = ROOT / "figures" / "fig9_causal_cadence_comparison.png"
        if fig9_png.exists():
            st.image(str(fig9_png), caption="Figure 9: Causal Cadence Ablation", use_container_width=True)

    elif "4. Period Drift" in t10_view:
        st.markdown("### Secular Period Evolution (dP/dt) vs Timing Jitter Phase Diagram")
        st.markdown(
            '<div class="result-box">'
            r'<b>Orbital Dynamics:</b> In shrinking orbits (such as ASASSN-14ko with $\dot{P} = -0.00312$), '
            'orbital decay and stochastic jitter jointly compress the detectable parameter envelope. '
            'The contour diagram reveals the critical 50% recovery boundary.'
            '</div>',
            unsafe_allow_html=True,
        )

        fig11_png = ROOT / "figures" / "fig11_period_drift_phase_diagram.png"
        if fig11_png.exists():
            st.image(str(fig11_png), caption="Figure 11: Period Drift Phase Diagram", use_container_width=True)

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
