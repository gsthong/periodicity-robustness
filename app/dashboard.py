"""
dashboard.py – Streamlit interactive demo

Chạy: streamlit run app/dashboard.py

Các tab:
  1. 🌌 Light curve giả + periodogram
  2. 📊 O–C diagram
  3. 🔭 Phổ & "ảo ảnh" hố đen đôi
  4. 📈 Kết quả Monte Carlo (nếu đã chạy experiments.py)
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from pathlib import Path
import sys

# Thêm thư mục src vào path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from simulate import ztf_like_cadence, make_flare_times, simulate_lightcurve
from detect import lomb_scargle_detect, find_flare_peaks, peak_based_period, o_minus_c
from spectra import fake_spectrum, fake_spectrum_binary, vel_to_wave, HA_ANGSTROM

# ── Cấu hình trang ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Recoiling SMBH – Repeating TDE Explorer",
    page_icon="🕳️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS tuỳ chỉnh ───────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
  
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
  
  .main-header {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    padding: 2rem 2.5rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    color: white;
  }
  .main-header h1 { 
    font-size: 2rem; font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #38bdf8, #34d399);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.3rem;
  }
  .main-header p { color: #94a3b8; font-size: 0.95rem; }
  
  .warning-box {
    background: rgba(234, 179, 8, 0.1); border: 1px solid rgba(234, 179, 8, 0.4);
    border-radius: 8px; padding: 0.75rem 1rem; margin: 0.5rem 0;
    font-size: 0.85rem; color: #fde68a;
  }
  .metric-card {
    background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
    border-radius: 8px; padding: 0.8rem 1rem; text-align: center;
  }
  .detected-yes { color: #34d399; font-weight: 700; }
  .detected-no  { color: #f87171; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
  <h1>🕳️ Recoiling SMBH – Repeating TDE Explorer</h1>
  <p>Khung mô phỏng & phát hiện | Space Apps 2026 | Ngày soạn: 01/10/2026</p>
  <p style="color:#64748b; font-size:0.8rem;">
    ⚠️ Đây là framework kiểm tra pipeline – không phải tuyên bố phát hiện.
    Mọi tham số là giả định mô hình, không phải quan sát xác nhận.
  </p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar: tham số ─────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Tham số mô phỏng")

with st.sidebar.expander("🌊 Quỹ đạo & Bùng sáng", expanded=True):
    T0       = st.slider("Chu kỳ T₀ [ngày]",     20,  400, 100, step=5)
    jitter   = st.slider("Jitter σ [ngày]",        0,   80,   5, step=1)
    drift    = st.slider("Drift (×10⁻³/vòng)", -5.0,  5.0, 0.0, step=0.1)
    n_flares = st.slider("Số bùng sáng",           3,   20,   8)
    noise    = st.slider("Nhiễu photometric σ",  0.01, 0.20, 0.05, step=0.01)

with st.sidebar.expander("🔭 Phổ (RQ2)", expanded=False):
    v_kick   = st.slider("v_kick [km/s]",      -3000, 3000, 1500, step=100)
    v_osc    = st.slider("v_osc ±[km/s]",          0, 2000,  500, step=50)
    spec_phase = st.slider("Pha quan sát [0–1]", 0.0,  1.0,  0.0, step=0.05)

with st.sidebar.expander("📐 Cài đặt phát hiện", expanded=False):
    p_min    = st.slider("Chu kỳ tìm kiếm min [ngày]", 5,  100,  20)
    p_max    = st.slider("Chu kỳ tìm kiếm max [ngày]", 100, 800, 400)
    prom     = st.slider("Peak prominence",   0.05, 1.0, 0.25, step=0.05)

seed_val = st.sidebar.number_input("Seed ngẫu nhiên", 0, 9999, 42, step=1)

# ── Sinh dữ liệu ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def generate_data(T0, jitter, drift, n_flares, noise, seed):
    rng_c = np.random.default_rng(seed)
    rng_f = np.random.default_rng(seed + 1)
    rng_l = np.random.default_rng(seed + 2)
    t_obs  = ztf_like_cadence(duration=max(T0 * n_flares * 1.3, 900.0), rng=rng_c)
    ft     = make_flare_times(T0, n_flares, jitter, drift=drift * 1e-3, rng=rng_f)
    flux, flux_e = simulate_lightcurve(t_obs, ft, noise_sigma=noise, rng=rng_l)
    return t_obs, flux, flux_e, ft

t_obs, flux, flux_e, ft = generate_data(T0, jitter, drift, n_flares, noise, int(seed_val))

# ── Phát hiện ────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_detection(t_obs_key, flux_key, p_min, p_max, prom):
    t_obs_arr  = np.frombuffer(t_obs_key, dtype=np.float64)
    flux_arr   = np.frombuffer(flux_key,  dtype=np.float64)
    ls_res     = lomb_scargle_detect(t_obs_arr, flux_arr, p_min=p_min, p_max=p_max,
                                     fap_method="baluev")
    peaks      = find_flare_peaks(t_obs_arr, flux_arr, prominence=prom)
    P_pk, P_std = peak_based_period(peaks)
    return ls_res, peaks, P_pk, P_std

ls_res, peaks, P_pk, P_std = run_detection(
    t_obs.tobytes(), flux.tobytes(), p_min, p_max, prom
)

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🌌 Light Curve & Periodogram",
    "📊 O–C Diagram",
    "🔭 Phổ & Ảo ảnh",
    "📈 Kết quả Monte Carlo",
])

# ─── Tab 1: Light curve + Periodogram ────────────────────────────────────────
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    fap_val = ls_res["fap"]
    ls_det  = ls_res["detected"]
    with col1:
        st.metric("T₀ thật", f"{T0} ngày")
    with col2:
        st.metric("LS best period", f"{ls_res['best_period']:.1f} ngày")
    with col3:
        st.metric("FAP", f"{fap_val:.2e}")
    with col4:
        det_str = "✅ Phát hiện" if ls_det else "❌ Không phát hiện"
        st.metric("Lomb-Scargle", det_str)

    if jitter / T0 > 0.2:
        st.markdown('<div class="warning-box">⚠️ Jitter/T₀ > 20% – đây là vùng LS thường mất khả năng phát hiện (xem thí nghiệm MC).</div>', unsafe_allow_html=True)

    # Light curve
    fig_lc = go.Figure()
    fig_lc.add_trace(go.Scatter(
        x=t_obs, y=flux, error_y=dict(array=flux_e, visible=True, thickness=1, width=0),
        mode="markers", marker=dict(size=4, color="#38bdf8", opacity=0.7),
        name="ZTF-like obs"
    ))
    for tf in ft:
        fig_lc.add_vline(x=tf, line_dash="dash", line_color="rgba(248,113,113,0.4)", line_width=1)
    for pk in peaks:
        fig_lc.add_vline(x=pk, line_dash="dot", line_color="rgba(52,211,153,0.8)", line_width=1.5)
    fig_lc.update_layout(
        title=f"Light curve giả – T₀={T0}d, σ_jitter={jitter}d, drift={drift:.1f}×10⁻³/vòng",
        xaxis_title="Thời gian [ngày]", yaxis_title="Flux [tuỳ ý]",
        template="plotly_dark", height=380,
        legend=dict(x=0.01, y=0.99),
        margin=dict(l=50, r=20, t=50, b=50),
    )
    fig_lc.add_trace(go.Scatter(x=[None], y=[None], mode="lines",
        line=dict(color="rgba(248,113,113,0.7)", dash="dash"), name="Thời điểm bùng sáng thật"))
    fig_lc.add_trace(go.Scatter(x=[None], y=[None], mode="lines",
        line=dict(color="rgba(52,211,153,0.8)", dash="dot"), name="Đỉnh phát hiện"))
    st.plotly_chart(fig_lc, use_container_width=True)

    # Periodogram
    freqs = ls_res["freq"]
    power = ls_res["power"]
    fig_ls = go.Figure()
    fig_ls.add_trace(go.Scatter(x=1/freqs, y=power, mode="lines",
        line=dict(color="#a78bfa", width=1.2), name="LS power"))
    fig_ls.add_vline(x=T0, line_dash="dash", line_color="#ef4444",
                     annotation_text=f"T₀={T0}d", annotation_position="top right")
    fig_ls.add_vline(x=ls_res["best_period"], line_dash="dot", line_color="#34d399",
                     annotation_text=f"Best={ls_res['best_period']:.1f}d")
    fig_ls.update_layout(
        title="Lomb-Scargle Periodogram",
        xaxis_title="Chu kỳ [ngày]", yaxis_title="Power",
        template="plotly_dark", height=320,
        margin=dict(l=50, r=20, t=50, b=50),
    )
    fig_ls.update_xaxes(type="log")
    st.plotly_chart(fig_ls, use_container_width=True)

    # Peak summary
    st.caption(f"🟢 Phương pháp theo đỉnh: tìm được **{len(peaks)}** đỉnh | "
               f"P̃ = **{P_pk:.1f}** ± {P_std:.1f} ngày (sai số {abs(P_pk-T0)/T0*100:.1f}%)")

# ─── Tab 2: O–C diagram ──────────────────────────────────────────────────────
with tab2:
    st.subheader("Đồ thị O–C (Observed minus Calculated)")
    st.markdown("""
    - **Phẳng** → chu kỳ ổn định
    - **Cong parabola** → chu kỳ trôi dần (mất/nhận năng lượng)
    - **Tán xạ ngẫu nhiên** → hỗn loạn quỹ đạo (dấu hiệu của kịch bản này)
    """)

    if len(peaks) >= 3 and not np.isnan(P_pk):
        ep, omc = o_minus_c(peaks, P_pk)

        fig_omc = go.Figure()
        fig_omc.add_trace(go.Scatter(
            x=ep, y=omc, mode="lines+markers",
            marker=dict(size=8, color="#f59e0b"),
            line=dict(color="#f59e0b", width=1.5),
            name="O–C"
        ))
        fig_omc.add_hline(y=0, line_dash="dash", line_color="gray")

        # Đường fit parabola để đo drift
        if len(ep) >= 3:
            poly = np.polyfit(ep, omc, 2)
            ep_fit = np.linspace(ep.min(), ep.max(), 100)
            omc_fit = np.polyval(poly, ep_fit)
            fig_omc.add_trace(go.Scatter(
                x=ep_fit, y=omc_fit, mode="lines",
                line=dict(color="rgba(96,165,250,0.6)", dash="dot", width=1.5),
                name=f"Fit bậc 2 (drift≈{poly[0]:.2f} d/vòng²)"
            ))

        fig_omc.update_layout(
            title="O–C Diagram", xaxis_title="Epoch (số vòng)",
            yaxis_title="O–C [ngày]",
            template="plotly_dark", height=380,
            margin=dict(l=50, r=20, t=50, b=50),
        )
        st.plotly_chart(fig_omc, use_container_width=True)
        rms_omc = float(np.sqrt(np.mean(omc**2)))
        st.info(f"RMS O–C = **{rms_omc:.2f} ngày** | σ_jitter/T₀ = **{jitter/T0:.2f}** | "
                f"Số đỉnh = {len(peaks)}")
    else:
        st.warning("Cần ít nhất 3 đỉnh được phát hiện để vẽ O–C. Thử giảm prominence hoặc tăng số bùng sáng.")

# ─── Tab 3: Phổ ──────────────────────────────────────────────────────────────
with tab3:
    st.subheader("Phổ Hα giả – Recoil vs Binary SMBH")
    st.markdown("""
    **Tiêu chí chẩn đoán:**
    - Recoil: vận tốc trung bình vạch rộng ≠ 0 (tịnh tiến) + dao động chu kỳ ngắn (tuần–tháng)
    - Binary SMBH: vận tốc dao động đối xứng quanh 0, chu kỳ năm
    """)

    vel = np.linspace(-6000, 6000, 600)
    f_recoil = fake_spectrum(vel, v_kick=v_kick, v_osc=v_osc, phase=spec_phase,
                              noise=0.015, rng=np.random.default_rng(7))
    f_binary = fake_spectrum_binary(vel, v_sep=abs(v_kick) * 1.3, phase=spec_phase,
                                    noise=0.015, rng=np.random.default_rng(8))

    fig_sp = go.Figure()
    fig_sp.add_trace(go.Scatter(x=vel, y=f_recoil, mode="lines",
        line=dict(color="#a78bfa", width=2), name="Recoiling BH (giả)"))
    fig_sp.add_trace(go.Scatter(x=vel, y=f_binary, mode="lines",
        line=dict(color="#fb923c", width=2, dash="dash"), name="Binary SMBH (đối chiếu)"))
    fig_sp.add_vline(x=0, line_dash="dot", line_color="gray",
                     annotation_text="v_sys (thiên hà chủ)")
    fig_sp.add_vline(x=v_kick, line_dash="dash", line_color="#a78bfa",
                     annotation_text=f"v_kick={v_kick}km/s")
    fig_sp.update_layout(
        title=f"Phổ Hα giả | φ={spec_phase:.2f} | v_kick={v_kick}km/s, v_osc=±{v_osc}km/s",
        xaxis_title="Vận tốc [km/s]", yaxis_title="Flux [tuỳ ý]",
        template="plotly_dark", height=400,
        margin=dict(l=50, r=20, t=50, b=50),
    )
    st.plotly_chart(fig_sp, use_container_width=True)

    # Chuỗi vận tốc theo pha
    phases_arr = np.linspace(0, 1, 50)
    v_center_recoil = v_kick + v_osc * np.sin(2 * np.pi * phases_arr)
    v_center_binary = abs(v_kick) * 0.65 * np.sin(2 * np.pi * phases_arr)

    fig_vt = go.Figure()
    fig_vt.add_trace(go.Scatter(x=phases_arr, y=v_center_recoil, mode="lines",
        line=dict(color="#a78bfa", width=2), name="Recoil – tâm vạch rộng"))
    fig_vt.add_trace(go.Scatter(x=phases_arr, y=v_center_binary, mode="lines",
        line=dict(color="#fb923c", width=2, dash="dash"), name="Binary – vận tốc BLR"))
    fig_vt.add_hline(y=0, line_dash="dot", line_color="gray")
    fig_vt.update_layout(
        title="Chuỗi thời gian vận tốc theo pha",
        xaxis_title="Pha (1 chu kỳ TDE)", yaxis_title="Vận tốc vạch rộng [km/s]",
        template="plotly_dark", height=300,
        margin=dict(l=50, r=20, t=50, b=50),
    )
    st.plotly_chart(fig_vt, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Recoil – v trung bình", f"{v_kick:.0f} km/s")
        st.metric("Recoil – biên độ dao động", f"±{v_osc:.0f} km/s")
    with col_b:
        st.metric("Tiêu chí phân biệt", "v_mean ≫ 0 → có thể recoil")
        st.caption("⚠️ Đây là tham số mô hình giả định, không phải số đo thực tế.")

# ─── Tab 4: MC results ────────────────────────────────────────────────────────
with tab4:
    st.subheader("Kết quả thí nghiệm Monte Carlo")
    mc_path = Path(__file__).parent.parent / "data" / "processed" / "mc_results.csv"
    if mc_path.exists():
        df_mc = pd.read_csv(mc_path)
        summary = df_mc.groupby("jitter_ratio")[["ls_detected", "peak_detected"]].mean().reset_index()

        fig_mc = go.Figure()
        fig_mc.add_trace(go.Scatter(
            x=summary["jitter_ratio"], y=summary["ls_detected"] * 100,
            mode="lines+markers", name="Lomb-Scargle (FAP<0.01)",
            line=dict(color="#38bdf8", width=2.5), marker=dict(size=8)
        ))
        fig_mc.add_trace(go.Scatter(
            x=summary["jitter_ratio"], y=summary["peak_detected"] * 100,
            mode="lines+markers", name="Phương pháp theo đỉnh",
            line=dict(color="#fb923c", width=2.5, dash="dash"), marker=dict(size=8)
        ))
        fig_mc.add_hline(y=50, line_dash="dot", line_color="gray",
                          annotation_text="50% threshold")
        fig_mc.update_layout(
            title="Tỉ lệ phát hiện (%) vs Mức độ hỗn loạn chu kỳ (σ_jitter / T₀)",
            xaxis_title="σ_jitter / T₀", yaxis_title="Tỉ lệ phát hiện (%)",
            yaxis_range=[0, 105], template="plotly_dark", height=420,
            margin=dict(l=50, r=20, t=60, b=50),
        )
        st.plotly_chart(fig_mc, use_container_width=True)

        st.markdown("**Bảng tóm tắt:**")
        st.dataframe(
            summary.rename(columns={
                "jitter_ratio": "σ/T₀",
                "ls_detected":  "LS detection rate",
                "peak_detected":"Peak detection rate",
            }).style.format({"σ/T₀": "{:.2f}", "LS detection rate": "{:.1%}", "Peak detection rate": "{:.1%}"}),
            use_container_width=True,
        )
    else:
        st.info(
            "Chưa có kết quả Monte Carlo.\n\n"
            "Chạy lệnh sau để sinh dữ liệu:\n"
            "```bash\ncd src\npython experiments.py\n```"
        )
        st.markdown("Sau khi chạy xong (~5-10 phút), reload trang này để xem kết quả.")

# ── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="text-align:center; color:#475569; font-size:0.8rem;">
  Recoiling SMBH Framework | NASA Space Apps 2026 | Đây là <b>framework kiểm tra pipeline</b>,
  không phải xác nhận quan sát. Mọi tham số là giả định mô hình.
</div>
""", unsafe_allow_html=True)
