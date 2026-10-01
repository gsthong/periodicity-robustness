"""
experiments.py – Module F: Thí nghiệm Monte Carlo & Null Hypothesis Test (RQ1)
==============================================================================
Nâng cấp toàn diện cho RQ1 theo chuẩn khoa học:
  1. Giới hạn dải jitter vật lý: sigma_jitter / T0 in [0.0, 0.50] (11 mốc).
  2. Tiêu chí phát hiện đúng (True Recovery):
     - Lomb-Scargle: FAP < 0.01 VÀ sai số chu kỳ |P_est - T0| / T0 <= 15%.
     - Peak method: >= 3 đỉnh VÀ sai số chu kỳ |P_peak - T0| / T0 <= 15%.
  3. Thí nghiệm Null Hypothesis (đo False Alarm Rate):
     - Null 1: Nhiễu đỏ (Timmer & Koenig 1995, beta=2.0).
     - Null 2: Bùng sáng ngẫu nhiên không có chu kỳ (Poisson/Uniform).
  4. Khoảng tin cậy Wilson 95% cho tỉ lệ phát hiện và phân vị 16-84% cho sai số.
  5. Neo điểm chuẩn thực nghiệm: eRO-QPE1 (0.178), eRO-QPE2 (0.016), ASASSN-14ko (0.019).

Chạy: python src/experiments.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from scipy.interpolate import interp1d
from scipy.ndimage import uniform_filter1d

import sys
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from simulate import (
    ztf_like_cadence,
    make_flare_times,
    make_random_flare_times,
    simulate_lightcurve,
    timmer_koenig,
    make_mc_grid,
)
from detect import (
    lomb_scargle_detect,
    find_flare_peaks,
    peak_based_period,
)

# ── Tham số thí nghiệm ──────────────────────────────────────────────────────
MC_PARAMS = dict(
    T0             = 100.0,   # chu kỳ danh định [ngày]
    n_flares       = 6,       # số bùng sáng trong cửa sổ quan sát
    n_realizations = 200,     # số lần lặp cho mỗi mức jitter
    duration       = 1000.0,  # tổng thời gian quan sát [ngày]
    noise_sigma    = 0.10,    # nhiễu trắc lượng tương đối
)

# Giới hạn vật lý sigma / T0 <= 0.50
JITTER_RATIOS = np.linspace(0.0, 0.50, 11)
PERIOD_TOLERANCE = 0.15  # Tiêu chí: tìm đúng trong sai số 15% của T0

OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Khoảng tin cậy Wilson 95% ───────────────────────────────────────────────
def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Tính Wilson score interval cho tỉ lệ p = k / n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    z = 1.95996  # 95% confidence
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p)) / n + (z ** 2) / (4.0 * (n ** 2)))) / denom
    return max(0.0, center - half), min(1.0, center + half)


# ── Hàm phân tích một light curve ───────────────────────────────────────────
def analyze_lightcurve(
    t_obs: np.ndarray,
    flux: np.ndarray,
    flux_e: np.ndarray,
    T0: float,
    tol_frac: float = PERIOD_TOLERANCE,
) -> dict:
    """Chạy cả hai phương pháp và kiểm tra tiêu chí phát hiện thực sự."""
    # 1. Lomb-Scargle
    ls_res = lomb_scargle_detect(
        t_obs, flux, flux_e,
        p_min=T0 * 0.3, p_max=T0 * 3.0,
        fap_method="baluev",
        fap_thresh=0.01,
    )
    ls_period = ls_res["best_period"]
    ls_period_err = abs(ls_period - T0) / T0
    # Tiêu chí phát hiện đúng: FAP < 0.01 VÀ chu kỳ nằm trong sai số 15%
    ls_true_detect = bool((ls_res["fap"] < 0.01) and (ls_period_err <= tol_frac))

    # 2. Peak-finding
    if len(t_obs) > 10:
        t_uniform = np.linspace(t_obs[0], t_obs[-1], len(t_obs))
        flux_interp = interp1d(t_obs, flux, kind='linear', fill_value='extrapolate')(t_uniform)
        smooth_n = max(3, int(T0 * 0.15 / np.median(np.diff(t_obs))))
        flux_smooth = uniform_filter1d(flux_interp, size=smooth_n)
        peaks = find_flare_peaks(
            t_uniform, flux_smooth,
            prominence=0.25,
            distance_days=T0 * 0.45,
        )
    else:
        peaks = np.array([])

    P_peak, P_std = peak_based_period(peaks)

    if len(peaks) >= 3 and not np.isnan(P_peak):
        peak_err = abs(P_peak - T0) / T0
        peak_true_detect = bool(peak_err <= tol_frac)
    else:
        peak_true_detect = False
        peak_err = np.nan

    return dict(
        ls_detected     = ls_true_detect,
        ls_period       = ls_period,
        ls_period_err   = ls_period_err,
        ls_fap          = ls_res["fap"],
        peak_detected   = peak_true_detect,
        peak_period     = P_peak,
        peak_period_err = peak_err,
        n_peaks         = len(peaks),
    )


# ── Thí nghiệm Null Hypothesis ──────────────────────────────────────────────
def run_null_tests(n_null: int = 300) -> pd.DataFrame:
    """
    Đo tỉ lệ False Alarm Rate (báo động giả) trên:
      1. Nhiễu đỏ thuần tuý (Timmer & Koenig 1995, beta=2.0)
      2. Bùng sáng ngẫu nhiên không có chu kỳ (Poisson/Uniform)
    """
    print(f"\n--> Chạy kiểm định Null Hypothesis ({n_null} realizations mỗi loại)...")
    t0_ref = MC_PARAMS["T0"]
    duration = MC_PARAMS["duration"]
    noise_sigma = MC_PARAMS["noise_sigma"]

    null_results = []

    # 1. Null Test 1: Pure Red Noise
    for i in range(n_null):
        rng = np.random.default_rng(seed=50000 + i)
        t_obs = ztf_like_cadence(duration=duration, rng=rng)
        
        # Red noise spectrum
        rn = timmer_koenig(n=len(t_obs), dt=duration/len(t_obs), beta=2.0, rng=rng)
        rn_flux = 0.5 * (rn - rn.min()) / (rn.max() - rn.min())  # scale 0 to 0.5
        noise = rng.normal(0.0, noise_sigma, len(t_obs))
        flux = rn_flux + noise
        flux_e = np.full_like(t_obs, noise_sigma)

        res = analyze_lightcurve(t_obs, flux, flux_e, T0=t0_ref)
        null_results.append({
            "test_type": "red_noise",
            "realization_id": i,
            "ls_fap_under_01": bool(res["ls_fap"] < 0.01),
            "ls_claimed_detection": bool(res["ls_detected"]),
            "peak_claimed_detection": bool(res["peak_detected"]),
        })

    # 2. Null Test 2: Random Poisson/Uniform flares (no periodicity)
    for i in range(n_null):
        rng = np.random.default_rng(seed=60000 + i)
        t_obs = ztf_like_cadence(duration=duration, rng=rng)
        random_flares = make_random_flare_times(duration=duration, n_flares=MC_PARAMS["n_flares"], min_sep=25.0, rng=rng)
        flux, flux_e = simulate_lightcurve(t_obs, random_flares, noise_sigma=noise_sigma, rng=rng)

        res = analyze_lightcurve(t_obs, flux, flux_e, T0=t0_ref)
        null_results.append({
            "test_type": "random_flares",
            "realization_id": i,
            "ls_fap_under_01": bool(res["ls_fap"] < 0.01),
            "ls_claimed_detection": bool(res["ls_detected"]),
            "peak_claimed_detection": bool(res["peak_detected"]),
        })

    df_null = pd.DataFrame(null_results)
    null_path = OUT_DIR / "null_test_results.csv"
    df_null.to_csv(null_path, index=False)

    summary_null = df_null.groupby("test_type").agg(
        ls_fap_under_01_rate=("ls_fap_under_01", "mean"),
        ls_false_alarm_rate=("ls_claimed_detection", "mean"),
        peak_false_alarm_rate=("peak_claimed_detection", "mean"),
    ).reset_index()

    print("  + Kết quả Null Hypothesis Test:")
    print(summary_null.to_string(index=False))
    return summary_null


# ── Chạy Monte Carlo chính ──────────────────────────────────────────────────
def run_mc() -> pd.DataFrame:
    print(f"\n--> Sinh lưới Monte Carlo với {len(JITTER_RATIOS)} mức jitter (0.0 đến 0.50)...")
    records = make_mc_grid(
        T0=MC_PARAMS["T0"],
        n_flares=MC_PARAMS["n_flares"],
        jitter_ratios=JITTER_RATIOS,
        n_realizations=MC_PARAMS["n_realizations"],
        duration=MC_PARAMS["duration"],
        noise_sigma=MC_PARAMS["noise_sigma"],
    )
    print(f"Tổng số lần mô phỏng: {len(records)}")

    results = []
    for rec in tqdm(records, desc="Monte Carlo RQ1"):
        res = analyze_lightcurve(
            rec["t_obs"], rec["flux"], rec["flux_e"],
            T0=rec["T0"], tol_frac=PERIOD_TOLERANCE
        )
        res["jitter_ratio"] = rec["jitter_ratio"]
        res["realization_id"] = rec["realization_id"]
        results.append(res)

    df = pd.DataFrame(results)
    out_path = OUT_DIR / "mc_results.csv"
    df.to_csv(out_path, index=False)
    print(f"  + Đã lưu dữ liệu Monte Carlo -> {out_path}")
    return df


# ── Vẽ hình chính (Publication Quality) ──────────────────────────────────────
def plot_results(df: pd.DataFrame, df_null: pd.DataFrame) -> None:
    # 1. Tính tỉ lệ và khoảng tin cậy Wilson 95%
    rows = []
    for jr, group in df.groupby("jitter_ratio"):
        n = len(group)
        k_ls = group["ls_detected"].sum()
        k_pk = group["peak_detected"].sum()
        
        ls_lo, ls_hi = wilson_interval(k_ls, n)
        pk_lo, pk_hi = wilson_interval(k_pk, n)
        
        rows.append({
            "jitter_ratio": jr,
            "ls_rate": k_ls / n,
            "ls_ci_low": ls_lo,
            "ls_ci_high": ls_hi,
            "peak_rate": k_pk / n,
            "peak_ci_low": pk_lo,
            "peak_ci_high": pk_hi,
            "ls_err_p50": group["ls_period_err"].median(),
            "ls_err_p16": group["ls_period_err"].quantile(0.16),
            "ls_err_p84": group["ls_period_err"].quantile(0.84),
            "peak_err_p50": group["peak_period_err"].median(),
            "peak_err_p16": group["peak_period_err"].quantile(0.16),
            "peak_err_p84": group["peak_period_err"].quantile(0.84),
        })
    summary = pd.DataFrame(rows)

    # Lấy False alarm rate từ Null test
    rn_ls_far = df_null.loc[df_null["test_type"] == "red_noise", "ls_false_alarm_rate"].values[0]
    rf_ls_far = df_null.loc[df_null["test_type"] == "random_flares", "ls_false_alarm_rate"].values[0]

    # --- HÌNH 1: Tỉ lệ phát hiện đúng vs Jitter ---
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=200)

    # Shaded Wilson CI
    ax.fill_between(summary["jitter_ratio"], summary["ls_ci_low"] * 100, summary["ls_ci_high"] * 100,
                    color="#2196F3", alpha=0.15, label="LS 95% Wilson CI")
    ax.fill_between(summary["jitter_ratio"], summary["peak_ci_low"] * 100, summary["peak_ci_high"] * 100,
                    color="#E65100", alpha=0.15, label="Peak 95% Wilson CI")

    # Lines
    ax.plot(summary["jitter_ratio"], summary["ls_rate"] * 100,
            "o-", color="#1976D2", lw=2.2, ms=6, label="Lomb-Scargle (FAP<0.01 & |ΔP/T₀|≤15%)")
    ax.plot(summary["jitter_ratio"], summary["peak_rate"] * 100,
            "s--", color="#E65100", lw=2.0, ms=6, label="Phương pháp khoảng cách đỉnh (|ΔP/T₀|≤15%)")

    # False alarm levels from Null tests
    ax.axhline(rn_ls_far * 100, color="#78909C", ls=":", lw=1.2,
               label=f"Null 1: Nhiễu đỏ (FAR={rn_ls_far*100:.1f}%)")
    ax.axhline(rf_ls_far * 100, color="#B0BEC5", ls="-.", lw=1.2,
               label=f"Null 2: Flares ngẫu nhiên (FAR={rf_ls_far*100:.1f}%)")

    # 50% Threshold line
    ax.axhline(50, color="#9E9E9E", ls="--", lw=1.0, alpha=0.8)

    # Real astrophysical benchmarks
    ax.axvline(0.016, color="#4CAF50", ls=":", lw=1.5, alpha=0.8)
    ax.text(0.018, 18, "eRO-QPE2\n(0.016)", color="#2E7D32", fontsize=8.5, fontweight="bold")

    ax.axvline(0.019, color="#00838F", ls=":", lw=1.5, alpha=0.8)
    ax.text(0.024, 75, "ASASSN-14ko\n(0.019)", color="#006064", fontsize=8.5, fontweight="bold")

    ax.axvline(0.178, color="#C2185B", ls=":", lw=1.5, alpha=0.8)
    ax.text(0.182, 35, "eRO-QPE1 (Chaotic)\n(0.178)", color="#880E4F", fontsize=8.5, fontweight="bold")

    ax.set_xlabel(r"Mức độ hỗn loạn chu kỳ $\sigma_{\rm jitter} / T_0$", fontsize=11, fontweight="bold")
    ax.set_ylabel("Tỉ lệ phục hồi chu kỳ đúng (%)", fontsize=11, fontweight="bold")
    ax.set_title("Giới hạn phục hồi chu kỳ của Repeating TDE dưới Cadence ZTF\n(Tiêu chí: FAP < 0.01 & |P - T₀|/T₀ ≤ 15%, N=200/point)", fontsize=11)
    ax.set_xlim(0.0, 0.50)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right", framealpha=0.92)

    plt.tight_layout()
    fig1_path = OUT_DIR / "detection_rate_vs_jitter.png"
    plt.savefig(fig1_path)
    print(f"  + Đã lưu hình RQ1 chính -> {fig1_path}")
    plt.close()

    # --- HÌNH 2: Độ chính xác chu kỳ (Median & 16-84%) ---
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)

    ax.fill_between(summary["jitter_ratio"], summary["ls_err_p16"] * 100, summary["ls_err_p84"] * 100,
                    color="#2196F3", alpha=0.2, label="LS (16% - 84% phân vị)")
    ax.plot(summary["jitter_ratio"], summary["ls_err_p50"] * 100,
            "o-", color="#1976D2", lw=2, ms=6, label="LS (Median sai số)")

    ax.fill_between(summary["jitter_ratio"], summary["peak_err_p16"] * 100, summary["peak_err_p84"] * 100,
                    color="#E65100", alpha=0.2, label="Peak (16% - 84% phân vị)")
    ax.plot(summary["jitter_ratio"], summary["peak_err_p50"] * 100,
            "s--", color="#E65100", lw=2, ms=6, label="Peak (Median sai số)")

    ax.axhline(15, color="#D32F2F", ls="--", lw=1.2, label="Ngưỡng sai số 15%")
    ax.set_xlabel(r"$\sigma_{\rm jitter} / T_0$", fontsize=11, fontweight="bold")
    ax.set_ylabel(r"Sai số ước lượng chu kỳ $|P - T_0| / T_0$ (%)", fontsize=11, fontweight="bold")
    ax.set_title("Độ chính xác phục hồi chu kỳ theo mức độ jitter", fontsize=11)
    ax.set_xlim(0.0, 0.50)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    fig2_path = OUT_DIR / "period_accuracy_vs_jitter.png"
    plt.savefig(fig2_path)
    print(f"  + Đã lưu hình sai số chu kỳ -> {fig2_path}")
    plt.close()


if __name__ == "__main__":
    df_null = run_null_tests(n_null=300)
    df_mc = run_mc()
    plot_results(df_mc, df_null)
    print("\n=== HOÀN TẤT THÍ NGHIỆM RQ1! ===")
