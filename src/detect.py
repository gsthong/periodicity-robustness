"""
detect.py – Module D: Phát hiện chu kỳ (trọng tâm RQ1)

Bao gồm:
  - Lomb-Scargle + ngưỡng FAP
  - Tìm đỉnh bùng sáng
  - Phân tích O–C (Observed minus Calculated)
  - Phase Dispersion Minimization (PDM) đơn giản
"""

import numpy as np
from astropy.timeseries import LombScargle
from scipy.signal import find_peaks
from typing import Optional


# ── Lomb-Scargle ─────────────────────────────────────────────────────────────

def lomb_scargle_detect(
    t: np.ndarray,
    y: np.ndarray,
    dy: Optional[np.ndarray] = None,
    p_min: float = 10.0,
    p_max: float = 500.0,
    samples_per_peak: int = 10,
    fap_method: str = "bootstrap",
    fap_thresh: float = 0.01,
    n_bootstrap: int = 1000,
) -> dict:
    """
    Chạy Lomb-Scargle và trả về kết quả phát hiện.

    Parameters
    ----------
    t, y, dy     : thời gian, flux, sai số (None → đồng nhất)
    p_min, p_max : dải chu kỳ tìm kiếm [ngày]
    fap_thresh   : ngưỡng False Alarm Probability để coi là phát hiện
    fap_method   : 'bootstrap' | 'baluev' | 'davies'

    Returns
    -------
    dict với các key:
      best_period, best_power, fap, detected, freq, power
    """
    ls = LombScargle(t, y, dy)
    freq, power = ls.autopower(
        minimum_frequency=1.0 / p_max,
        maximum_frequency=1.0 / p_min,
        samples_per_peak=samples_per_peak,
    )
    best_idx = np.argmax(power)
    best_power = power[best_idx]
    best_period = 1.0 / freq[best_idx]

    fap = ls.false_alarm_probability(
        best_power,
        method=fap_method,
        minimum_frequency=1.0 / p_max,
        maximum_frequency=1.0 / p_min,
        method_kwds={"n_bootstraps": n_bootstrap} if fap_method == "bootstrap" else {},
    )

    return dict(
        best_period=best_period,
        best_power=best_power,
        fap=float(fap),
        detected=bool(fap < fap_thresh),
        freq=freq,
        power=power,
    )


# ── Tìm đỉnh bùng sáng ──────────────────────────────────────────────────────

def find_flare_peaks(
    t: np.ndarray,
    y: np.ndarray,
    prominence: float = 0.3,
    distance_days: float = 10.0,
    dt_typical: Optional[float] = None,
) -> np.ndarray:
    """
    Tìm vị trí đỉnh bùng sáng trong light curve.

    Parameters
    ----------
    t              : thời gian quan sát [ngày]
    y              : flux
    prominence     : độ nổi bật tối thiểu
    distance_days  : khoảng cách tối thiểu giữa hai đỉnh [ngày]
    dt_typical     : bước thời gian điển hình [ngày]; tự tính nếu None

    Returns
    -------
    peak_times : thời điểm các đỉnh bùng sáng [ngày]
    """
    if dt_typical is None:
        dt_typical = np.median(np.diff(t))
    distance_pts = max(1, int(distance_days / dt_typical))
    idx, props = find_peaks(y, prominence=prominence, distance=distance_pts)
    return t[idx]


# ── Phân tích O–C ────────────────────────────────────────────────────────────

def o_minus_c(
    peak_times: np.ndarray,
    P: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Tính đồ thị O–C (Observed minus Calculated).

    Nếu chu kỳ ổn định: O–C phẳng.
    Nếu chu kỳ trôi dần: O–C cong (parabola).
    Nếu hỗn loạn: O–C tán xạ ngẫu nhiên.

    Parameters
    ----------
    peak_times : mảng thời điểm đỉnh quan sát [ngày]
    P          : chu kỳ giả định [ngày]

    Returns
    -------
    epoch : số vòng (E)
    omc   : O–C [ngày]
    """
    t0 = peak_times[0]
    epoch = np.round((peak_times - t0) / P).astype(int)
    calculated = t0 + epoch * P
    omc = peak_times - calculated
    return epoch, omc


def omc_scatter(peak_times: np.ndarray, P: float) -> float:
    """
    Đo độ phân tán O–C (RMS, ngày).
    Chu kỳ ổn định → giá trị nhỏ; hỗn loạn → giá trị lớn.
    """
    _, omc = o_minus_c(peak_times, P)
    return float(np.sqrt(np.mean(omc**2)))


# ── Phương pháp theo đỉnh: ước lượng chu kỳ ────────────────────────────────

def peak_based_period(
    peak_times: np.ndarray,
) -> tuple[float, float]:
    """
    Ước lượng chu kỳ từ khoảng cách giữa các đỉnh.

    Returns
    -------
    P_med  : trung vị khoảng cách đỉnh [ngày]
    P_std  : độ lệch chuẩn [ngày]
    """
    if len(peak_times) < 2:
        return np.nan, np.nan
    diffs = np.diff(peak_times)
    return float(np.median(diffs)), float(np.std(diffs))


# ── Phase Dispersion Minimization (PDM) ─────────────────────────────────────

def pdm(
    t: np.ndarray,
    y: np.ndarray,
    periods: np.ndarray,
    n_bins: int = 10,
) -> np.ndarray:
    """
    Phase Dispersion Minimization đơn giản (Stellingwerf 1978).

    Parameters
    ----------
    t       : thời gian [ngày]
    y       : flux
    periods : mảng chu kỳ cần thử [ngày]
    n_bins  : số bin pha

    Returns
    -------
    theta : mảng thống kê PDM (nhỏ hơn = chu kỳ tốt hơn)
    """
    var_total = np.var(y)
    theta = np.zeros(len(periods))
    bins = np.linspace(0, 1, n_bins + 1)

    for i, P in enumerate(periods):
        phase = (t % P) / P
        bin_vars = []
        for j in range(n_bins):
            mask = (phase >= bins[j]) & (phase < bins[j + 1])
            if mask.sum() > 1:
                bin_vars.append(np.var(y[mask]))
        if bin_vars and var_total > 0:
            theta[i] = np.mean(bin_vars) / var_total
        else:
            theta[i] = 1.0

    return theta


# ── Wrapper phát hiện tổng hợp ───────────────────────────────────────────────

def detect_all(
    t: np.ndarray,
    y: np.ndarray,
    dy: Optional[np.ndarray] = None,
    p_min: float = 20.0,
    p_max: float = 400.0,
    peak_prominence: float = 0.3,
) -> dict:
    """
    Chạy cả ba phương pháp và trả về kết quả tổng hợp.

    Returns
    -------
    dict với các key:
      ls      : kết quả Lomb-Scargle
      peaks   : thời điểm đỉnh
      P_peak  : chu kỳ ước lượng từ đỉnh, P_peak_std
      omc     : (epoch, omc_arr) nếu đủ đỉnh
      omc_rms : RMS O–C [ngày]
    """
    result = {}

    # Lomb-Scargle
    ls_res = lomb_scargle_detect(t, y, dy, p_min=p_min, p_max=p_max)
    result["ls"] = ls_res

    # Tìm đỉnh
    peaks = find_flare_peaks(t, y, prominence=peak_prominence)
    result["peaks"] = peaks

    # Chu kỳ từ đỉnh
    P_peak, P_std = peak_based_period(peaks)
    result["P_peak"] = P_peak
    result["P_peak_std"] = P_std

    # O–C nếu đủ đỉnh
    if len(peaks) >= 3 and not np.isnan(P_peak):
        epoch, omc = o_minus_c(peaks, P_peak)
        result["omc"] = (epoch, omc)
        result["omc_rms"] = omc_scatter(peaks, P_peak)
    else:
        result["omc"] = None
        result["omc_rms"] = np.nan

    return result


def fit_ephemeris(
    peak_times: np.ndarray,
    P0: float,
) -> tuple[np.ndarray, float]:
    """
    Khớp mô hình ephemeris bậc hai theo Payne et al. 2021:
    t_n = t0 + n*P + 0.5*Pdot*P*n^2

    Parameters
    ----------
    peak_times : mảng thời điểm đỉnh [ngày]
    P0         : chu kỳ khởi tạo [ngày]

    Returns
    -------
    params : np.ndarray [t0, P, Pdot] (Pdot không thứ nguyên)
    rms    : độ lệch chuẩn phần dư O-C [ngày]
    """
    from scipy.optimize import least_squares
    if len(peak_times) < 3:
        return np.array([peak_times[0], P0, 0.0]), np.nan

    n = np.round((peak_times - peak_times[0]) / P0)

    def resid(p):
        t0, P, Pdot = p
        model = t0 + n * P + 0.5 * Pdot * P * (n ** 2)
        return peak_times - model

    init_p = [float(peak_times[0]), float(P0), 0.0]
    res = least_squares(resid, init_p)
    rms = float(np.sqrt(np.mean(res.fun ** 2)))
    return res.x, rms



if __name__ == "__main__":
    # Kiểm tra nhanh
    from simulate import ztf_like_cadence, make_flare_times, simulate_lightcurve
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(7)
    T0, n_fl, jit = 100.0, 8, 5.0
    t_obs = ztf_like_cadence(duration=900.0, rng=rng)
    ft = make_flare_times(T0, n_fl, jit, rng=rng)
    flux, flux_e = simulate_lightcurve(t_obs, ft, rng=rng)

    res = detect_all(t_obs, flux, flux_e)
    print(f"LS best period : {res['ls']['best_period']:.1f} d  FAP={res['ls']['fap']:.3e}  detected={res['ls']['detected']}")
    print(f"Peak period    : {res['P_peak']:.1f} ± {res['P_peak_std']:.1f} d")
    print(f"O-C RMS        : {res['omc_rms']:.2f} d")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(res["ls"]["freq"], res["ls"]["power"], lw=0.8)
    axes[0].axvline(1/T0, color="r", ls="--", label=f"True T0={T0}d")
    axes[0].set_xlabel("Tần số [1/ngày]"); axes[0].set_ylabel("Power"); axes[0].legend()
    axes[0].set_title("Lomb-Scargle")

    if res["omc"] is not None:
        ep, omc = res["omc"]
        axes[1].plot(ep, omc, "o-", ms=6)
        axes[1].axhline(0, color="k", lw=0.5)
        axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("O–C [ngày]")
        axes[1].set_title("O–C diagram")

    plt.tight_layout()
    plt.savefig("../data/processed/detect_test.png", dpi=150)
    print("Saved detect_test.png")
