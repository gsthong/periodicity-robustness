"""
simulate.py – Module B+C: Sinh light curve và phổ giả

Bao gồm:
  - Hàm sinh bùng sáng đơn (flare profile)
  - Sinh thời điểm bùng sáng với jitter + drift
  - Sinh toàn bộ light curve
  - Lịch quan sát giống ZTF (cadence)
"""

import numpy as np
from typing import Optional


# ── Lịch quan sát (Cadence) ─────────────────────────────────────────────────

def ztf_like_cadence(
    duration: float = 900.0,
    step: float = 3.0,
    drop_frac: float = 0.30,
    season_start: float = 200.0,
    season_end: float = 280.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Tạo lịch quan sát giả tương tự ZTF.

    Parameters
    ----------
    duration    : tổng thời gian [ngày]
    step        : khoảng cách cơ bản giữa các điểm [ngày]
    drop_frac   : tỉ lệ điểm bị bỏ ngẫu nhiên (mây, kỹ thuật)
    season_start: ngày bắt đầu khoảng trống theo mùa (DOY)
    season_end  : ngày kết thúc khoảng trống theo mùa (DOY)
    rng         : numpy random Generator (tái lập được)

    Returns
    -------
    t_obs : np.ndarray – thời điểm quan sát [ngày], tăng dần
    """
    rng = rng or np.random.default_rng(42)
    n = int(duration / step)
    t = np.arange(n, dtype=float) * step + rng.uniform(-0.5, 0.5, n)

    # Khoảng trống theo mùa (Mặt Trời che)
    doy = t % 365.25
    season_mask = (doy > season_start) & (doy < season_end)

    # Bỏ ngẫu nhiên
    keep = (~season_mask) & (rng.random(n) > drop_frac)
    return np.sort(t[keep])


def real_cadence_from_ztf(t_ztf: np.ndarray) -> np.ndarray:
    """
    Dùng thời điểm quan sát thật từ ZTF thay vì cadence giả.
    Chuyển về gốc t=0.

    Parameters
    ----------
    t_ztf : mảng MJD từ ZTF (sau khi tải bằng real_data.py)
    """
    t = np.sort(np.asarray(t_ztf, dtype=float))
    return t - t[0]


# ── Profile bùng sáng đơn ───────────────────────────────────────────────────

def flare_profile(
    t: np.ndarray,
    t0: float,
    amp: float,
    t_rise: float = 3.0,
    t_decay: float = 15.0,
) -> np.ndarray:
    """
    Dạng bùng sáng đơn: tăng Gaussian, giảm mũ.

    Parameters
    ----------
    t       : mảng thời gian [ngày]
    t0      : thời điểm đỉnh [ngày]
    amp     : biên độ [flux đơn vị tuỳ ý]
    t_rise  : thang thời gian tăng [ngày]
    t_decay : thang thời gian giảm [ngày]
    """
    dt = t - t0
    rise  = amp * np.exp(-0.5 * (dt / t_rise) ** 2)
    decay = amp * np.exp(-dt / t_decay)
    return np.where(dt < 0, rise, decay)


# ── Thời điểm bùng sáng với jitter + drift ─────────────────────────────────

def make_flare_times(
    T0: float,
    n_flares: int,
    jitter_sigma: float = 0.0,
    drift: float = 0.0,
    t_start: float = 0.0,
    mode: str = "cumulative",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sinh n_flares thời điểm bùng sáng với jitter vật lý.

    Parameters
    ----------
    T0           : chu kỳ danh định [ngày]
    n_flares     : số bùng sáng
    jitter_sigma : độ lệch chuẩn jitter ngẫu nhiên mỗi vòng [ngày]
    drift        : thay đổi tỉ lệ chu kỳ mỗi vòng (Pdot tương đối)
    t_start      : thời điểm bùng sáng đầu tiên [ngày]
    mode         : 'cumulative' (t_n = t_{n-1} + T0 + eps) hoặc 'fixed' (t_n = n*T0 + eps)
    rng          : numpy random Generator

    Returns
    -------
    flare_times : np.ndarray [ngày], đảm bảo đơn điệu tăng ngặt
    """
    rng = rng or np.random.default_rng(0)
    if mode == "fixed":
        # Dao động quanh lịch cố định: t_n = t_start + n*T0 + 0.5*drift*T0*n^2 + eps
        n = np.arange(n_flares)
        t_ideal = t_start + n * T0 + 0.5 * drift * T0 * (n ** 2)
        noise = rng.normal(0.0, jitter_sigma, n_flares)
        # Cắt cụt để không đảo lộn thứ tự (t_n > t_{n-1} + 10d)
        times = t_ideal + noise
        times = np.maximum.accumulate(times)
        return times
    else:
        # Tích luỹ (Random walk): khoảng cách mỗi vòng bị xáo trộn
        periods = T0 * (1.0 + drift * np.arange(n_flares))
        if jitter_sigma > 0:
            # Cắt cụt phân phối Gauss để chu kỳ luôn dương (> 0.2*T0)
            periods += np.clip(rng.normal(0.0, jitter_sigma, n_flares), -0.8 * T0, 2.0 * T0)
            periods = np.clip(periods, T0 * 0.2, None)
        return t_start + np.cumsum(periods)


def make_random_flare_times(
    duration: float,
    n_flares: int,
    min_sep: float = 15.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sinh n_flares bùng sáng ngẫu nhiên không có chu kỳ (Null hypothesis 2).
    """
    rng = rng or np.random.default_rng(0)
    times = []
    attempts = 0
    while len(times) < n_flares and attempts < 10000:
        attempts += 1
        t = rng.uniform(30.0, duration - 30.0)
        if all(abs(t - existing) >= min_sep for existing in times):
            times.append(t)
    times.sort()
    return np.array(times)


def timmer_koenig(
    n: int,
    dt: float,
    beta: float = 2.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sinh chuỗi nhiễu đỏ power-law P(f) ~ f^-beta (Timmer & Koenig 1995).
    Dùng cho Null hypothesis 1 (Red noise, hoàn toàn không có chu kỳ).
    """
    rng = rng or np.random.default_rng(0)
    freqs = np.fft.rfftfreq(n, dt)[1:]
    amp = freqs ** (-beta / 2.0)
    real_part = rng.normal(size=freqs.size) * amp
    imag_part = rng.normal(size=freqs.size) * amp
    spec = np.concatenate([[0.0], real_part + 1j * imag_part])
    x = np.fft.irfft(spec, n)
    std = x.std()
    return (x - x.mean()) / (std if std > 0 else 1.0)


# ── Light curve tổng hợp ────────────────────────────────────────────────────

def simulate_lightcurve(
    t_obs: np.ndarray,
    flare_times: np.ndarray,
    amps: Optional[np.ndarray] = None,
    t_rise: float = 3.0,
    t_decay: float = 15.0,
    noise_sigma: float = 0.05,
    baseline: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Tổng hợp light curve từ nhiều bùng sáng + nhiễu Gauss.

    Parameters
    ----------
    t_obs       : thời điểm quan sát [ngày]
    flare_times : thời điểm đỉnh từng bùng sáng [ngày]
    amps        : biên độ từng bùng sáng; None → tất cả = 1.0
    t_rise      : thang thời gian tăng [ngày]
    t_decay     : thang thời gian giảm [ngày]
    noise_sigma : độ lệch chuẩn nhiễu photometric
    baseline    : nền phẳng (flux nền của thiên hà chủ)
    rng         : numpy random Generator

    Returns
    -------
    flux   : flux tổng hợp tại t_obs
    flux_e : sai số photometric (noise_sigma, đồng nhất)
    """
    rng = rng or np.random.default_rng(1)
    if amps is None:
        amps = np.ones(len(flare_times))

    flux = np.full_like(t_obs, baseline, dtype=float)
    for tf, a in zip(flare_times, amps):
        flux += flare_profile(t_obs, tf, a, t_rise, t_decay)

    noise = rng.normal(0.0, noise_sigma, t_obs.size)
    flux_e = np.full_like(t_obs, noise_sigma)
    return flux + noise, flux_e


# ── Tiện ích: tạo tập tham số Monte Carlo ───────────────────────────────────

def make_mc_grid(
    T0: float = 100.0,
    n_flares: int = 10,
    jitter_ratios: Optional[np.ndarray] = None,
    n_realizations: int = 200,
    duration: float = 1200.0,
    noise_sigma: float = 0.05,
) -> list[dict]:
    """
    Tạo danh sách tham số cho thí nghiệm Monte Carlo (dùng trong experiments.py).

    Trả về list of dict với các key:
      jitter_ratio, realization_id, T0, jitter_sigma, flare_times, t_obs, flux, flux_e
    """
    if jitter_ratios is None:
        jitter_ratios = np.linspace(0.0, 0.5, 11)

    records = []
    for jr in jitter_ratios:
        jitter_sigma = jr * T0
        for i in range(n_realizations):
            rng_ft = np.random.default_rng(seed=int(jr * 1000) + i)
            rng_lc = np.random.default_rng(seed=int(jr * 1000) + i + 10000)
            rng_cad = np.random.default_rng(seed=int(jr * 1000) + i + 20000)

            flare_times = make_flare_times(
                T0, n_flares, jitter_sigma, rng=rng_ft
            )
            t_obs = ztf_like_cadence(duration=duration, rng=rng_cad)
            flux, flux_e = simulate_lightcurve(
                t_obs, flare_times,
                noise_sigma=noise_sigma, rng=rng_lc
            )
            records.append(dict(
                jitter_ratio=jr,
                realization_id=i,
                T0=T0,
                jitter_sigma=jitter_sigma,
                flare_times=flare_times,
                t_obs=t_obs,
                flux=flux,
                flux_e=flux_e,
            ))
    return records


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(99)
    T0 = 100.0
    n_flares = 8
    jitter_sigma = 5.0

    t_obs = ztf_like_cadence(duration=900.0, rng=rng)
    flare_times = make_flare_times(T0, n_flares, jitter_sigma, rng=rng)
    flux, flux_e = simulate_lightcurve(t_obs, flare_times, rng=rng)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.errorbar(t_obs, flux, yerr=flux_e, fmt=".k", ms=3, alpha=0.6, label="ZTF-like obs")
    for tf in flare_times:
        ax.axvline(tf, color="red", lw=0.8, alpha=0.4)
    ax.set_xlabel("Thời gian [ngày]")
    ax.set_ylabel("Flux [tuỳ ý]")
    ax.set_title(f"Light curve giả – T0={T0}d, jitter={jitter_sigma}d")
    ax.legend()
    plt.tight_layout()
    plt.savefig("../data/processed/simulate_test.png", dpi=150)
    print("Saved simulate_test.png")
