"""
spectra.py – Module E: Phổ giả và "ảo ảnh hố đen đôi" (RQ2)

Bao gồm:
  - Sinh phổ giả quanh Hα với hai thành phần Gauss
  - Fit hai Gauss
  - Phân tích chuỗi thời gian vận tốc → phân biệt recoil vs binary SMBH
"""

import numpy as np
from astropy.modeling import models, fitting
from typing import Optional


# ── Hằng số ─────────────────────────────────────────────────────────────────
C_KMS = 299792.458       # km/s
HA_ANGSTROM = 6562.8    # Hα [Å]
OIII_ANGSTROM = 5006.84 # [O III] λ5007 [Å]


# ── Chuyển đổi bước sóng ↔ vận tốc ─────────────────────────────────────────

def wave_to_vel(wave: np.ndarray, lam0: float = HA_ANGSTROM) -> np.ndarray:
    """Chuyển bước sóng [Å] sang vận tốc [km/s] (không tương đối tính)."""
    return C_KMS * (wave - lam0) / lam0


def vel_to_wave(vel: np.ndarray, lam0: float = HA_ANGSTROM) -> np.ndarray:
    """Chuyển vận tốc [km/s] sang bước sóng [Å]."""
    return lam0 * (1 + vel / C_KMS)


# ── Sinh phổ giả ─────────────────────────────────────────────────────────────

def fake_spectrum(
    vel: np.ndarray,
    v_kick: float = 1500.0,
    v_osc: float = 500.0,
    phase: float = 0.0,
    amp_narrow: float = 1.0,
    amp_broad: float = 0.6,
    sigma_narrow: float = 300.0,
    sigma_broad: float = 700.0,
    continuum: float = 0.05,
    noise: float = 0.03,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Tổng hợp phổ giả (trường hợp recoiling BH).

    Hai thành phần:
      1. Vạch hẹp (NLR thiên hà chủ hoặc vùng phát xạ ngoài): tĩnh tại
         → đỉnh tại v=0 (vận tốc hệ thống thiên hà chủ đã trừ)
      2. Vạch rộng (BLR quanh BH bị đá văng):
         - Dịch Doppler đều: +v_kick [km/s]
         - Dao động ±v_osc theo pha (do dòng khí va chạm / mô hình giả định)

    Parameters
    ----------
    vel          : mảng vận tốc [km/s] so với vận tốc thiên hà chủ
    v_kick       : vận tốc giật lùi tịnh tiến [km/s]
    v_osc        : biên độ dao động vận tốc [km/s] (tham số giả định)
    phase        : pha dao động [0, 1)
    amp_narrow   : biên độ vạch hẹp [đơn vị tuỳ ý]
    amp_broad    : biên độ vạch rộng
    sigma_narrow : độ rộng vạch hẹp [km/s]
    sigma_broad  : độ rộng vạch rộng [km/s]
    continuum    : mức liên tục nền
    noise        : nhiễu Poisson [sigma]
    rng          : numpy random Generator

    Returns
    -------
    flux : flux phổ tổng hợp [đơn vị tuỳ ý]
    """
    rng = rng or np.random.default_rng(3)

    v_broad_center = v_kick + v_osc * np.sin(2 * np.pi * phase)

    # Hai vạch Gauss + nền phẳng
    narrow = amp_narrow * np.exp(-0.5 * ((vel - 0.0) / sigma_narrow) ** 2)
    broad  = amp_broad  * np.exp(-0.5 * ((vel - v_broad_center) / sigma_broad) ** 2)

    flux = continuum + narrow + broad + rng.normal(0.0, noise, vel.size)
    return flux


def fake_spectrum_binary(
    vel: np.ndarray,
    v_sep: float = 2000.0,
    phase: float = 0.0,
    amp1: float = 1.0,
    amp2: float = 0.8,
    sigma: float = 500.0,
    noise: float = 0.03,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Phổ giả cho hệ hố đen đôi thực sự (đối chiếu).
    Hai BLR dao động quanh khối tâm với biên độ ±v_sep/2.
    """
    rng = rng or np.random.default_rng(4)
    v1 = +(v_sep / 2) * np.sin(2 * np.pi * phase)
    v2 = -(v_sep / 2) * np.sin(2 * np.pi * phase)
    flux = (amp1 * np.exp(-0.5 * ((vel - v1) / sigma) ** 2)
          + amp2 * np.exp(-0.5 * ((vel - v2) / sigma) ** 2)
          + rng.normal(0.0, noise, vel.size))
    return flux


# ── Fit hai Gauss ────────────────────────────────────────────────────────────

def fit_two_gauss(
    vel: np.ndarray,
    flux: np.ndarray,
    v_init1: float = 0.0,
    v_init2: float = 1500.0,
    sigma_init: float = 500.0,
) -> tuple:
    """
    Fit hai Gauss + hằng số nền bằng astropy LevMarLSQFitter.

    Returns
    -------
    model_fit : model đã fit
    v_center1, v_center2 : tâm hai vạch [km/s]
    """
    g1 = models.Gaussian1D(amplitude=1.0, mean=v_init1, stddev=sigma_init)
    g2 = models.Gaussian1D(amplitude=0.5, mean=v_init2, stddev=sigma_init * 1.5)
    const = models.Const1D(amplitude=0.05)
    init_model = g1 + g2 + const

    fitter = fitting.LevMarLSQFitter()
    fit = fitter(init_model, vel, flux, maxiter=2000)
    v1 = fit[0].mean.value
    v2 = fit[1].mean.value
    return fit, v1, v2


# ── Chuỗi thời gian vận tốc ─────────────────────────────────────────────────

def velocity_time_series(
    phases: np.ndarray,
    v_kick: float = 1500.0,
    v_osc: float = 500.0,
    noise_vel: float = 50.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Sinh chuỗi vận tốc vạch rộng theo pha (mô hình recoil).
    v(phase) = v_kick + v_osc * sin(2π*phase) + noise

    Đây là "đặc trưng chẩn đoán": chu kỳ tuần-tháng thay đổi vận tốc
    khác với hố đen đôi thực sự (chu kỳ năm).
    """
    rng = rng or np.random.default_rng(5)
    v = v_kick + v_osc * np.sin(2 * np.pi * phases)
    return v + rng.normal(0.0, noise_vel, phases.size)


def velocity_time_series_binary(
    phases: np.ndarray,
    v_semi: float = 1000.0,
    noise_vel: float = 50.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Chuỗi vận tốc cho hệ đôi thực sự: dao động quanh 0 (đối chiếu).
    """
    rng = rng or np.random.default_rng(6)
    v = v_semi * np.sin(2 * np.pi * phases)
    return v + rng.normal(0.0, noise_vel, phases.size)


# ── Chẩn đoán "ảo ảnh" ──────────────────────────────────────────────────────

def diagnose_ambiguity(
    v_series: np.ndarray,
    expected_offset: float,
    threshold_kms: float = 200.0,
) -> dict:
    """
    Kiểm tra chuỗi vận tốc có bị lẫn với binary SMBH không.

    Tiêu chí đơn giản:
    - Nếu giá trị trung bình vận tốc ≈ 0 → có vẻ binary (đối xứng)
    - Nếu giá trị trung bình ≠ 0 (≳ threshold) → có tịnh tiến → recoil

    Parameters
    ----------
    v_series         : chuỗi vận tốc đo [km/s]
    expected_offset  : v_kick giả định [km/s]
    threshold_kms    : ngưỡng nhận biết [km/s]

    Returns
    -------
    dict với: mean_v, std_v, is_offset, diagnosis
    """
    mean_v = float(np.mean(v_series))
    std_v  = float(np.std(v_series))
    is_offset = abs(mean_v) > threshold_kms
    if is_offset:
        diag = f"Vận tốc trung bình {mean_v:.0f} km/s > {threshold_kms} km/s → có dấu hiệu tịnh tiến (recoil hoặc binary lệch khối lượng)"
    else:
        diag = f"Vận tốc trung bình {mean_v:.0f} km/s ≈ 0 → khó phân biệt với binary SMBH đối xứng"
    return dict(mean_v=mean_v, std_v=std_v, is_offset=is_offset, diagnosis=diag)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    vel = np.linspace(-5000, 5000, 500)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Phổ recoil ở các pha khác nhau
    for ph, ls in zip([0.0, 0.25, 0.5, 0.75], ["-", "--", "-.", ":"]):
        f = fake_spectrum(vel, v_kick=1500, v_osc=500, phase=ph, noise=0.01)
        axes[0].plot(vel, f, ls=ls, lw=1, label=f"φ={ph:.2f}")
    axes[0].set_xlabel("Vận tốc [km/s]"); axes[0].set_ylabel("Flux")
    axes[0].set_title("Phổ recoiling BH (Hα giả)")
    axes[0].legend(fontsize=8)

    # So sánh với binary SMBH
    for ph, ls in zip([0.0, 0.25], ["-", "--"]):
        f = fake_spectrum_binary(vel, v_sep=2000, phase=ph, noise=0.01)
        axes[1].plot(vel, f, ls=ls, lw=1, label=f"binary φ={ph:.2f}")
    axes[1].set_xlabel("Vận tốc [km/s]")
    axes[1].set_title("Phổ hệ hố đen đôi (đối chiếu)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("../data/processed/spectra_test.png", dpi=150)
    print("Saved spectra_test.png")
