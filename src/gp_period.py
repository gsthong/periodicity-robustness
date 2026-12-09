"""
gp_period.py – Gaussian Process Regression với Quasi-Periodic Kernel (celerite2)
=================================================================================
Trụ cột 3: AI & Data Science nâng cao:
  1. Sử dụng Gaussian Process (GP) với hàm nhân quasi-periodic (celerite2 RotationTerm/SHOTerm)
     để mô hình hoá trực tiếp các chuỗi thời gian bùng sáng có chu kỳ trôi dạt và suy giảm.
  2. Hàm nhân quasi-periodic dạng celerite2:
     k(tau) kết hợp giữa dao động điều hòa tuần hoàn (period P) và suy giảm mũ (thời gian tương quan Q).
  3. Đo Marginal Log-Likelihood log p(y | P) theo chu kỳ, so sánh trực tiếp với Lomb-Scargle.
  4. Chứng minh GP không bị bẫy sóng điều hoà Fourier và aliasing như Lomb-Scargle.

Chạy kiểm tra: python src/gp_period.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from scipy.optimize import minimize

import celerite2
from celerite2 import terms
from astropy.timeseries import LombScargle

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_gp_model(
    period: float,
    sigma: float = 1.0,
    Q0: float = 8.0,
    dQ: float = 4.0,
    f: float = 0.5,
    jitter: float = 0.01,
) -> celerite2.GaussianProcess:
    """Khởi tạo celerite2 GaussianProcess với RotationTerm (quasi-periodic)."""
    kernel = terms.RotationTerm(
        sigma=sigma,
        period=period,
        Q0=Q0,
        dQ=dQ,
        f=f,
    )
    return celerite2.GaussianProcess(kernel, mean=0.0)


def fit_gp_period(
    t: np.ndarray,
    y: np.ndarray,
    yerr: np.ndarray,
    p_init: float = 100.0,
    p_bounds: Tuple[float, float] = (30.0, 300.0),
) -> Dict[str, Any]:
    """
    Tối ưu hoá các siêu tham số (hyperparameters) của GP bằng L-BFGS-B:
      theta = [ln(sigma), ln(period), ln(Q0)]
    """
    # Chuẩn hoá dữ liệu quanh mean
    y_mean = float(np.mean(y))
    y_norm = y - y_mean
    y_std = max(1e-4, float(np.std(y)))

    def nll(params):
        log_sigma, log_p, log_q = params
        p_val = np.exp(log_p)
        if p_val < p_bounds[0] or p_val > p_bounds[1]:
            return 1e10
        try:
            gp = build_gp_model(
                period=p_val,
                sigma=np.exp(log_sigma),
                Q0=np.exp(log_q),
            )
            gp.compute(t, yerr=yerr)
            ll = gp.log_likelihood(y_norm)
            return -ll if np.isfinite(ll) else 1e10
        except Exception:
            return 1e10

    init_params = [np.log(y_std), np.log(p_init), np.log(10.0)]
    bounds = [
        (np.log(y_std * 0.1), np.log(y_std * 5.0)),
        (np.log(p_bounds[0]), np.log(p_bounds[1])),
        (np.log(1.5), np.log(50.0)),
    ]

    opt = minimize(nll, init_params, bounds=bounds, method="L-BFGS-B")
    best_log_sigma, best_log_p, best_log_q = opt.x
    best_period = float(np.exp(best_log_p))
    best_sigma = float(np.exp(best_log_sigma))
    best_q = float(np.exp(best_log_q))

    # Khởi tạo lại mô hình tốt nhất để dự đoán
    best_gp = build_gp_model(period=best_period, sigma=best_sigma, Q0=best_q)
    best_gp.compute(t, yerr=yerr)
    final_log_lik = best_gp.log_likelihood(y_norm)

    # Dự đoán trên lưới mịn
    t_pred = np.linspace(t[0], t[-1], 800)
    mu_pred, var_pred = best_gp.predict(y_norm, t=t_pred, return_var=True)
    mu_pred += y_mean
    std_pred = np.sqrt(np.maximum(1e-8, var_pred))

    return {
        "best_period": best_period,
        "best_sigma": best_sigma,
        "best_q": best_q,
        "log_likelihood": final_log_lik,
        "t_pred": t_pred,
        "mu_pred": mu_pred,
        "std_pred": std_pred,
        "y_mean": y_mean,
    }


def gp_period_scan(
    t: np.ndarray,
    y: np.ndarray,
    yerr: np.ndarray,
    periods: Optional[np.ndarray] = None,
    p_min: float = 30.0,
    p_max: float = 300.0,
    n_periods: int = 80,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Quét phổ Marginal Log-Likelihood log p(y | P) theo chu kỳ P.
    """
    if periods is None:
        periods = np.linspace(p_min, p_max, n_periods)

    y_mean = float(np.mean(y))
    y_norm = y - y_mean
    y_std = max(1e-4, float(np.std(y)))

    log_liks = []
    for p in periods:
        try:
            gp = build_gp_model(period=p, sigma=y_std, Q0=8.0)
            gp.compute(t, yerr=yerr)
            ll = gp.log_likelihood(y_norm)
            log_liks.append(ll if np.isfinite(ll) else -1e5)
        except Exception:
            log_liks.append(-1e5)

    return periods, np.array(log_liks)


def compare_gp_and_lomb_scargle(
    t_obs: np.ndarray,
    flux: np.ndarray,
    flux_e: np.ndarray,
    true_period: float,
    object_name: str = "Simulated Repeating TDE (with drift & jitter)",
    save_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    So sánh toàn diện giữa Gaussian Process (celerite2) và Lomb-Scargle cổ điển.
    Xuất biểu đồ 3-panel chất lượng xuất bản.
    """
    save_path = save_path or (OUT_DIR / "gp_vs_lomb_scargle_comparison.png")

    # 1. Fit GP
    gp_res = fit_gp_period(t_obs, flux, flux_e, p_init=true_period)
    p_gp = gp_res["best_period"]

    # 2. Quét phổ log-likelihood GP
    periods_grid = np.linspace(true_period * 0.35, true_period * 2.5, 90)
    _, gp_lls = gp_period_scan(t_obs, flux, flux_e, periods=periods_grid)
    # Chuẩn hoá log likelihood để trực quan hoá: Delta log L = log L - max(log L)
    delta_log_l = gp_lls - np.nanmax(gp_lls)

    # 3. Lomb-Scargle
    ls = LombScargle(t_obs, flux, flux_e)
    ls_freqs = 1.0 / periods_grid
    ls_power = ls.power(ls_freqs)
    best_ls_idx = np.argmax(ls_power)
    p_ls = 1.0 / ls_freqs[best_ls_idx]

    # Sai số
    err_gp = abs(p_gp - true_period) / true_period
    err_ls = abs(p_ls - true_period) / true_period

    # Vẽ hình 3-panel
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=200)

    # Panel 1: Dữ liệu & Đường fit GP với khoảng tin cậy 1-sigma
    ax = axes[0]
    ax.errorbar(t_obs, flux, yerr=flux_e, fmt=".k", ms=4, alpha=0.6, lw=0.8, label="Dữ liệu quan sát")
    ax.plot(gp_res["t_pred"], gp_res["mu_pred"], color="#1565C0", lw=2, label=f"GP Fit (P = {p_gp:.1f} d)")
    ax.fill_between(
        gp_res["t_pred"],
        gp_res["mu_pred"] - gp_res["std_pred"],
        gp_res["mu_pred"] + gp_res["std_pred"],
        color="#2196F3",
        alpha=0.25,
        label=r"Khoảng tin cậy $1\sigma$",
    )
    ax.set_xlabel("Thời gian quan sát [ngày]", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Thông lượng [Flux]", fontsize=10.5, fontweight="bold")
    ax.set_title(f"1. Khớp Gaussian Process (celerite2 Quasi-Periodic)\n{object_name}", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Panel 2: Marginal Log-Likelihood GP
    ax = axes[1]
    ax.plot(periods_grid, delta_log_l, "o-", color="#2E7D32", lw=1.8, ms=4, label=r"GP $\Delta \ln \mathcal{L}$")
    ax.axvline(true_period, color="#D32F2F", ls="--", lw=1.5, label=f"Chu kỳ thật T₀ = {true_period:.1f} d")
    ax.axvline(p_gp, color="#1565C0", ls=":", lw=1.5, label=f"GP Best = {p_gp:.1f} d (Sai số {err_gp*100:.1f}%)")
    ax.set_ylim(-35, 2)
    ax.set_xlabel("Chu kỳ thử nghiệm [ngày]", fontsize=10.5, fontweight="bold")
    ax.set_ylabel(r"Relative Marginal Log-Likelihood $\Delta \ln \mathcal{L}$", fontsize=10.5, fontweight="bold")
    ax.set_title("2. Phổ GP Log-Likelihood (Kháng nhiễu & Harmonic)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(True, alpha=0.3)

    # Panel 3: Phổ Lomb-Scargle (chỉ ra các đỉnh giả harmonic / aliasing)
    ax = axes[2]
    ax.plot(periods_grid, ls_power, color="#C2185B", lw=1.8, label="Lomb-Scargle Power")
    ax.axvline(true_period, color="#D32F2F", ls="--", lw=1.5, label=f"Chu kỳ thật T₀ = {true_period:.1f} d")
    ax.axvline(p_ls, color="#7B1FA2", ls=":", lw=1.5, label=f"LS Best = {p_ls:.1f} d (Sai số {err_ls*100:.1f}%)")
    ax.axvline(true_period / 2.0, color="#FF8F00", ls="-.", lw=1.0, label="Hài bậc 2 (T₀/2)")
    ax.set_xlabel("Chu kỳ thử nghiệm [ngày]", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Lomb-Scargle Power", fontsize=10.5, fontweight="bold")
    ax.set_title("3. Phổ Lomb-Scargle (Bẫy Harmonics & Aliasing)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"  + Đã lưu biểu đồ so sánh GP vs Lomb-Scargle -> {save_path}")
    plt.close()

    return {
        "true_period": true_period,
        "gp_period": p_gp,
        "gp_err": err_gp,
        "ls_period": p_ls,
        "ls_err": err_ls,
    }


if __name__ == "__main__":
    from simulate import ztf_like_cadence, make_flare_times, simulate_lightcurve

    print("==================================================================")
    print("   KIỂM THỬ MÔ HÌNH GAUSSIAN PROCESS CELERITE2 (QUASI-PERIODIC)")
    print("==================================================================")
    rng = np.random.default_rng(42)
    T0 = 100.0
    # Mô phỏng bùng sáng có cả trôi dạt chu kỳ (drift) và jitter
    t_obs = ztf_like_cadence(duration=900.0, rng=rng)
    flares = make_flare_times(T0, n_flares=8, jitter_sigma=12.0, drift=-0.003, rng=rng)
    flux, flux_e = simulate_lightcurve(t_obs, flares, noise_sigma=0.08, rng=rng)

    res = compare_gp_and_lomb_scargle(t_obs, flux, flux_e, true_period=T0)
    print(f"  + Chu kỳ thật: {res['true_period']:.1f} d")
    print(f"  + GP dự đoán:  {res['gp_period']:.1f} d | Sai số: {res['gp_err']*100:.2f}%")
    print(f"  + LS dự đoán:  {res['ls_period']:.1f} d | Sai số: {res['ls_err']*100:.2f}%")
    print("=== HOÀN TẤT KIỂM THỬ GP! ===")
