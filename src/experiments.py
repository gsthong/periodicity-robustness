"""
experiments.py – Module F: Thí nghiệm Monte Carlo (RQ1 chính)

Câu hỏi: LS mất khả năng phát hiện khi jitter/T0 > ngưỡng nào?
         Phương pháp theo đỉnh còn thấy được đến đâu?

Chạy: python experiments.py
  → Sinh file data/processed/mc_results.csv
  → Vẽ hình kết quả chính: detection_rate_vs_jitter.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm   # pip install tqdm

from simulate import make_mc_grid
from detect import lomb_scargle_detect, find_flare_peaks, peak_based_period


# ── Tham số thí nghiệm ──────────────────────────────────────────────────────
MC_PARAMS = dict(
    T0             = 100.0,   # chu ky danh dinh [ngay]
    n_flares       = 6,       # so bung sang mo phong (giam xuong de kho hon)
    n_realizations = 200,     # lan lap moi gia tri jitter
    duration       = 1000.0,  # tong thoi gian quan sat [ngay]
    noise_sigma    = 0.12,    # nhieu photometric (tang len de kho hon)
)
JITTER_RATIOS = np.linspace(0.0, 1.0, 21)   # sigma_jitter / T0 (mo rong den 1.0)

OUT_DIR = Path(__file__).parent.parent / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Hàm phát hiện đơn ───────────────────────────────────────────────────────

def detect_one(record: dict) -> dict:
    """Chạy cả hai phương pháp cho một bản ghi MC."""
    t_obs = record["t_obs"]
    flux  = record["flux"]
    flux_e = record["flux_e"]
    T0    = record["T0"]

    # --- Lomb-Scargle ---
    ls_res = lomb_scargle_detect(
        t_obs, flux, flux_e,
        p_min=T0 * 0.3, p_max=T0 * 3.0,
        fap_method="baluev",
        fap_thresh=0.01,
        n_bootstrap=100,
    )
    ls_detected = ls_res["detected"]
    ls_period   = ls_res["best_period"]
    ls_period_err = abs(ls_period - T0) / T0

    # --- Peak method: smooth first, then find peaks ---
    # Interpolate to uniform grid for smoothing, then back
    from scipy.ndimage import uniform_filter1d
    from scipy.interpolate import interp1d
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

    # Coi là phát hiện nếu: có ≥ 3 đỉnh VÀ sai số chu kỳ < 30%
    if len(peaks) >= 3 and not np.isnan(P_peak):
        peak_err = abs(P_peak - T0) / T0
        peak_detected = (peak_err < 0.30)
    else:
        peak_detected = False
        peak_err = np.nan

    return dict(
        jitter_ratio    = record["jitter_ratio"],
        realization_id  = record["realization_id"],
        ls_detected     = ls_detected,
        ls_period       = ls_period,
        ls_period_err   = ls_period_err,
        ls_fap          = ls_res["fap"],
        peak_detected   = peak_detected,
        peak_period     = P_peak,
        peak_period_err = peak_err,
        n_peaks         = len(peaks),
    )


# ── Chạy Monte Carlo ─────────────────────────────────────────────────────────

def run_mc(save_csv: bool = True) -> pd.DataFrame:
    """Chạy toàn bộ thí nghiệm Monte Carlo."""
    print("Sinh tập tham số Monte Carlo…")
    records = make_mc_grid(jitter_ratios=JITTER_RATIOS, **MC_PARAMS)
    print(f"Tổng số trường hợp: {len(records)}")

    results = []
    for rec in tqdm(records, desc="Monte Carlo"):
        results.append(detect_one(rec))

    df = pd.DataFrame(results)

    if save_csv:
        out_path = OUT_DIR / "mc_results.csv"
        df.to_csv(out_path, index=False)
        print(f"Đã lưu: {out_path}")

    return df


# ── Vẽ hình kết quả chính ───────────────────────────────────────────────────

def plot_detection_rates(df: pd.DataFrame) -> None:
    """
    Hình chính của đề tài:
    Tỉ lệ phát hiện (%) vs σ_jitter / T0 cho hai phương pháp.
    """
    summary = (
        df.groupby("jitter_ratio")[["ls_detected", "peak_detected"]]
        .mean()
        .reset_index()
    )
    summary.columns = ["jitter_ratio", "ls_rate", "peak_rate"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(summary["jitter_ratio"], summary["ls_rate"] * 100,
            "o-", color="#2196F3", lw=2, ms=7, label="Lomb-Scargle (FAP < 0.01)")
    ax.plot(summary["jitter_ratio"], summary["peak_rate"] * 100,
            "s--", color="#FF5722", lw=2, ms=7, label="Phương pháp theo đỉnh")

    ax.set_xlabel("σ_jitter / T₀  (mức độ hỗn loạn chu kỳ)", fontsize=12)
    ax.set_ylabel("Tỉ lệ phát hiện (%)", fontsize=12)
    ax.set_title(
        f"Giới hạn phát hiện repeating TDE với cadence kiểu ZTF\n"
        f"(T₀={MC_PARAMS['T0']}d, {MC_PARAMS['n_flares']} bùng sáng, "
        f"{MC_PARAMS['n_realizations']} lần lặp)",
        fontsize=11,
    )
    ax.set_ylim(0, 105)
    ax.set_xlim(0, JITTER_RATIOS.max())
    ax.axhline(50, color="gray", ls=":", lw=1, alpha=0.6, label="50% threshold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Ghi chú giới hạn
    ax.annotate(
        "Ngưỡng mất\nkhả năng (LS)",
        xy=(summary.loc[summary["ls_rate"] < 0.5, "jitter_ratio"].min()
            if (summary["ls_rate"] < 0.5).any() else 0.5, 50),
        xytext=(0.3, 30),
        arrowprops=dict(arrowstyle="->", color="gray"),
        fontsize=9, color="gray",
    )

    plt.tight_layout()
    fig_path = OUT_DIR / "detection_rate_vs_jitter.png"
    plt.savefig(fig_path, dpi=200)
    print(f"Đã lưu hình: {fig_path}")
    plt.show()


# ── Vẽ O–C scatter vs jitter ─────────────────────────────────────────────────

def plot_omc_scatter(df: pd.DataFrame) -> None:
    """Vẽ median sai số chu kỳ của hai phương pháp theo jitter."""
    summary = df.groupby("jitter_ratio").agg(
        ls_err_med=("ls_period_err", "median"),
        peak_err_med=("peak_period_err", "median"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(summary["jitter_ratio"], summary["ls_err_med"] * 100,
            "o-", color="#2196F3", label="LS – median sai số chu kỳ (%)")
    ax.plot(summary["jitter_ratio"], summary["peak_err_med"] * 100,
            "s--", color="#FF5722", label="Theo đỉnh – median sai số (%)")
    ax.axhline(30, color="gray", ls=":", lw=1, label="Ngưỡng 30% sai số")
    ax.set_xlabel("σ_jitter / T₀")
    ax.set_ylabel("Median sai số chu kỳ (%)")
    ax.set_title("Độ chính xác ước lượng chu kỳ vs jitter")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path = OUT_DIR / "period_accuracy_vs_jitter.png"
    plt.savefig(fig_path, dpi=200)
    print(f"Đã lưu hình: {fig_path}")


if __name__ == "__main__":
    df = run_mc(save_csv=True)
    plot_detection_rates(df)
    plot_omc_scatter(df)
    print("\nTóm tắt nhanh:")
    print(df.groupby("jitter_ratio")[["ls_detected", "peak_detected"]].mean().round(3))
