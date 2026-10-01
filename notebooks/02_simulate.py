"""
02_simulate – Sinh và kiểm tra light curve giả

Mục tiêu: xác nhận bằng mắt rằng mô hình bùng sáng trông hợp lý.
"""

import sys, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
PROJECT = Path(__file__).parent.parent
OUT = PROJECT / 'data' / 'processed'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT / 'src'))
import matplotlib
matplotlib.use('Agg')  # headless – không cần màn hình
from simulate import ztf_like_cadence, make_flare_times, simulate_lightcurve

# ─────────────────────────────────────────────────────────
# Cell 1: Tham số cơ bản
# ─────────────────────────────────────────────────────────
T0      = 100.0   # ngày
n_fl    = 10
noise   = 0.05
rng     = np.random.default_rng(2024)

# ─────────────────────────────────────────────────────────
# Cell 2: Vẽ tác động của jitter
# ─────────────────────────────────────────────────────────
jitters = [0.0, 5.0, 15.0, 30.0]
fig, axes = plt.subplots(len(jitters), 1, figsize=(14, 10), sharex=True)

for i, jit in enumerate(jitters):
    rng_c = np.random.default_rng(i)
    rng_f = np.random.default_rng(i+100)
    rng_l = np.random.default_rng(i+200)
    t_obs = ztf_like_cadence(duration=1100.0, rng=rng_c)
    ft    = make_flare_times(T0, n_fl, jit, rng=rng_f)
    flux, flux_e = simulate_lightcurve(t_obs, ft, noise_sigma=noise, rng=rng_l)

    axes[i].errorbar(t_obs, flux, yerr=flux_e, fmt='.k', ms=2.5, alpha=0.5)
    for tf in ft:
        axes[i].axvline(tf, color='red', lw=0.8, alpha=0.4)
    axes[i].set_ylabel('Flux')
    axes[i].set_title(f'σ_jitter = {jit:.0f} ngày  (σ/T₀ = {jit/T0:.2f})')

axes[-1].set_xlabel('Thời gian [ngày]')
fig.suptitle('Tác động của jitter lên dạng light curve', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(OUT / 'jitter_comparison.png', dpi=150, bbox_inches='tight')
print(f'Saved: {OUT}/jitter_comparison.png')
plt.close()

# ─────────────────────────────────────────────────────────
# Cell 3: Tác động của drift (mất năng lượng)
# ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
for i, (drft, lbl) in enumerate([(0.0, 'Không drift'), (0.003, 'Drift +0.3%/vòng')]):
    rng_c = np.random.default_rng(99)
    rng_f = np.random.default_rng(100)
    rng_l = np.random.default_rng(101)
    t_obs = ztf_like_cadence(duration=1200.0, rng=rng_c)
    ft    = make_flare_times(T0, n_fl, 5.0, drift=drft, rng=rng_f)
    flux, flux_e = simulate_lightcurve(t_obs, ft, noise_sigma=noise, rng=rng_l)
    axes[i].errorbar(t_obs, flux, yerr=flux_e, fmt='.k', ms=2.5, alpha=0.5)
    for tf in ft:
        axes[i].axvline(tf, color='blue', lw=0.8, alpha=0.4)
    axes[i].set_title(lbl); axes[i].set_ylabel('Flux')
axes[-1].set_xlabel('Thời gian [ngày]')
plt.tight_layout()
plt.savefig(OUT / 'drift_comparison.png', dpi=150)
print(f'Saved: {OUT}/drift_comparison.png')
plt.close()
