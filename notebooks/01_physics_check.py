"""
01_physics_check – Kiểm tra vật lý cơ bản

Dán từng khối code vào cell Jupyter, hoặc chạy trực tiếp.
"""

# ─────────────────────────────────────────────────────────
# Cell 1: Import
# ─────────────────────────────────────────────────────────
import sys, numpy as np, matplotlib.pyplot as plt
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
PROJECT = Path(__file__).parent.parent
OUT = PROJECT / 'data' / 'processed'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT / 'src'))
from physics import (
    tidal_radius, orbital_period_days, precession_per_orbit,
    stream_intersection_radius, beta_factor, example_summary, AU, RSUN
)

# ─────────────────────────────────────────────────────────
# Cell 2: Ví dụ số chuẩn (BH 10^6 Msun, T~100 ngày)
# ─────────────────────────────────────────────────────────
p1 = example_summary(M_bh_msun=1e6,  T_days=100.0)
p2 = example_summary(M_bh_msun=1e7,  T_days=114.2)  # xấp xỉ ASASSN-14ko
p3 = example_summary(M_bh_msun=5e6,  T_days=200.0)

# ─────────────────────────────────────────────────────────
# Cell 3: Vẽ bán kính thuỷ triều vs khối lượng BH
# ─────────────────────────────────────────────────────────
M_range = np.logspace(5, 9, 200)
rt_au   = np.array([tidal_radius(M)/AU for M in M_range])

fig, ax = plt.subplots(figsize=(8,4))
ax.loglog(M_range, rt_au, color='#4f9df5', lw=2)
ax.set_xlabel('M_BH [M☉]', fontsize=12)
ax.set_ylabel('r_t [AU]', fontsize=12)
ax.set_title('Bán kính thuỷ triều vs Khối lượng hố đen (sao kiểu Mặt Trời)')
ax.axvline(1e6, ls='--', color='orange', label='10⁶ M☉')
ax.axvline(1e7, ls=':', color='red',    label='10⁷ M☉')
ax.legend(); ax.grid(True, which='both', alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / 'tidal_radius_vs_mass.png', dpi=150)
print(f'Saved: {OUT}/tidal_radius_vs_mass.png')
plt.close()

# ─────────────────────────────────────────────────────────
# Cell 4: Tuế sai vs trục bán lớn
# ─────────────────────────────────────────────────────────
a_range = np.logspace(0, 3, 200)  # AU
M_bh = 1e6
e_range = [0.95, 0.98, 0.99]

fig, ax = plt.subplots(figsize=(8,4))
for e in e_range:
    dphi = np.degrees([precession_per_orbit(M_bh, a, e) for a in a_range])
    ax.loglog(a_range, dphi, lw=2, label=f'e={e}')
ax.set_xlabel('Trục bán lớn a [AU]', fontsize=12)
ax.set_ylabel('Tuế sai mỗi vòng [độ]', fontsize=12)
ax.set_title(f'Tuế sai Schwarzschild, M_BH = 10⁶ M☉')
ax.legend(); ax.grid(True, which='both', alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / 'precession_vs_a.png', dpi=150)
print(f'Saved: {OUT}/precession_vs_a.png')
plt.close()

# ─────────────────────────────────────────────────────────
# Cell 5: Kiểm tra điểm tự giao dòng khí
# ─────────────────────────────────────────────────────────
# Với p1: tính r_si sau 1 vòng
r_p_au = p1['r_p_au']
e_val  = p1['e']
dphi   = p1['dphi_rad']
r_si   = stream_intersection_radius(r_p_au, e_val, dphi)
print(f"\nBán kính tự giao (sau 1 tuế sai): r_si = {r_si:.3f} AU")
print(f"So với r_t = {p1['r_t_au']:.4f} AU → r_si/r_t = {r_si/p1['r_t_au']:.2f}")
print("\n⚠️ Kiểm tra lại công thức này với Bonnerot & Lu (2020) trước khi báo cáo!")
