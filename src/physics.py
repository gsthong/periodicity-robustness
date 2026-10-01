"""
physics.py – Module A: Vật lý cơ bản

Tính bán kính thuỷ triều, chu kỳ quỹ đạo, tuế sai Schwarzschild,
và bán kính tự giao dòng khí.

Đơn vị SI xuyên suốt, trừ khi ghi chú khác.
"""

import numpy as np

# ── Hằng số ────────────────────────────────────────────────────────────────
G       = 6.674e-11       # m³ kg⁻¹ s⁻²
C       = 2.998e8         # m s⁻¹
MSUN    = 1.989e30        # kg
RSUN    = 6.957e8         # m
AU      = 1.496e11        # m
DAY     = 86400.0         # s
PC      = 3.086e16        # m


# ── Bán kính Schwarzschild ──────────────────────────────────────────────────
def r_schwarzschild(M_bh_msun: float) -> float:
    """Bán kính Schwarzschild r_s = 2GM/c² [m]."""
    return 2 * G * M_bh_msun * MSUN / C**2


# ── Bán kính thuỷ triều ──────────────────────────────────────────────────────
def tidal_radius(M_bh_msun: float, m_star_msun: float = 1.0,
                 r_star_rsun: float = 1.0) -> float:
    """
    Bán kính thuỷ triều r_t [m] ≈ R* (M_bh / m*)^(1/3).
    Tham chiếu: công thức chuẩn trong Rees (1988).
    """
    return r_star_rsun * RSUN * (M_bh_msun / m_star_msun) ** (1.0 / 3.0)


# ── Chu kỳ quỹ đạo Kepler ───────────────────────────────────────────────────
def orbital_period_days(M_bh_msun: float, a_au: float) -> float:
    """
    Chu kỳ quỹ đạo Kepler P [ngày].

    Parameters
    ----------
    M_bh_msun : khối lượng hố đen [M☉]
    a_au      : trục bán lớn [AU]
    """
    a_m = a_au * AU
    P_s = 2 * np.pi * np.sqrt(a_m**3 / (G * M_bh_msun * MSUN))
    return P_s / DAY


# ── Tuế sai Schwarzschild ───────────────────────────────────────────────────
def precession_per_orbit(M_bh_msun: float, a_au: float, e: float) -> float:
    """
    Góc tuế sai GR mỗi vòng quỹ đạo [radian] (xấp xỉ Schwarzschild).

    Δφ = 6π G M / (c² a (1 − e²))

    Parameters
    ----------
    M_bh_msun : khối lượng hố đen [M☉]
    a_au      : trục bán lớn [AU]
    e         : độ lệch tâm
    """
    a_m = a_au * AU
    return 6 * np.pi * G * M_bh_msun * MSUN / (C**2 * a_m * (1 - e**2))


def precession_period_orbits(dphi_per_orbit: float) -> float:
    """Số vòng để quay trọn 2π [số vòng]."""
    return 2 * np.pi / dphi_per_orbit


# ── Bán kính tự giao dòng khí ───────────────────────────────────────────────
def stream_intersection_radius(r_p_au: float, e: float,
                               dphi_rad: float) -> float:
    """
    Bán kính điểm tự giao dòng khí [AU] (xấp xỉ).

    Công thức tham khảo từ Dai et al. 2015 / Bonnerot & Lu 2020 –
    **kiểm tra lại với bài gốc trước khi dùng trong báo cáo**.

    Parameters
    ----------
    r_p_au   : bán kính cận điểm [AU]
    e        : độ lệch tâm
    dphi_rad : góc tuế sai tích luỹ tại thời điểm dòng quay lại [rad]
    """
    r_p_m = r_p_au * AU
    r_si_m = (1 + e) * r_p_m / (1 - e * np.cos(dphi_rad / 2))
    return r_si_m / AU


# ── Penetration factor ───────────────────────────────────────────────────────
def beta_factor(r_t_au: float, r_p_au: float) -> float:
    """β = r_t / r_p (β > 1 → TDE toàn phần; β < 1 → partial TDE)."""
    return r_t_au / r_p_au


# ── Tóm tắt tham số (ví dụ kiểm tra) ───────────────────────────────────────
def example_summary(M_bh_msun: float = 1e6, T_days: float = 100.0,
                    verbose: bool = True) -> dict:
    """
    Tính các tham số cho BH 10^6 M☉, chu kỳ ~T_days ngày,
    giả định cận điểm nằm tại r_t (partial TDE điển hình).

    Trả về dict gồm: r_t_au, r_s_au, a_au, e, dphi_rad, r_si_au,
                     T_days_check, dphi_deg, n_orbits_per_cycle.
    """
    r_t_m = tidal_radius(M_bh_msun)
    r_t_au_val = r_t_m / AU
    r_s_au = r_schwarzschild(M_bh_msun) / AU

    # Cho β = 0.9 → partial TDE
    beta = 0.9
    r_p_au = r_t_au_val / beta

    # Tìm a sao cho P = T_days
    # P = 2π √(a³ / GM) → a = (GM (P/2π)²)^(1/3)
    P_s = T_days * DAY
    a_m = (G * M_bh_msun * MSUN * (P_s / (2 * np.pi))**2) ** (1.0 / 3.0)
    a_au_val = a_m / AU

    e_val = 1 - r_p_au / a_au_val

    dphi = precession_per_orbit(M_bh_msun, a_au_val, e_val)
    r_si_au_val = stream_intersection_radius(r_p_au, e_val, dphi)
    n_cycles = precession_period_orbits(dphi)

    result = dict(
        M_bh_msun=M_bh_msun,
        r_t_au=round(r_t_au_val, 4),
        r_t_rg=round(r_t_au_val / r_s_au * 2, 1),   # r_t / R_g
        r_s_au=round(r_s_au, 6),
        r_p_au=round(r_p_au, 4),
        a_au=round(a_au_val, 2),
        e=round(e_val, 4),
        T_days_check=round(orbital_period_days(M_bh_msun, a_au_val), 1),
        dphi_rad=round(dphi, 5),
        dphi_deg=round(np.degrees(dphi), 3),
        r_si_au=round(r_si_au_val, 3),
        n_orbits_full_cycle=round(n_cycles, 1),
        beta=beta,
    )

    if verbose:
        print("=" * 55)
        print(f"  Hố đen: M = {M_bh_msun:.1e} M☉")
        print(f"  Chu kỳ mục tiêu: {T_days} ngày")
        print("=" * 55)
        for k, v in result.items():
            print(f"  {k:30s} = {v}")
        print("=" * 55)

    return result


if __name__ == "__main__":
    example_summary(M_bh_msun=1e6, T_days=100.0)
    print()
    example_summary(M_bh_msun=1e7, T_days=114.2)   # xấp xỉ ASASSN-14ko
