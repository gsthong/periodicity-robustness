"""
physics.py — Fundamental Relativistic & Tidal Disruption Physics
================================================================

Computes Schwarzschild radius, tidal disruption radius, Keplerian period,
1PN Schwarzschild periastron advance, and debris stream self-intersection radius.
All core equations use SI units unless explicitly denoted.
"""

from typing import Dict
import numpy as np

# Physical Constants (SI)
G = 6.67430e-11       # m^3 kg^-1 s^-2
C = 2.99792458e8      # m s^-1
MSUN = 1.98847e30     # kg
RSUN = 6.957e8        # m
AU = 1.495978707e11   # m
DAY = 86400.0         # s


def r_schwarzschild(M_bh_msun: float) -> float:
    """Schwarzschild radius r_s = 2 G M / c^2 [m]."""
    return 2.0 * G * M_bh_msun * MSUN / (C ** 2)


def tidal_radius(
    M_bh_msun: float,
    m_star_msun: float = 1.0,
    r_star_rsun: float = 1.0,
) -> float:
    """Tidal disruption radius r_t = R_* * (M_BH / M_*)^(1/3) [m] (Rees 1988)."""
    return r_star_rsun * RSUN * (M_bh_msun / m_star_msun) ** (1.0 / 3.0)


def orbital_period_days(M_bh_msun: float, a_au: float) -> float:
    """Keplerian orbital period P [days] from black hole mass and semi-major axis [AU]."""
    a_m = a_au * AU
    p_sec = 2.0 * np.pi * np.sqrt((a_m ** 3) / (G * M_bh_msun * MSUN))
    return float(p_sec / DAY)


def precession_per_orbit(M_bh_msun: float, a_au: float, e: float) -> float:
    """
    1PN Schwarzschild relativistic periastron advance per orbit [radians]:
      Delta_phi = 6 * pi * G * M / (c^2 * a * (1 - e^2))
    """
    a_m = a_au * AU
    return float(6.0 * np.pi * G * M_bh_msun * MSUN / ((C ** 2) * a_m * (1.0 - e ** 2)))


def precession_period_orbits(dphi_per_orbit: float) -> float:
    """Number of orbits required for a full 2*pi periastron precession cycle."""
    return float(2.0 * np.pi / dphi_per_orbit)


def stream_intersection_radius(r_p_au: float, e: float, dphi_rad: float) -> float:
    """
    Approximate debris stream self-intersection radius [AU] (Dai+ 2015 / Bonnerot & Lu 2020):
      r_si = (1 + e) * r_p / (1 - e * cos(Delta_phi / 2))
    """
    return float((1.0 + e) * r_p_au / (1.0 - e * np.cos(dphi_rad / 2.0)))


def beta_factor(r_t_au: float, r_p_au: float) -> float:
    """Impact penetration parameter beta = r_t / r_p."""
    return float(r_t_au / r_p_au)


def orbit_summary(
    M_bh_msun: float = 1e7,
    T_days: float = 115.2,
    beta: float = 0.90,
) -> Dict[str, float]:
    """Compute canonical orbital parameters for a repeating partial TDE."""
    r_t_au_val = tidal_radius(M_bh_msun) / AU
    r_s_au = r_schwarzschild(M_bh_msun) / AU
    r_p_au = r_t_au_val / beta

    p_sec = T_days * DAY
    a_m = (G * M_bh_msun * MSUN * (p_sec / (2.0 * np.pi)) ** 2) ** (1.0 / 3.0)
    a_au_val = a_m / AU
    e_val = 1.0 - r_p_au / a_au_val

    dphi = precession_per_orbit(M_bh_msun, a_au_val, e_val)
    r_si_au_val = stream_intersection_radius(r_p_au, e_val, dphi)
    n_cycles = precession_period_orbits(dphi)

    return {
        "M_bh_msun": float(M_bh_msun),
        "r_t_au": float(r_t_au_val),
        "r_t_rg": float(2.0 * r_t_au_val / r_s_au),
        "r_s_au": float(r_s_au),
        "r_p_au": float(r_p_au),
        "a_au": float(a_au_val),
        "e": float(e_val),
        "T_days_check": orbital_period_days(M_bh_msun, a_au_val),
        "dphi_rad": float(dphi),
        "dphi_deg": float(np.degrees(dphi)),
        "r_si_au": float(r_si_au_val),
        "n_orbits_full_cycle": float(n_cycles),
        "beta": float(beta),
    }
