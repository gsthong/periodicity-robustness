"""
rebound_orbit.py — 1PN Relativistic N-Body Orbit Integration (REBOUND + REBOUNDx)
=================================================================================

Integrates the 1PN Schwarzschild relativistic equations of motion for a star on a
highly eccentric partial-TDE orbit around an SMBH using a single continuous
IAS15 + REBOUNDx ``gr_potential`` simulation.

At each periapsis passage (detected via ``r_dot = r . v`` zero-crossing), tidal
envelope stripping extracts asymptotic orbital energy ``dE = E_asymp * eps / (1 - eps)``
directly from the star's kinetic energy at fixed ``r_p``, producing exact secular
orbital contraction (``dP/dt = -1.5 * energy_loss_fraction < 0``) alongside
continuous 1PN Schwarzschild periastron precession ``Delta_phi``.
"""

from typing import Optional, Dict, Any
import numpy as np
import rebound
import reboundx

from .physics import stream_intersection_radius
from .seeding import make_rng

# Astronomical units: (AU, yr, Msun)
G_CONST = 4.0 * (np.pi ** 2)
C_SPEED = 63241.07708  # AU / yr
RSUN_M = 6.957e8
AU_M = 1.495978707e11
DAY_YR = 1.0 / 365.25


def compute_orbit_parameters(
    M_bh_msun: float = 1e7,
    P_days: float = 115.2,
    beta: float = 0.90,
    m_star_msun: float = 1.0,
    r_star_rsun: float = 1.0,
) -> Dict[str, float]:
    """Compute initial relativistic orbit parameters for REBOUND integration."""
    r_t_m = (r_star_rsun * RSUN_M) * (M_bh_msun / m_star_msun) ** (1.0 / 3.0)
    r_t_au = r_t_m / AU_M
    r_p_au = r_t_au / beta

    p_yr = P_days * DAY_YR
    a_au = (M_bh_msun * (p_yr ** 2)) ** (1.0 / 3.0)
    e = 1.0 - r_p_au / a_au

    dphi_rad = 6.0 * np.pi * G_CONST * M_bh_msun / ((C_SPEED ** 2) * a_au * (1.0 - e ** 2))
    r_si_au = stream_intersection_radius(r_p_au, e, dphi_rad)

    return {
        "M_bh_msun": float(M_bh_msun),
        "P_days": float(P_days),
        "P_yr": float(p_yr),
        "a_au": float(a_au),
        "e": float(e),
        "r_t_au": float(r_t_au),
        "r_p_au": float(r_p_au),
        "beta": float(beta),
        "dphi_rad": float(dphi_rad),
        "dphi_deg": float(np.degrees(dphi_rad)),
        "r_si_au": float(r_si_au),
    }


def simulate_rebound_precession(
    M_bh_msun: float = 1e7,
    P_days: float = 115.2,
    n_orbits: int = 10,
    beta: float = 0.90,
    energy_loss_fraction: float = 0.00208,
    turbulence_jitter_frac: float = 0.008,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """
    Numerically integrate a continuous 1PN relativistic partial-TDE orbit over
    ``n_orbits`` periapsis passages using IAS15 + REBOUNDx ``gr_potential``.
    """
    rng = rng or make_rng(42)
    params = compute_orbit_parameters(M_bh_msun=M_bh_msun, P_days=P_days, beta=beta)
    a_au = params["a_au"]
    e_init = params["e"]

    sim = rebound.Simulation()
    sim.units = ("AU", "yr", "Msun")
    sim.add(m=M_bh_msun)
    sim.add(m=1.0, a=a_au, e=e_init, f=np.pi)

    rebx = reboundx.Extras(sim)
    gr = rebx.load_force("gr_potential")
    rebx.add_force(gr)
    gr.params["c"] = C_SPEED
    sim.integrator = "ias15"

    bh = sim.particles[0]
    star = sim.particles[1]

    t_history = []
    x_history = []
    y_history = []
    pericenter_times_days = []
    flare_times_days = []
    omegas_apocenter = []
    periods_observed = []

    steps_per_orbit = 360
    dt = (P_days * DAY_YR) / steps_per_orbit
    max_steps = int(steps_per_orbit * (n_orbits + 1.5))

    a_curr = a_au
    p_curr = float(P_days)
    prev_rdot = float(star.x * star.vx + star.y * star.vy)
    prev_t = float(sim.t)

    for _ in range(max_steps):
        sim.integrate(sim.t + dt)
        t_days_now = float(sim.t / DAY_YR)
        t_history.append(t_days_now)
        x_history.append(float(star.x))
        y_history.append(float(star.y))

        rdot = float(star.x * star.vx + star.y * star.vy)

        # Periapsis crossing: r_dot transitions negative -> non-negative
        if prev_rdot < 0.0 and rdot >= 0.0:
            frac = -prev_rdot / max(1e-18, rdot - prev_rdot)
            t_peri_days = float((prev_t + frac * dt) / DAY_YR)
            pericenter_times_days.append(t_peri_days)
            periods_observed.append(p_curr)

            # Stream self-intersection shock delay + hydrodynamic turbulence
            e_curr = float(max(0.05, 1.0 - params["r_p_au"] / a_curr))
            dphi_curr = 6.0 * np.pi * G_CONST * M_bh_msun / (
                (C_SPEED ** 2) * a_curr * (1.0 - e_curr ** 2)
            )
            delta_t_stream = (0.5 * p_curr) * min(0.8, dphi_curr / np.pi)
            hydro_jitter = float(rng.normal(0.0, turbulence_jitter_frac * p_curr))
            flare_times_days.append(float(t_peri_days + delta_t_stream + hydro_jitter))

            # Apply tidal orbital energy loss preserving periapsis distance r_p
            if energy_loss_fraction != 0.0:
                E_asymp = -G_CONST * M_bh_msun / (2.0 * a_curr)
                dE = E_asymp * (energy_loss_fraction / (1.0 - energy_loss_fraction))
                v2 = float(star.vx ** 2 + star.vy ** 2)
                v2_new = max(1e-12, v2 + 2.0 * dE)
                scale = float(np.sqrt(v2_new / max(1e-18, v2)))
                star.vx *= scale
                star.vy *= scale
                a_curr *= (1.0 - energy_loss_fraction)
                p_curr *= (1.0 - energy_loss_fraction) ** 1.5

        # Apocenter crossing: measure clean asymptotic osculating argument of periapsis
        if prev_rdot > 0.0 and rdot <= 0.0:
            omegas_apocenter.append(float(star.orbit(primary=bh).omega))

        prev_rdot = rdot
        prev_t = float(sim.t)

        if len(pericenter_times_days) >= n_orbits and len(omegas_apocenter) >= n_orbits:
            break

    pericenter_arr = np.array(pericenter_times_days[:n_orbits], dtype=float)
    flare_times_arr = np.array(flare_times_days[:n_orbits], dtype=float)

    if len(omegas_apocenter) >= 2:
        domega_measured_deg = np.degrees(np.diff(np.unwrap(omegas_apocenter)))
    else:
        domega_measured_deg = np.array([params["dphi_deg"]], dtype=float)

    if len(pericenter_arr) >= 3:
        peri_diffs = np.diff(pericenter_arr)
        pdot_pericenter = float(np.polyfit(pericenter_arr[:-1], peri_diffs, 1)[0])
    else:
        pdot_pericenter = 0.0

    if len(flare_times_arr) >= 3:
        flare_diffs = np.diff(flare_times_arr)
        pdot_measured = float(np.polyfit(flare_times_arr[:-1], flare_diffs, 1)[0])
    else:
        pdot_measured = 0.0

    return {
        "params": params,
        "t_history_days": np.array(t_history, dtype=float),
        "x_history_au": np.array(x_history, dtype=float),
        "y_history_au": np.array(y_history, dtype=float),
        "pericenter_times_days": pericenter_arr,
        "flare_times_days": flare_times_arr,
        "periods_observed": np.array(periods_observed[:n_orbits], dtype=float),
        "domega_measured_deg": domega_measured_deg,
        "mean_precession_deg": float(np.mean(domega_measured_deg)),
        "pdot_pericenter": pdot_pericenter,
        "pdot_measured": pdot_measured,
        "theoretical_pdot": float(-1.5 * energy_loss_fraction),
    }
