"""
null_models.py — Null Hypothesis Light Curve Generators
=======================================================

Generates physically motivated non-periodic null processes to measure the
empirical False Alarm Rate (FAR) of periodicity algorithms:

  1. Null 1: Damped Random Walk (DRW) / AGN Red Noise (Kelly+ 2009)
     Characterized by power spectrum ``P(f) ~ f^-2`` above the break frequency.
  2. Null 2: Stationary Poisson Random Bursts
     Flares arrive at uniform random times with minimum separation and no orbital clock.
"""

from typing import Optional, Tuple
import numpy as np

from .simulator import flare_lightcurve_profile
from .seeding import make_rng


def generate_damped_random_walk(
    t_obs: np.ndarray,
    tau_decorr: float = 150.0,
    sigma_drw: float = 0.20,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Simulate a continuous-time Ornstein-Uhlenbeck (Damped Random Walk) process:
      x(t + dt) = x(t) * exp(-dt / tau) + sigma_drw * sqrt(1 - exp(-2*dt/tau)) * eps
    Normalized to [0, 1] flux amplitude.
    """
    rng = rng or make_rng(0)
    n = len(t_obs)
    if n == 0:
        return np.array([], dtype=float)

    x = np.zeros(n, dtype=float)
    x[0] = rng.normal(0.0, sigma_drw)

    for i in range(1, n):
        dt = max(0.0, float(t_obs[i] - t_obs[i - 1]))
        decay = np.exp(-dt / tau_decorr)
        variance = (sigma_drw ** 2) * (1.0 - np.exp(-2.0 * dt / tau_decorr))
        x[i] = x[i - 1] * decay + rng.normal(0.0, np.sqrt(max(1e-12, variance)))

    x_pos = x - x.min()
    return x_pos / (x_pos.max() + 1e-8)


def generate_poisson_flare_times(
    duration: float,
    expected_n_flares: int = 8,
    min_separation: float = 20.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generate stochastic flare arrival times from a stationary hard-core Poisson
    process with minimum separation and no underlying periodic clockwork.
    """
    rng = rng or make_rng(0)
    times = []
    attempts = 0
    while len(times) < expected_n_flares and attempts < 10000:
        attempts += 1
        t_cand = float(rng.uniform(20.0, max(25.0, duration - 20.0)))
        if all(abs(t_cand - ex) >= min_separation for ex in times):
            times.append(t_cand)
    times.sort()
    return np.array(times, dtype=float)


def generate_null_lightcurve(
    t_obs: np.ndarray,
    null_type: str = "drw",
    noise_sigma: float = 0.08,
    tau_decorr: float = 150.0,
    expected_n_flares: int = 8,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Synthesize complete null light curve ``(flux, flux_err)``.
    ``null_type``: ``'drw'`` (AGN red noise) or ``'poisson_flares'`` (stochastic bursts).
    """
    rng = rng or make_rng(0)
    duration = float(t_obs[-1] - t_obs[0]) if len(t_obs) > 1 else 1000.0

    if null_type == "drw":
        clean_flux = generate_damped_random_walk(t_obs, tau_decorr=tau_decorr, rng=rng)
    elif null_type == "poisson_flares":
        times = generate_poisson_flare_times(
            duration=duration, expected_n_flares=expected_n_flares, rng=rng
        )
        amps = np.exp(rng.normal(0.0, 0.15, len(times)))
        clean_flux = flare_lightcurve_profile(t_obs, peak_times=times, amplitudes=amps)
    else:
        raise ValueError(f"Unknown null_type: {null_type}")

    noise = rng.normal(0.0, noise_sigma, len(t_obs))
    flux = clean_flux + noise
    flux_err = np.full_like(t_obs, noise_sigma, dtype=float)
    return flux, flux_err
