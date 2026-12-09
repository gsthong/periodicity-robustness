"""
simulator.py – Modular, Config-Driven Transient Time-Series Simulator
=====================================================================
Heart of the framework: reproduces realistic non-linear repeating flares
under precise control of physical and observational parameters:

  - Intrinsic period P0
  - Jitter Model:
      * 'none' (clockwork)
      * 'non_accumulating' (Model A: t_n = n*P0 + eps_n)
      * 'accumulating'     (Model B: t_n = t_{n-1} + P0 + eps_n)
  - Period Drift dP/dt (Keplerian orbital energy loss / secular decay)
  - Interval Distribution: Lognormal strictly positive (no time-inversions)
  - Missing Event Rate (fraction of flares completely missed/quenched)
  - Pulse profile: Asymmetric (fast Gaussian rise, exponential decay)
  - Photometric noise / SNR
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any, List
from pathlib import Path
import yaml

from cadence import uniform_cadence, ztf_cadence


@dataclass
class SimulationConfig:
    P0: float = 100.0                   # Nominal period (days)
    n_flares: int = 8                   # Number of flares generated
    duration: float = 1000.0            # Observation baseline (days)
    jitter_sigma: float = 0.0           # Jitter standard deviation (days)
    jitter_model: str = "accumulating"  # 'none' | 'non_accumulating' | 'accumulating'
    period_drift: float = 0.0           # dP/dt secular drift (dimensionless)
    missing_event_rate: float = 0.0     # Fraction of missing bursts
    t_rise: float = 3.0                 # Flare rise timescale (days)
    t_decay: float = 15.0               # Flare decay timescale (days)
    peak_amplitude: float = 1.0         # Flare peak flux
    photometric_noise: float = 0.08     # Relative flux uncertainty (sigma)
    cadence_type: str = "ztf"           # 'uniform' | 'ztf'
    cadence_step: float = 3.0           # Survey visit step (days)
    seasonal_gaps: bool = True          # Enable Sun exclusion gaps
    dropout_fraction: float = 0.30      # Weather/technical dropout
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: Path) -> "SimulationConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data)

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


def generate_burst_times(
    P0: float,
    n_flares: int,
    jitter_sigma: float = 0.0,
    jitter_model: str = "accumulating",
    period_drift: float = 0.0,
    missing_event_rate: float = 0.0,
    t_start: float = 30.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generates physically valid flare arrival times.
    Supports Model A (non-accumulating) and Model B (accumulating).
    Uses lognormal / strict order preservation to prevent event inversions.
    """
    rng = rng or np.random.default_rng(0)

    if jitter_model == "none" or jitter_sigma <= 0:
        # Ideal clockwork with drift: t_n = t_start + n*P0 + 0.5*drift*P0*n^2
        n = np.arange(n_flares)
        times = t_start + n * P0 + 0.5 * period_drift * P0 * (n ** 2)
    elif jitter_model == "non_accumulating":
        # Model A: wobbles around an ideal ephemeris t_n = n*P0 + eps_n
        n = np.arange(n_flares)
        t_ideal = t_start + n * P0 + 0.5 * period_drift * P0 * (n ** 2)
        # Jitter perturbation: truncated to avoid order inversion
        max_pert = 0.45 * P0
        eps = np.clip(rng.normal(0.0, jitter_sigma, n_flares), -max_pert, max_pert)
        times = np.maximum.accumulate(t_ideal + eps)
    elif jitter_model == "accumulating":
        # Model B: errors accumulate cycle to cycle
        # Intervals drawn from lognormal distribution to ensure T_i > 0 strictly
        mu = np.maximum(0.1 * P0, P0 * (1.0 + period_drift * np.arange(n_flares)))
        var = float(jitter_sigma ** 2)
        s2 = np.log(1.0 + var / (mu ** 2))
        s = np.sqrt(s2)
        m = np.log(mu) - 0.5 * s2
        intervals = np.exp(rng.normal(m, s, n_flares))
        times = t_start + np.cumsum(intervals)
    else:
        raise ValueError(f"Unknown jitter model: {jitter_model}")

    # Simulate missing events (quenched accretion or dropout)
    if missing_event_rate > 0 and len(times) > 3:
        keep_mask = rng.random(len(times)) >= missing_event_rate
        # Ensure at least 3 events survive
        if keep_mask.sum() >= 3:
            times = times[keep_mask]

    return np.sort(times)


def flare_lightcurve_profile(
    t: np.ndarray,
    peak_times: np.ndarray,
    amplitudes: Optional[np.ndarray] = None,
    t_rise: float = 3.0,
    t_decay: float = 15.0,
    baseline: float = 0.0,
) -> np.ndarray:
    """
    Computes smooth flare flux profile:
      F(t) = A * exp(-0.5 * ((t - t0)/t_rise)^2)  for t < t0
      F(t) = A * exp(-(t - t0)/t_decay)           for t >= t0
    """
    if amplitudes is None:
        amplitudes = np.ones(len(peak_times))

    flux = np.full_like(t, baseline, dtype=float)
    for t0, amp in zip(peak_times, amplitudes):
        dt = t - t0
        rise = amp * np.exp(-0.5 * (dt / t_rise) ** 2)
        decay = amp * np.exp(-dt / t_decay)
        flux += np.where(dt < 0, rise, decay)

    return flux


def simulate_dataset(config: SimulationConfig) -> Dict[str, Any]:
    """
    Full pipeline simulator: produces cadence, burst times, flux, and uncertainties
    from a single reproducible configuration object.
    """
    rng = np.random.default_rng(config.seed)

    # 1. Observation epochs (Cadence)
    if config.cadence_type == "uniform":
        t_obs = uniform_cadence(duration=config.duration, step=config.cadence_step)
    else:
        t_obs = ztf_cadence(
            duration=config.duration,
            step=config.cadence_step,
            dropout_fraction=config.dropout_fraction,
            seasonal_gap=config.seasonal_gaps,
            rng=rng,
        )

    # 2. Flare arrival times
    burst_times = generate_burst_times(
        P0=config.P0,
        n_flares=config.n_flares,
        jitter_sigma=config.jitter_sigma,
        jitter_model=config.jitter_model,
        period_drift=config.period_drift,
        missing_event_rate=config.missing_event_rate,
        rng=rng,
    )

    # 3. Flare amplitudes (lognormal variation ~15%)
    amps = config.peak_amplitude * np.exp(rng.normal(0.0, 0.15, len(burst_times)))

    # 4. Light curve synthesis + Gaussian noise
    clean_flux = flare_lightcurve_profile(
        t=t_obs,
        peak_times=burst_times,
        amplitudes=amps,
        t_rise=config.t_rise,
        t_decay=config.t_decay,
    )

    noise_err = np.full_like(t_obs, config.photometric_noise)
    noisy_flux = clean_flux + rng.normal(0.0, config.photometric_noise, len(t_obs))

    return {
        "config": config,
        "t_obs": t_obs,
        "flux": noisy_flux,
        "flux_err": noise_err,
        "clean_flux": clean_flux,
        "burst_times": burst_times,
        "amplitudes": amps,
        "true_period": config.P0,
    }
