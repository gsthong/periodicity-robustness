"""
simulator.py — Modular, Config-Driven Transient Time-Series Simulator
=====================================================================

Reproduces realistic non-linear repeating flares under precise control of
physical and observational parameters:

  - Intrinsic period ``P0``
  - Jitter Model:
      * ``'none'`` (ideal clockwork)
      * ``'non_accumulating'`` (Model A: ``t_n = t_0 + n*P0 + eps_n``)
      * ``'accumulating'``     (Model B: ``t_n = t_{n-1} + Delta_t_n``, lognormal positive intervals)
  - Secular period drift ``dP/dt`` (Keplerian orbital energy loss)
  - Missing event rate (quenched/missed flares)
  - Asymmetric flare profile (Gaussian rise, exponential decay)
  - Photometric noise / SNR
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any
import numpy as np
import yaml

from .cadence import uniform_cadence, ztf_cadence
from .seeding import make_rng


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
    Generate physically valid, monotonically increasing flare arrival times.

    All models anchor the first burst around ``t_start``:
      - ``none``: ``t_n = t_start + n * P0 + 0.5 * dP/dt * P0 * n^2``
      - ``non_accumulating`` (Model A): ``t_ideal + eps_n`` with clipped Gaussian wobble
      - ``accumulating`` (Model B): ``t_0 = t_start``, followed by ``n_flares - 1``
        strictly positive lognormal inter-arrival intervals with mean
        ``mu_k = max(0.1 * P0, P0 * (1 + dP/dt * k))`` and standard deviation ``jitter_sigma``.
    """
    rng = rng or make_rng(0)
    if n_flares <= 0:
        return np.array([], dtype=float)
    if n_flares == 1:
        return np.array([float(t_start)], dtype=float)

    if jitter_model == "none" or jitter_sigma <= 0:
        n = np.arange(n_flares, dtype=float)
        times = t_start + n * P0 + 0.5 * period_drift * P0 * (n ** 2)
    elif jitter_model == "non_accumulating":
        n = np.arange(n_flares, dtype=float)
        t_ideal = t_start + n * P0 + 0.5 * period_drift * P0 * (n ** 2)
        max_pert = 0.45 * P0
        eps = np.clip(rng.normal(0.0, jitter_sigma, n_flares), -max_pert, max_pert)
        times = np.maximum.accumulate(t_ideal + eps)
    elif jitter_model == "accumulating":
        # Anchor t_0 at t_start and draw n_flares - 1 positive lognormal intervals
        k = np.arange(n_flares - 1, dtype=float)
        mu = np.maximum(0.1 * P0, P0 * (1.0 + period_drift * k))
        var = float(jitter_sigma ** 2)
        s2 = np.log(1.0 + var / (mu ** 2))
        s = np.sqrt(s2)
        m = np.log(mu) - 0.5 * s2
        intervals = np.exp(rng.normal(m, s))
        times = np.concatenate([[t_start], t_start + np.cumsum(intervals)])
    else:
        raise ValueError(f"Unknown jitter model: {jitter_model}")

    # Simulate missing events (quenched accretion or dropout)
    if missing_event_rate > 0 and len(times) > 3:
        keep_mask = rng.random(len(times)) >= missing_event_rate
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
    Compute smooth asymmetric flare flux profile:
      F(t) = A * exp(-0.5 * ((t - t0)/t_rise)^2)  for t < t0
      F(t) = A * exp(-(t - t0)/t_decay)           for t >= t0
    """
    if amplitudes is None:
        amplitudes = np.ones(len(peak_times), dtype=float)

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
    rng = make_rng(config.seed)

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

    burst_times = generate_burst_times(
        P0=config.P0,
        n_flares=config.n_flares,
        jitter_sigma=config.jitter_sigma,
        jitter_model=config.jitter_model,
        period_drift=config.period_drift,
        missing_event_rate=config.missing_event_rate,
        rng=rng,
    )

    amps = config.peak_amplitude * np.exp(rng.normal(0.0, 0.15, len(burst_times)))

    clean_flux = flare_lightcurve_profile(
        t=t_obs,
        peak_times=burst_times,
        amplitudes=amps,
        t_rise=config.t_rise,
        t_decay=config.t_decay,
    )

    noise_err = np.full_like(t_obs, config.photometric_noise, dtype=float)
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
