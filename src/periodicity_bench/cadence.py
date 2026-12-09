"""
cadence.py — Observation Cadence Models & Spectral Window Function Engine
=========================================================================

Models sampling schedules across controlled ablation tiers:
  1. Ideal uniform sampling (equispaced ``dt``)
  2. Random dropout (weather / technical losses)
  3. Seasonal gaps (Sun exclusion zone ~80 days every 365.25 days)
  4. Window Function Fourier Transform ``W(f)`` and power spectrum ``|W(f)|^2``
  5. Analytical alias prediction ``|f0 +/- m * f_yr|``
"""

from typing import Optional, Tuple, Dict, List, Any
import numpy as np


def uniform_cadence(
    duration: float = 1000.0,
    step: float = 3.0,
) -> np.ndarray:
    """Ideal uniform equispaced observation epochs in days."""
    n = int(duration / step)
    return np.arange(n, dtype=float) * step


def ztf_cadence(
    duration: float = 1000.0,
    step: float = 3.0,
    dropout_fraction: float = 0.30,
    seasonal_gap: bool = True,
    season_start_doy: float = 200.0,
    season_end_doy: float = 280.0,
    jitter_epoch_days: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Realistic ground-based survey cadence (ZTF-like):
      - Base patrol cadence (e.g. every 3 days) with random schedule jitter
      - Seasonal solar gap (DOY 200 to 280 each 365.25-day year)
      - Weather & quality random dropout fraction (~30%)
    """
    rng = rng or np.random.default_rng(42)
    n = int(duration / step)
    t = np.arange(n, dtype=float) * step + rng.uniform(-jitter_epoch_days, jitter_epoch_days, n)
    t = np.clip(t, 0.0, duration)

    mask = np.ones(n, dtype=bool)

    if seasonal_gap:
        doy = t % 365.25
        season_mask = (doy >= season_start_doy) & (doy <= season_end_doy)
        mask = mask & (~season_mask)

    if dropout_fraction > 0:
        keep_mask = rng.random(n) > dropout_fraction
        mask = mask & keep_mask

    return np.sort(t[mask])


def window_function(
    t_obs: np.ndarray,
    freqs: Optional[np.ndarray] = None,
    f_min: float = 1e-4,
    f_max: float = 0.05,
    n_freqs: int = 5000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute spectral window function power:
      W(f) = (1/N) sum_{k=1}^N exp(-2*pi*i*f*t_k)
      |W(f)|^2 = Re[W(f)]^2 + Im[W(f)]^2

    Returns
    -------
    freqs : np.ndarray
    window_power : np.ndarray in [0, 1]
    """
    if freqs is None:
        freqs = np.linspace(f_min, f_max, n_freqs)

    if len(t_obs) == 0:
        return freqs, np.zeros_like(freqs)

    phase = 2.0 * np.pi * np.outer(freqs, t_obs)
    c = np.mean(np.cos(phase), axis=1)
    s = np.mean(np.sin(phase), axis=1)
    power_w = c ** 2 + s ** 2
    return freqs, power_w


def predict_aliases(
    P0: float,
    f_window: float = 1.0 / 365.25,
    max_order: int = 2,
) -> List[Dict[str, Any]]:
    """
    Compute exact analytical window aliases for a signal of period ``P0``
    convolved with a dominant sampling window frequency ``f_window`` (default 1/365.25 d^-1).
    """
    f0 = 1.0 / P0
    aliases: List[Dict[str, Any]] = []
    for m in range(1, max_order + 1):
        for sign, label in [(-1, f"f0 - {m}*f_yr"), (1, f"f0 + {m}*f_yr")]:
            f_alias = abs(f0 + sign * m * f_window)
            if f_alias > 1e-6:
                p_alias = 1.0 / f_alias
                rel_err = (p_alias - P0) / P0
                aliases.append({
                    "order": m,
                    "label": label,
                    "freq": float(f_alias),
                    "period_days": float(p_alias),
                    "relative_error_pct": float(rel_err * 100.0),
                })
    return aliases
