"""
period_search.py – Periodicity Detection Engines & Feature Extraction
======================================================================
Consolidates standard survey period-finding algorithms:
  1. Lomb-Scargle (Scargle 1982, Zechmeister & Kürster 2009, Baluev 2008)
  2. Peak-Interval Method (Direct time-domain inter-burst spacing)
  3. Feature Extractor for ML Reliability Classifier:
     Extracts 10 diagnostic features from candidate periods to separate
     true physical periodicity from harmonics, aliasing, and stochastic noise.
"""

import numpy as np
from astropy.timeseries import LombScargle
from scipy.signal import find_peaks
from scipy.stats import skew
from typing import Optional, Dict, Any, Tuple

from cadence import window_function


def run_lomb_scargle(
    t: np.ndarray,
    y: np.ndarray,
    dy: Optional[np.ndarray] = None,
    p_min: float = 20.0,
    p_max: float = 400.0,
    samples_per_peak: int = 10,
    fap_method: str = "baluev",
) -> Dict[str, Any]:
    """
    Standard Lomb-Scargle periodogram search.
    """
    ls = LombScargle(t, y, dy)
    freq, power = ls.autopower(
        minimum_frequency=1.0 / p_max,
        maximum_frequency=1.0 / p_min,
        samples_per_peak=samples_per_peak,
    )
    best_idx = np.argmax(power)
    best_p = 1.0 / freq[best_idx]
    best_pow = power[best_idx]

    try:
        fap = float(ls.false_alarm_probability(
            best_pow,
            method=fap_method,
            minimum_frequency=1.0 / p_max,
            maximum_frequency=1.0 / p_min,
        ))
    except Exception:
        fap = 1.0

    return {
        "best_period": best_p,
        "best_power": best_pow,
        "best_freq": freq[best_idx],
        "fap": fap,
        "freq": freq,
        "power": power,
        "ls_model": ls,
    }


def run_peak_interval(
    t: np.ndarray,
    y: np.ndarray,
    prominence: float = 0.25,
    distance_days: float = 15.0,
) -> Dict[str, Any]:
    """
    Direct time-domain peak identification and inter-burst period estimation.
    """
    dt_med = np.median(np.diff(t)) if len(t) > 1 else 1.0
    dist_pts = max(1, int(distance_days / max(1e-3, dt_med)))
    idx, _ = find_peaks(y, prominence=prominence, distance=dist_pts)
    peak_times = t[idx]

    if len(peak_times) >= 2:
        diffs = np.diff(peak_times)
        p_med = float(np.median(diffs))
        p_std = float(np.std(diffs))
    else:
        p_med, p_std = np.nan, np.nan

    return {
        "n_peaks": len(peak_times),
        "peak_times": peak_times,
        "period_median": p_med,
        "period_std": p_std,
    }


def extract_period_features(
    t: np.ndarray,
    y: np.ndarray,
    dy: Optional[np.ndarray] = None,
    p_min: float = 20.0,
    p_max: float = 400.0,
) -> Dict[str, float]:
    """
    Extracts rich diagnostic feature vector from light curve and candidate periods.
    Used as inputs for the ML Period Reliability Classifier.

    Features:
      1. log_fap: log10(FAP)
      2. ls_power: Peak Lomb-Scargle power
      3. power_to_mean: Peak power normalized by mean periodogram power (S/N proxy)
      4. second_peak_ratio: Power of 2nd peak / Power of 1st peak
      5. harmonic_ratio: Power near 2*f0 / Power at f0
      6. window_power_at_peak: |W(f_cand)|^2 (Aliasing indicator)
      7. n_peaks: Number of identifiable peaks in time domain
      8. phase_dispersion: PDM-like dispersion of phase-folded curve
      9. flux_skewness: Skewness of photometric distribution
      10. duty_cycle_proxy: Fraction of points above median + 2*sigma
    """
    # 1. Lomb-Scargle
    ls_res = run_lomb_scargle(t, y, dy, p_min=p_min, p_max=p_max)
    f_cand = ls_res["best_freq"]
    p_cand = ls_res["best_period"]
    best_pow = ls_res["best_power"]
    fap = max(1e-100, ls_res["fap"])
    log_fap = float(np.log10(fap))

    # Power ratios
    powers = ls_res["power"]
    freqs = ls_res["freq"]
    mean_pow = float(np.mean(powers))
    power_to_mean = best_pow / (mean_pow + 1e-8)

    # 2nd peak ratio (outside local neighborhood)
    df_step = freqs[1] - freqs[0]
    mask_other = abs(freqs - f_cand) > (5 * df_step)
    second_pow = float(np.max(powers[mask_other])) if mask_other.any() else 0.0
    second_peak_ratio = second_pow / (best_pow + 1e-8)

    # Harmonic ratio (power at 2*f_cand)
    mask_harmonic = abs(freqs - 2 * f_cand) < (3 * df_step)
    harm_pow = float(np.max(powers[mask_harmonic])) if mask_harmonic.any() else 0.0
    harmonic_ratio = harm_pow / (best_pow + 1e-8)

    # Window function power at candidate frequency
    _, win_pow = window_function(t, freqs=np.array([f_cand]))
    win_at_cand = float(win_pow[0])

    # Time-domain peaks
    pk_res = run_peak_interval(t, y, prominence=float(np.std(y) * 0.75))
    n_peaks = float(pk_res["n_peaks"])

    # Phase dispersion
    phase = (t % p_cand) / p_cand
    n_bins = 10
    bins = np.linspace(0, 1, n_bins + 1)
    bin_vars = []
    for j in range(n_bins):
        in_bin = y[(phase >= bins[j]) & (phase < bins[j + 1])]
        if len(in_bin) > 1:
            bin_vars.append(np.var(in_bin))
    phase_disp = float(np.mean(bin_vars) / (np.var(y) + 1e-8)) if bin_vars else 1.0

    # Skewness & duty cycle
    flux_skew = float(skew(y))
    threshold = np.median(y) + 2.0 * np.std(y)
    duty_cycle = float(np.mean(y > threshold))

    return {
        "candidate_period": p_cand,
        "log_fap": log_fap,
        "ls_power": best_pow,
        "power_to_mean": power_to_mean,
        "second_peak_ratio": second_peak_ratio,
        "harmonic_ratio": harmonic_ratio,
        "window_power_at_peak": win_at_cand,
        "n_peaks": n_peaks,
        "phase_dispersion": phase_disp,
        "flux_skewness": flux_skew,
        "duty_cycle": duty_cycle,
    }
