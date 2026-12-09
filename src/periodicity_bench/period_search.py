"""
period_search.py — Periodicity Detection Engines & 12-Feature Diagnostics
=========================================================================

Consolidates survey period-finding algorithms and ML feature extraction:
  1. Lomb-Scargle (Scargle 1982, Zechmeister & Kuerster 2009, Baluev 2008)
  2. Peak-Interval Method (direct time-domain inter-burst spacing)
  3. 12-Feature Diagnostic Extractor for ML Period Reliability Classification:
     Combines spectral significance, window aliasing overlap, phase coherence,
     spectral peak concentration, and time-domain burst morphology.
"""

from typing import Optional, Dict, Any
import numpy as np
from astropy.timeseries import LombScargle
from scipy.signal import find_peaks
from scipy.stats import skew

from .cadence import window_function
from .phase_space import phase_coherence_metric


def run_lomb_scargle(
    t: np.ndarray,
    y: np.ndarray,
    dy: Optional[np.ndarray] = None,
    p_min: float = 20.0,
    p_max: float = 400.0,
    samples_per_peak: int = 10,
    fap_method: str = "baluev",
) -> Dict[str, Any]:
    """Standard Lomb-Scargle periodogram search with Baluev analytical FAP."""
    ls = LombScargle(t, y, dy)
    freq, power = ls.autopower(
        minimum_frequency=1.0 / p_max,
        maximum_frequency=1.0 / p_min,
        samples_per_peak=samples_per_peak,
    )
    best_idx = int(np.argmax(power))
    best_p = float(1.0 / freq[best_idx])
    best_pow = float(power[best_idx])

    try:
        fap = float(
            ls.false_alarm_probability(
                best_pow,
                method=fap_method,
                minimum_frequency=1.0 / p_max,
                maximum_frequency=1.0 / p_min,
            )
        )
        if not np.isfinite(fap):
            fap = 1.0
    except Exception:
        fap = 1.0

    return {
        "best_period": best_p,
        "best_power": best_pow,
        "best_freq": float(freq[best_idx]),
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
    """Direct time-domain peak identification and inter-burst period estimation."""
    dt_med = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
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
        "n_peaks": int(len(peak_times)),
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
    Extract 12 diagnostic features from a light curve and its Lomb-Scargle candidate period:
      1.  log_fap              : log10(max(1e-100, FAP))
      2.  ls_power             : Peak Lomb-Scargle power
      3.  power_to_mean        : Peak power / mean periodogram power
      4.  second_peak_ratio    : 2nd highest distant peak / peak power
      5.  harmonic_ratio       : Power near 2*f_cand / peak power
      6.  window_power_at_peak : |W(f_cand)|^2 sampling window power at candidate frequency
      7.  n_peaks              : Number of detected time-domain burst peaks
      8.  phase_dispersion     : Phase-folded intra-bin variance ratio
      9.  flux_skewness        : Third standardized moment of flux
      10. duty_cycle           : Fraction of points above median + 2*std
      11. peak_rayleigh_r      : Rayleigh vector strength R of time-domain peaks folded at P_cand
      12. spectral_concentration: Power fraction within +/- 3 df of f_cand vs total power
    """
    ls_res = run_lomb_scargle(t, y, dy, p_min=p_min, p_max=p_max)
    f_cand = ls_res["best_freq"]
    p_cand = ls_res["best_period"]
    best_pow = ls_res["best_power"]
    fap = max(1e-100, float(ls_res["fap"]))
    log_fap = float(np.log10(fap))

    powers = ls_res["power"]
    freqs = ls_res["freq"]
    mean_pow = float(np.mean(powers))
    power_to_mean = float(best_pow / (mean_pow + 1e-8))

    df_step = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1e-4
    mask_other = np.abs(freqs - f_cand) > (5.0 * df_step)
    second_pow = float(np.max(powers[mask_other])) if mask_other.any() else 0.0
    second_peak_ratio = float(second_pow / (best_pow + 1e-8))

    mask_harmonic = np.abs(freqs - 2.0 * f_cand) < (3.0 * df_step)
    harm_pow = float(np.max(powers[mask_harmonic])) if mask_harmonic.any() else 0.0
    harmonic_ratio = float(harm_pow / (best_pow + 1e-8))

    # Spectral concentration around main peak (sharp coherent spike vs broad red-noise ridge)
    mask_main_lobe = np.abs(freqs - f_cand) <= (3.0 * df_step)
    total_pow = float(np.sum(powers))
    spectral_concentration = float(np.sum(powers[mask_main_lobe]) / (total_pow + 1e-8))

    _, win_pow = window_function(t, freqs=np.array([f_cand]))
    win_at_cand = float(win_pow[0])

    # Standardize flux for scale- and baseline-invariant time-domain & phase features
    y_std_val = float(np.std(y))
    y_norm = (y - float(np.median(y))) / (y_std_val if y_std_val > 1e-30 else 1.0)

    pk_res = run_peak_interval(t, y_norm, prominence=0.75)
    baseline_days = max(p_cand, float(t[-1] - t[0])) if len(t) > 1 else p_cand
    peaks_per_cycle = float(pk_res["n_peaks"]) / max(1.0, baseline_days / p_cand)
    if pk_res["n_peaks"] >= 2:
        peak_rayleigh_r = float(phase_coherence_metric(pk_res["peak_times"], p_cand)["vector_strength"])
    else:
        peak_rayleigh_r = 0.0

    phase = (t % p_cand) / p_cand
    n_bins = 10
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_vars = []
    for j in range(n_bins):
        in_bin = y_norm[(phase >= bins[j]) & (phase < bins[j + 1])]
        if len(in_bin) > 1:
            bin_vars.append(float(np.var(in_bin)))
    phase_disp = float(np.mean(bin_vars) / (float(np.var(y_norm)) + 1e-8)) if bin_vars else 1.0

    flux_skew = float(skew(y_norm)) if len(y_norm) > 2 and np.std(y_norm) > 0 else 0.0
    duty_cycle = float(np.mean(y_norm > 2.0))

    return {
        "candidate_period": p_cand,
        "log_fap": log_fap,
        "ls_power": best_pow,
        "power_to_mean": power_to_mean,
        "second_peak_ratio": second_peak_ratio,
        "harmonic_ratio": harmonic_ratio,
        "window_power_at_peak": win_at_cand,
        "peaks_per_cycle": peaks_per_cycle,
        "phase_dispersion": phase_disp,
        "flux_skewness": flux_skew,
        "duty_cycle": duty_cycle,
        "peak_rayleigh_r": peak_rayleigh_r,
        "spectral_concentration": spectral_concentration,
    }
