"""
metrics.py — Formal Evaluation Framework for Periodicity Recovery
=================================================================

Core Thesis: Statistical Periodicity (R_sig) != Physical Period Recovery (R_reliable)

Formal definitions:
  - D_sig      = 1[FAP < alpha]               (statistical significance)
  - D_correct  = 1[|P_hat - P0| / P0 < eps]   (physical period recovery within tolerance)
  - D_reliable = D_sig * D_correct            (statistically significant AND physically true)

Corresponding rates:
  - R_sig      = P(D_sig = 1)
  - R_period   = P(D_correct = 1)
  - R_reliable = P(D_reliable = 1)
"""

from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
from scipy.stats import norm


def compute_detection_indicators(
    fap: float,
    p_hat: float,
    p_true: float,
    fap_threshold: float = 0.01,
    epsilon: float = 0.15,
) -> Dict[str, Any]:
    """Compute binary detection indicators and relative period error for a single candidate."""
    if np.isnan(p_hat) or p_hat <= 0 or p_true <= 0:
        return {
            "period_error": np.nan,
            "d_sig": False,
            "d_correct": False,
            "d_reliable": False,
        }

    period_error = float(abs(p_hat - p_true) / p_true)
    d_sig = bool(np.isfinite(fap) and fap < fap_threshold)
    d_correct = bool(period_error < epsilon)
    d_reliable = bool(d_sig and d_correct)

    return {
        "period_error": period_error,
        "d_sig": d_sig,
        "d_correct": d_correct,
        "d_reliable": d_reliable,
    }


def wilson_score_interval(
    k: int,
    n: int,
    confidence: float = 0.95,
) -> Tuple[float, float, float]:
    """
    Compute Wilson score interval for binomial proportion ``p = k / n``.

    Returns
    -------
    p, ci_low, ci_high (clipped to [0, 1])
    """
    if n <= 0:
        return 0.0, 0.0, 0.0

    p = float(k) / float(n)
    z = float(norm.ppf(0.5 + confidence / 2.0))
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p)) / n + (z ** 2) / (4.0 * (n ** 2)))) / denom
    return p, max(0.0, float(center - half)), min(1.0, float(center + half))


def aggregate_rates(
    df: pd.DataFrame,
    group_col: str,
    method_prefix: str = "ls_",
) -> pd.DataFrame:
    """
    Aggregate significance, period-recovery, and reliable-detection rates
    along with Wilson 95% confidence intervals and error percentiles (16, 50, 84%).
    """
    rows = []
    sig_col = f"{method_prefix}d_sig"
    cor_col = f"{method_prefix}d_correct"
    rel_col = f"{method_prefix}d_reliable"
    err_col = f"{method_prefix}period_error"

    for val, grp in df.groupby(group_col):
        n = int(len(grp))
        k_sig = int(grp[sig_col].sum())
        k_cor = int(grp[cor_col].sum())
        k_rel = int(grp[rel_col].sum())

        r_sig, sig_lo, sig_hi = wilson_score_interval(k_sig, n)
        r_cor, cor_lo, cor_hi = wilson_score_interval(k_cor, n)
        r_rel, rel_lo, rel_hi = wilson_score_interval(k_rel, n)

        err_clean = grp[err_col].dropna()
        p50 = float(err_clean.median()) if len(err_clean) > 0 else np.nan
        p16 = float(err_clean.quantile(0.16)) if len(err_clean) > 0 else np.nan
        p84 = float(err_clean.quantile(0.84)) if len(err_clean) > 0 else np.nan

        rows.append({
            group_col: val,
            "n_samples": n,
            "r_sig": r_sig,
            "sig_ci_low": sig_lo,
            "sig_ci_high": sig_hi,
            "r_period": r_cor,
            "period_ci_low": cor_lo,
            "period_ci_high": cor_hi,
            "r_reliable": r_rel,
            "reliable_ci_low": rel_lo,
            "reliable_ci_high": rel_hi,
            "error_p50": p50,
            "error_p16": p16,
            "error_p84": p84,
        })

    return pd.DataFrame(rows)
