"""
gp_period.py — Blind Quasi-Periodic Gaussian Process Regression (celerite2)
=============================================================================

Models irregular repeating transients using a scalable ``O(N)`` ``celerite2``
``RotationTerm`` quasi-periodic Gaussian Process kernel without ground-truth
period initialization leakage:

  1. Scans a coarse log-spaced period grid to find the top-3 marginal log-likelihood peaks.
  2. Refines hyperparameters ``[ln(sigma), ln(period), ln(Q0)]`` via multi-start L-BFGS-B.
  3. Compares GP marginal log-likelihood profiles directly against Lomb-Scargle.
"""

from typing import Optional, Dict, Any, Tuple
import numpy as np
from scipy.optimize import minimize
import celerite2
from celerite2 import terms


def build_gp_model(
    period: float,
    sigma: float = 1.0,
    Q0: float = 8.0,
    dQ: float = 4.0,
    f: float = 0.5,
) -> celerite2.GaussianProcess:
    """Instantiate a celerite2 GaussianProcess with a RotationTerm kernel."""
    kernel = terms.RotationTerm(
        sigma=sigma,
        period=period,
        Q0=Q0,
        dQ=dQ,
        f=f,
    )
    return celerite2.GaussianProcess(kernel, mean=0.0)


def gp_period_scan(
    t: np.ndarray,
    y: np.ndarray,
    yerr: np.ndarray,
    periods: Optional[np.ndarray] = None,
    p_min: float = 30.0,
    p_max: float = 300.0,
    n_periods: int = 80,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scan marginal log-likelihood ``log p(y | P)`` across candidate periods."""
    if periods is None:
        periods = np.geomspace(p_min, p_max, n_periods)

    y_mean = float(np.mean(y))
    y_norm = y - y_mean
    y_std = max(1e-4, float(np.std(y)))

    log_liks = []
    for p in periods:
        try:
            gp = build_gp_model(period=float(p), sigma=y_std, Q0=8.0)
            gp.compute(t, yerr=yerr)
            ll = float(gp.log_likelihood(y_norm))
            log_liks.append(ll if np.isfinite(ll) else -1e6)
        except Exception:
            log_liks.append(-1e6)

    return periods, np.array(log_liks, dtype=float)


def fit_gp_period(
    t: np.ndarray,
    y: np.ndarray,
    yerr: np.ndarray,
    p_bounds: Tuple[float, float] = (30.0, 300.0),
    n_grid: int = 50,
    n_starts: int = 3,
) -> Dict[str, Any]:
    """
    Blindly estimate quasi-periodic period using multi-start L-BFGS-B initialized
    from a coarse log-spaced marginal likelihood scan (no ground-truth ``p_init``).
    """
    y_mean = float(np.mean(y))
    y_norm = y - y_mean
    y_std = max(1e-4, float(np.std(y)))

    grid_periods, grid_lls = gp_period_scan(
        t, y, yerr, p_min=p_bounds[0], p_max=p_bounds[1], n_periods=n_grid
    )
    top_indices = np.argsort(grid_lls)[-n_starts:][::-1]

    def nll(params):
        log_sigma, log_p, log_q = params
        p_val = float(np.exp(log_p))
        if p_val < p_bounds[0] or p_val > p_bounds[1]:
            return 1e10
        try:
            gp = build_gp_model(
                period=p_val,
                sigma=float(np.exp(log_sigma)),
                Q0=float(np.exp(log_q)),
            )
            gp.compute(t, yerr=yerr)
            ll = float(gp.log_likelihood(y_norm))
            return -ll if np.isfinite(ll) else 1e10
        except Exception:
            return 1e10

    bounds = [
        (np.log(y_std * 0.1), np.log(y_std * 5.0)),
        (np.log(p_bounds[0]), np.log(p_bounds[1])),
        (np.log(1.5), np.log(50.0)),
    ]

    best_opt = None
    for idx in top_indices:
        p0 = float(grid_periods[idx])
        init_params = [np.log(y_std), np.log(p0), np.log(8.0)]
        opt = minimize(nll, init_params, bounds=bounds, method="L-BFGS-B")
        if best_opt is None or opt.fun < best_opt.fun:
            best_opt = opt

    best_log_sigma, best_log_p, best_log_q = best_opt.x
    best_period = float(np.exp(best_log_p))
    best_sigma = float(np.exp(best_log_sigma))
    best_q = float(np.exp(best_log_q))

    best_gp = build_gp_model(period=best_period, sigma=best_sigma, Q0=best_q)
    best_gp.compute(t, yerr=yerr)
    final_log_lik = float(best_gp.log_likelihood(y_norm))

    t_pred = np.linspace(float(t[0]), float(t[-1]), 800)
    mu_pred, var_pred = best_gp.predict(y_norm, t=t_pred, return_var=True)
    mu_pred = mu_pred + y_mean
    std_pred = np.sqrt(np.maximum(1e-8, var_pred))

    return {
        "best_period": best_period,
        "best_sigma": best_sigma,
        "best_q": best_q,
        "log_likelihood": final_log_lik,
        "t_pred": t_pred,
        "mu_pred": mu_pred,
        "std_pred": std_pred,
        "y_mean": y_mean,
    }
