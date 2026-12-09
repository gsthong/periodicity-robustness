"""
real_data.py — Observational Catalogs, ASASSN-14ko Ephemeris, & ZTF Loaders
===========================================================================

Provides deterministic offline access to empirical repeating TDE and QPE datasets:
  - ASASSN-14ko (Payne et al. 2021, ASAS-SN V & g optical photometry)
  - Targets Master Catalog (ASASSN-14ko, AT2020vdq, AT2022dbl, AT2024tvd, AT2018fyk)
  - QPE Jitter Priors (eRO-QPE1, eRO-QPE2, ASASSN-14ko)
  - Quadratic O-C Ephemeris fitter with bootstrap 1-sigma uncertainties
"""

from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from .seeding import make_rng

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"


def load_targets_catalog(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load the master catalog of repeating TDEs and off-nuclear candidates."""
    return pd.read_csv(raw_dir / "targets_master_catalog.csv")


def load_qpe_priors(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load empirical jitter priors for eRO-QPE1, eRO-QPE2, and ASASSN-14ko."""
    return pd.read_csv(raw_dir / "qpe_jitter_priors.csv")


def load_asassn14ko_optical(raw_dir: Path = RAW_DIR) -> Dict[str, Any]:
    """Load ASAS-SN V & g band optical photometry for ASASSN-14ko (Payne+ 2021)."""
    p21_file = raw_dir / "ASASSN-14ko_payne2021_asassn_photometry.csv"
    if not p21_file.exists():
        raise FileNotFoundError(f"Missing {p21_file}")

    df21 = pd.read_csv(p21_file)
    opt = df21[df21["Band"].isin(["V", "g"])].dropna(subset=["JD", "Flambda"]).sort_values("JD")
    t_mjd = opt["JD"].values.astype(float) - 2400000.5
    flux = opt["Flambda"].values.astype(float)
    flux_err = (
        opt["e_Flambda"].values.astype(float)
        if "e_Flambda" in opt.columns
        else np.full_like(flux, flux.std() * 0.05)
    )
    t_days = t_mjd - t_mjd[0]
    return {
        "df": opt.reset_index(drop=True),
        "t_mjd": t_mjd,
        "t_days": t_days,
        "flux": flux,
        "flux_err": flux_err,
        "duration": float(t_days[-1]),
        "n_epochs": int(len(opt)),
    }


def load_alerce_detections(target_name: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load cached ZTF detections from ALeRCE for AT2020vdq, AT2022dbl, or AT2024tvd."""
    path = raw_dir / f"{target_name}_alerce_detections.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    return pd.read_csv(path)


def prep_mag_lightcurve(
    df: pd.DataFrame,
    mjd_col: str = "mjd",
    mag_col: str = "magpsf",
    err_col: str = "sigmapsf",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert magnitude light curve to normalized linear flux ``(t, flux, flux_err)``."""
    df = df.dropna(subset=[mjd_col, mag_col, err_col]).copy()
    df = df[(df[err_col] > 0) & (df[err_col] < 1.0)].sort_values(mjd_col)
    t = df[mjd_col].values.astype(float)
    t = t - t[0]
    flux = 10.0 ** (-0.4 * df[mag_col].values.astype(float))
    flux_e = np.abs(flux * 0.4 * np.log(10.0) * df[err_col].values.astype(float))
    med = float(np.median(flux))
    if med > 0:
        flux /= med
        flux_e /= med
    return t, flux, flux_e


def fit_asassn14ko_ephemeris(
    t_days: np.ndarray,
    flux: np.ndarray,
    p_ref: float = 115.2,
    bandwidth: float = 4.0,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Extract outburst peak epochs via Gaussian kernel smoothing and fit both linear
    and quadratic O-C ephemerides with bootstrap 1-sigma uncertainties:
      - Linear    : t_n = t0 + n * P_lin
      - Quadratic : t_n = t0 + n * P0 + 0.5 * Pdot * P0 * n^2
    """
    duration = float(t_days[-1])
    t_eval = np.linspace(0.0, duration, int(duration * 2))
    smooth_flux = np.zeros_like(t_eval)
    for i, te in enumerate(t_eval):
        dt = t_days - te
        w = np.exp(-0.5 * (dt / bandwidth) ** 2)
        sw = float(w.sum())
        smooth_flux[i] = float((w * flux).sum() / sw) if sw > 0 else np.nan

    peak_idx, _ = find_peaks(
        smooth_flux,
        distance=int(p_ref * 0.7 * 2),
        prominence=float(np.nanstd(smooth_flux) * 0.7),
    )
    peak_t = t_eval[peak_idx]
    n_cycle = np.round((peak_t - peak_t[0]) / p_ref)

    def resid_lin(p):
        t0, P = p
        return peak_t - (t0 + n_cycle * P)

    res_lin = least_squares(resid_lin, [peak_t[0], p_ref])
    t0_lin, P_lin = float(res_lin.x[0]), float(res_lin.x[1])
    omc_lin = res_lin.fun
    rms_lin = float(np.sqrt(np.mean(omc_lin ** 2)))

    def resid_quad(p):
        t0, P, Pdot = p
        return peak_t - (t0 + n_cycle * P + 0.5 * Pdot * P * (n_cycle ** 2))

    res_quad = least_squares(resid_quad, [peak_t[0], p_ref, -0.0026])
    t0_quad, P_quad, Pdot_quad = float(res_quad.x[0]), float(res_quad.x[1]), float(res_quad.x[2])
    omc_quad = res_quad.fun
    rms_quad = float(np.sqrt(np.mean(omc_quad ** 2)))
    jitter_ratio = float(rms_quad / P_quad)

    # Residual-resampling bootstrap for 1-sigma parameter uncertainties
    rng = make_rng(seed)
    boot_p, boot_pdot, boot_jr = [], [], []
    for _ in range(n_bootstrap):
        resampled = (t0_quad + n_cycle * P_quad + 0.5 * Pdot_quad * P_quad * (n_cycle ** 2)) + rng.choice(
            omc_quad, size=len(peak_t), replace=True
        )
        r_b = least_squares(
            lambda p: resampled - (p[0] + n_cycle * p[1] + 0.5 * p[2] * p[1] * (n_cycle ** 2)),
            [t0_quad, P_quad, Pdot_quad],
        )
        b_rms = float(np.sqrt(np.mean(r_b.fun ** 2)))
        boot_p.append(float(r_b.x[1]))
        boot_pdot.append(float(r_b.x[2]))
        boot_jr.append(float(b_rms / r_b.x[1]))

    # Exact quadratic curve relative to the linear ephemeris (O_quad - C_lin)
    n_fine = np.linspace(float(n_cycle.min()), float(n_cycle.max()), 120)
    quad_model_vs_lin = (t0_quad - t0_lin) + n_fine * (P_quad - P_lin) + 0.5 * Pdot_quad * P_quad * (n_fine ** 2)

    return {
        "peak_t": peak_t,
        "n_cycle": n_cycle,
        "n_flares_detected": int(len(peak_t)),
        "t0_lin": t0_lin,
        "P_lin": P_lin,
        "omc_lin": omc_lin,
        "rms_lin": rms_lin,
        "t0_quad": t0_quad,
        "P_quad": P_quad,
        "P_quad_err": float(np.std(boot_p)),
        "Pdot_quad": Pdot_quad,
        "Pdot_quad_err": float(np.std(boot_pdot)),
        "omc_quad": omc_quad,
        "rms_quad": rms_quad,
        "jitter_ratio": jitter_ratio,
        "jitter_ratio_err": float(np.std(boot_jr)),
        "n_fine": n_fine,
        "quad_model_vs_lin": quad_model_vs_lin,
    }
