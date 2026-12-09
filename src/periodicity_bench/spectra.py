"""
spectra.py — Synthetic Optical Spectra for Recoiling vs Binary SMBH Diagnostics
==============================================================================

Provides two-Gaussian H-alpha emission-line synthesis and radial-velocity curve
generators comparing a recoiling SMBH against a symmetric binary SMBH.
"""

from typing import Optional
import numpy as np

from .seeding import make_rng

C_KMS = 299792.458
HA_ANGSTROM = 6562.8
OIII_ANGSTROM = 5006.84


def fake_spectrum(
    vel: np.ndarray,
    v_kick: float = 1500.0,
    v_osc: float = 500.0,
    phase: float = 0.0,
    amp_narrow: float = 1.0,
    amp_broad: float = 0.6,
    sigma_narrow: float = 300.0,
    sigma_broad: float = 700.0,
    continuum: float = 0.05,
    noise: float = 0.03,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Synthesize a recoiling-SMBH H-alpha spectrum (host NLR + kicked BLR)."""
    rng = rng or make_rng(3)
    v_broad_center = v_kick + v_osc * np.sin(2.0 * np.pi * phase)
    narrow = amp_narrow * np.exp(-0.5 * ((vel - 0.0) / sigma_narrow) ** 2)
    broad = amp_broad * np.exp(-0.5 * ((vel - v_broad_center) / sigma_broad) ** 2)
    return continuum + narrow + broad + rng.normal(0.0, noise, vel.size)


def fake_spectrum_binary(
    vel: np.ndarray,
    v_sep: float = 2000.0,
    phase: float = 0.0,
    amp1: float = 1.0,
    amp2: float = 0.8,
    sigma: float = 500.0,
    noise: float = 0.03,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Synthesize a symmetric binary SMBH spectrum with anti-phased BLRs."""
    rng = rng or make_rng(4)
    v1 = +(v_sep / 2.0) * np.sin(2.0 * np.pi * phase)
    v2 = -(v_sep / 2.0) * np.sin(2.0 * np.pi * phase)
    return (
        amp1 * np.exp(-0.5 * ((vel - v1) / sigma) ** 2)
        + amp2 * np.exp(-0.5 * ((vel - v2) / sigma) ** 2)
        + rng.normal(0.0, noise, vel.size)
    )


def velocity_time_series(
    phases: np.ndarray,
    v_kick: float = 1500.0,
    v_osc: float = 500.0,
    noise_vel: float = 50.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate broad-line velocity curve for a recoiling SMBH."""
    rng = rng or make_rng(5)
    v = v_kick + v_osc * np.sin(2.0 * np.pi * phases)
    return v + rng.normal(0.0, noise_vel, phases.size)
