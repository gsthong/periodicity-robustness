"""
phase_space.py — Phase Coherence Analysis & 3D Phase-Time-Flux Diagnostics
==========================================================================

Quantifies how orbital timing jitter and secular period drift progressively
destroy phase coherence over time:

  1. Folded Phase: ``phi(t) = ((t - t0) / P0) mod 1``
  2. Rayleigh Vector Strength (Circular Mean Resultant Length ``R`` in ``[0, 1]``):
     ``R = (1/N) * |sum_{j=1}^N exp(2*pi*i*phi_j)|``
     - ``R = 1.0`` -> Perfect clockwork phase coherence
     - ``R -> 0.0`` -> Total phase decoherence / chaotic diffusion
  3. Rayleigh test p-value (Berens 2009 / Mardia & Jupp finite-N correction)
  4. 3D Phase-Time-Flux Coordinate Engine: ``(t/P0, phi(t), flux)``
"""

from typing import Tuple, Dict
import numpy as np


def compute_phase(t: np.ndarray, P0: float, t0: float = 0.0) -> np.ndarray:
    """Compute orbital phase in [0, 1) normalized by period ``P0``."""
    return ((t - t0) / P0) % 1.0


def phase_coherence_metric(burst_times: np.ndarray, P0: float, t0: float = 0.0) -> Dict[str, float]:
    """
    Compute circular statistics of flare arrival phases:
      - ``vector_strength`` (Rayleigh R in [0, 1])
      - ``circular_variance`` (1 - R)
      - ``circular_std`` (sqrt(-2 * ln(R)))
      - ``mean_phase`` in [0, 1)
      - ``rayleigh_p_value``
    """
    n = len(burst_times)
    if n == 0:
        return {
            "vector_strength": 0.0,
            "circular_variance": 1.0,
            "circular_std": float(np.pi),
            "mean_phase": 0.0,
            "rayleigh_p_value": 1.0,
        }

    phases = compute_phase(burst_times, P0, t0=t0)
    angles = 2.0 * np.pi * phases

    c_mean = float(np.mean(np.cos(angles)))
    s_mean = float(np.mean(np.sin(angles)))
    R = float(np.hypot(c_mean, s_mean))
    circ_var = 1.0 - R
    circ_std = float(np.sqrt(max(0.0, -2.0 * np.log(max(1e-6, R)))))

    # Finite-sample Rayleigh test p-value approximation (Zar 1999)
    z = n * (R ** 2)
    p_val = float(
        np.exp(-z) * (
            1.0
            + (2.0 * z - z ** 2) / (4.0 * n)
            - (24.0 * z - 132.0 * (z ** 2) + 76.0 * (z ** 3) - 9.0 * (z ** 4)) / (288.0 * (n ** 2))
        )
    )
    p_val = float(np.clip(p_val, 0.0, 1.0))

    return {
        "vector_strength": R,
        "circular_variance": circ_var,
        "circular_std": circ_std,
        "mean_phase": float((np.arctan2(s_mean, c_mean) / (2.0 * np.pi)) % 1.0),
        "rayleigh_p_value": p_val,
    }


def generate_3d_phase_trajectory(
    t_obs: np.ndarray,
    flux: np.ndarray,
    P0: float,
    t0: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Transform light curve into 3D phase-time-flux coordinates:
      X = (t_obs - t0) / P0 (Normalized cycle count)
      Y = phi (Orbital phase in [0, 1))
      Z = flux (Photometric signal)
    """
    cycle_time = (t_obs - t0) / P0
    phase = compute_phase(t_obs, P0, t0=t0)
    return cycle_time, phase, flux
