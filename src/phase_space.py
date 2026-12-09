"""
phase_space.py – Phase Coherence Analysis & 3D Phase-Time-Flux Diagnostics
==========================================================================
Visualizes and quantifies how orbital timing jitter and period drift
progressively destroy phase coherence over time:

  1. Folded Phase: phi(t) = (t / P0) mod 1
  2. Phase Vector Strength (Circular Mean Resultant Length R in [0, 1]):
     R = (1/N) * |sum_{j=1}^N exp(2*pi*i*phi_j)|
     - R = 1.0 -> Perfect clockwork phase coherence
     - R -> 0.0 -> Total phase decoherence / chaotic diffusion
  3. 3D Phase-Time-Flux Coordinate Engine:
     X = t / P0 (Epoch cycles)
     Y = phi(t) (Phase in [0, 1])
     Z = Flux
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional


def compute_phase(t: np.ndarray, P0: float, t0: float = 0.0) -> np.ndarray:
    """Computes orbital phase in [0, 1) normalized by P0."""
    return ((t - t0) / P0) % 1.0


def phase_coherence_metric(burst_times: np.ndarray, P0: float) -> Dict[str, float]:
    """
    Computes circular statistics of flare arrival phases:
      - Mean phase angle theta_bar
      - Vector strength R in [0, 1] (coherence metric)
      - Circular variance S = 1 - R
      - Circular standard deviation s_circ = sqrt(-2 * ln(R))
    """
    if len(burst_times) == 0:
        return {"vector_strength": 0.0, "circular_variance": 1.0, "circular_std": np.pi}

    phases = compute_phase(burst_times, P0)
    angles = 2.0 * np.pi * phases

    # Circular mean resultant vector
    c_mean = np.mean(np.cos(angles))
    s_mean = np.mean(np.sin(angles))
    R = float(np.hypot(c_mean, s_mean))
    circ_var = 1.0 - R
    circ_std = float(np.sqrt(max(0.0, -2.0 * np.log(max(1e-6, R)))))

    return {
        "vector_strength": R,
        "circular_variance": circ_var,
        "circular_std": circ_std,
        "mean_phase": float((np.arctan2(s_mean, c_mean) / (2.0 * np.pi)) % 1.0),
    }


def generate_3d_phase_trajectory(
    t_obs: np.ndarray,
    flux: np.ndarray,
    P0: float,
    t0: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Transforms light curve into 3D phase-time-flux coordinates:
      X = t_obs / P0 (Normalized cycle count)
      Y = phi (Orbital phase in [0, 1])
      Z = flux (Photometric signal)
    """
    cycle_time = (t_obs - t0) / P0
    phase = compute_phase(t_obs, P0, t0=t0)
    return cycle_time, phase, flux
