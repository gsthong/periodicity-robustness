"""
periodicity_bench — Periodicity Robustness Benchmark Package
=============================================================

Open-source framework for evaluating the divergence between statistical
significance (R_sig) and physical period recovery (R_reliable) in irregular
astrophysical transients (repeating partial TDEs and X-ray QPEs).
"""

__version__ = "2.0.0"

from .seeding import make_rng
from .cadence import uniform_cadence, ztf_cadence, window_function, predict_aliases
from .simulator import SimulationConfig, generate_burst_times, flare_lightcurve_profile, simulate_dataset
from .metrics import compute_detection_indicators, wilson_score_interval, aggregate_rates
from .phase_space import compute_phase, phase_coherence_metric, generate_3d_phase_trajectory
from .period_search import run_lomb_scargle, run_peak_interval, extract_period_features
from .null_models import generate_damped_random_walk, generate_poisson_flare_times, generate_null_lightcurve
from .reliability_model import PeriodReliabilityClassifier, FEATURE_COLUMNS, FEATURE_COLUMNS_NO_FAP

__all__ = [
    "__version__",
    "make_rng",
    "uniform_cadence",
    "ztf_cadence",
    "window_function",
    "predict_aliases",
    "SimulationConfig",
    "generate_burst_times",
    "flare_lightcurve_profile",
    "simulate_dataset",
    "compute_detection_indicators",
    "wilson_score_interval",
    "aggregate_rates",
    "compute_phase",
    "phase_coherence_metric",
    "generate_3d_phase_trajectory",
    "run_lomb_scargle",
    "run_peak_interval",
    "extract_period_features",
    "generate_damped_random_walk",
    "generate_poisson_flare_times",
    "generate_null_lightcurve",
    "PeriodReliabilityClassifier",
    "FEATURE_COLUMNS",
    "FEATURE_COLUMNS_NO_FAP",
]
