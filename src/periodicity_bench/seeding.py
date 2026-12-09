"""
seeding.py — Collision-Free Deterministic Random Number Generation
==================================================================

Uses ``numpy.random.SeedSequence`` over arbitrary integer tuples so that
parameter sweeps never suffer from additive seed collisions
(e.g., ``jr * 1000 + trial`` producing identical seeds across cells).
"""

import numpy as np


def make_rng(*keys: int) -> np.random.Generator:
    """Create a deterministic ``np.random.Generator`` from one or more integer keys."""
    norm_keys = [abs(int(k)) for k in keys]
    if not norm_keys:
        norm_keys = [0]
    seq = np.random.SeedSequence(norm_keys)
    return np.random.default_rng(seq)
