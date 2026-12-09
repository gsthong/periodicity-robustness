import unittest
import numpy as np

from periodicity_bench.metrics import compute_detection_indicators, wilson_score_interval
from periodicity_bench.phase_space import compute_phase, phase_coherence_metric, generate_3d_phase_trajectory
from periodicity_bench.seeding import make_rng


class TestMetricsAndPhase(unittest.TestCase):
    def test_detection_indicators(self):
        ind_ok = compute_detection_indicators(fap=1e-5, p_hat=105.0, p_true=100.0)
        self.assertTrue(ind_ok["d_sig"])
        self.assertTrue(ind_ok["d_correct"])
        self.assertTrue(ind_ok["d_reliable"])

        ind_alias = compute_detection_indicators(fap=1e-8, p_hat=137.7, p_true=100.0)
        self.assertTrue(ind_alias["d_sig"])
        self.assertFalse(ind_alias["d_correct"])
        self.assertFalse(ind_alias["d_reliable"])

        ind_nan = compute_detection_indicators(fap=0.0, p_hat=np.nan, p_true=100.0)
        self.assertFalse(ind_nan["d_reliable"])

    def test_wilson_score_interval_bounds(self):
        for k, n in [(0, 50), (25, 50), (50, 50)]:
            p, lo, hi = wilson_score_interval(k, n, confidence=0.95)
            self.assertGreaterEqual(lo, 0.0)
            self.assertLessEqual(hi, 1.0)
            self.assertLessEqual(lo, p + 1e-12)
            self.assertGreaterEqual(hi, p - 1e-12)

    def test_phase_coherence_clockwork_vs_random(self):
        clockwork = np.arange(10) * 100.0 + 30.0
        coh = phase_coherence_metric(clockwork, P0=100.0)
        self.assertAlmostEqual(coh["vector_strength"], 1.0, places=6)
        self.assertLess(coh["rayleigh_p_value"], 1e-3)

        rng = make_rng(123)
        uniform_phases = rng.uniform(0.0, 100.0, size=200)
        coh_rand = phase_coherence_metric(uniform_phases, P0=100.0)
        self.assertLess(coh_rand["vector_strength"], 0.25)

    def test_3d_phase_trajectory(self):
        t = np.linspace(0.0, 500.0, 100)
        f = np.sin(2.0 * np.pi * t / 100.0)
        cyc, ph, z = generate_3d_phase_trajectory(t, f, P0=100.0)
        self.assertEqual(len(cyc), 100)
        self.assertTrue(np.all((ph >= 0.0) & (ph < 1.0)))
        np.testing.assert_allclose(z, f)


if __name__ == "__main__":
    unittest.main()
