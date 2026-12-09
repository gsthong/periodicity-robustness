import unittest
import numpy as np

from periodicity_bench.seeding import make_rng
from periodicity_bench.cadence import uniform_cadence, ztf_cadence, window_function, predict_aliases
from periodicity_bench.simulator import SimulationConfig, generate_burst_times, simulate_dataset


class TestSimulatorAndCadence(unittest.TestCase):
    def test_seed_sequence_determinism_and_uniqueness(self):
        r1 = make_rng(1, 2, 3).random(5)
        r2 = make_rng(1, 2, 3).random(5)
        r3 = make_rng(1, 3, 2).random(5)
        np.testing.assert_allclose(r1, r2)
        self.assertFalse(np.allclose(r1, r3))

    def test_burst_times_initial_epoch_and_monotonicity(self):
        for model in ("none", "non_accumulating", "accumulating"):
            rng = make_rng(42)
            bt = generate_burst_times(
                P0=100.0,
                n_flares=10,
                jitter_sigma=12.0,
                jitter_model=model,
                t_start=30.0,
                rng=rng,
            )
            self.assertEqual(len(bt), 10)
            self.assertTrue(np.all(np.diff(bt) > 0.0), f"Non-monotonic burst times for {model}")
            if model in ("none", "accumulating"):
                self.assertAlmostEqual(bt[0], 30.0, places=6)

    def test_ztf_seasonal_gap_exclusion_and_window_peak(self):
        t = ztf_cadence(duration=1200.0, step=3.0, dropout_fraction=0.0, seasonal_gap=True, rng=make_rng(7))
        doy = t % 365.25
        self.assertFalse(np.any((doy >= 200.0) & (doy <= 280.0)))

        freqs = np.linspace(1e-4, 0.01, 2000)
        _, p_win = window_function(t, freqs=freqs)
        f_peak = freqs[int(np.argmax(p_win[freqs > 0.0015])) + int(np.sum(freqs <= 0.0015))]
        self.assertAlmostEqual(f_peak, 1.0 / 365.25, delta=5e-4)

    def test_predict_aliases_100d(self):
        aliases = predict_aliases(P0=100.0, max_order=1)
        periods = sorted([a["period_days"] for a in aliases])
        self.assertAlmostEqual(periods[0], 1.0 / (0.01 + 1.0 / 365.25), places=3)
        self.assertAlmostEqual(periods[1], 1.0 / (0.01 - 1.0 / 365.25), places=3)

    def test_simulate_dataset_shapes(self):
        cfg = SimulationConfig(P0=100.0, n_flares=8, duration=1000.0, seed=99)
        ds = simulate_dataset(cfg)
        self.assertEqual(len(ds["t_obs"]), len(ds["flux"]))
        self.assertEqual(len(ds["t_obs"]), len(ds["flux_err"]))
        self.assertTrue(np.all(np.isfinite(ds["flux"])))


if __name__ == "__main__":
    unittest.main()
