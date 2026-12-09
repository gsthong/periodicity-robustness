import unittest
import numpy as np
import pandas as pd

from periodicity_bench.seeding import make_rng
from periodicity_bench.simulator import SimulationConfig, simulate_dataset
from periodicity_bench.null_models import generate_null_lightcurve
from periodicity_bench.cadence import ztf_cadence
from periodicity_bench.period_search import extract_period_features
from periodicity_bench.reliability_model import PeriodReliabilityClassifier, FEATURE_COLUMNS
from periodicity_bench.real_data import load_asassn14ko_optical, fit_asassn14ko_ephemeris, load_targets_catalog


class TestMLAndRealData(unittest.TestCase):
    def test_feature_extraction_and_classifier(self):
        rows = []
        for i in range(20):
            cfg = SimulationConfig(
                P0=100.0, n_flares=8, duration=1000.0,
                jitter_sigma=2.0 if i < 10 else 28.0,
                jitter_model="accumulating",
                seed=500 + i,
            )
            ds = simulate_dataset(cfg)
            feats = extract_period_features(ds["t_obs"], ds["flux"], ds["flux_err"])
            feats["is_reliable"] = 1 if i < 10 else 0
            rows.append(feats)

        for i in range(10):
            rng = make_rng(900, i)
            t_obs = ztf_cadence(duration=1000.0, step=3.0, rng=rng)
            f, fe = generate_null_lightcurve(t_obs, null_type="drw", rng=rng)
            feats = extract_period_features(t_obs, f, fe)
            feats["is_reliable"] = 0
            rows.append(feats)

        df = pd.DataFrame(rows)
        for col in FEATURE_COLUMNS:
            self.assertTrue(np.all(np.isfinite(df[col].values)), f"Non-finite values in {col}")

        clf = PeriodReliabilityClassifier(model_type="random_forest", random_state=42)
        clf.fit(df[FEATURE_COLUMNS], df["is_reliable"].values)
        probs = clf.predict_proba(df[FEATURE_COLUMNS])
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_real_data_asassn14ko_and_catalog(self):
        cat = load_targets_catalog()
        self.assertIn("ASASSN-14ko", cat["target"].values)

        ds = load_asassn14ko_optical()
        self.assertGreater(ds["n_epochs"], 800)
        eph = fit_asassn14ko_ephemeris(ds["t_days"], ds["flux"], n_bootstrap=50)
        self.assertLess(eph["Pdot_quad"], 0.0)
        self.assertLess(eph["rms_quad"], eph["rms_lin"])


if __name__ == "__main__":
    unittest.main()
