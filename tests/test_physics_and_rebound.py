import unittest
import numpy as np

from periodicity_bench.physics import (
    r_schwarzschild,
    tidal_radius,
    orbital_period_days,
    precession_per_orbit,
    orbit_summary,
    AU,
)
from periodicity_bench.rebound_orbit import simulate_rebound_precession


class TestPhysicsAndRebound(unittest.TestCase):
    def test_analytic_gr_scales(self):
        rs = r_schwarzschild(1e7) / AU
        rt = tidal_radius(1e7) / AU
        self.assertAlmostEqual(rs, 0.197, delta=0.01)
        self.assertAlmostEqual(rt, 1.00, delta=0.05)

        summary = orbit_summary(M_bh_msun=1e7, T_days=115.2, beta=0.90)
        self.assertAlmostEqual(summary["T_days_check"], 115.2, places=2)
        self.assertGreater(summary["dphi_deg"], 10.0)
        self.assertGreater(summary["r_si_au"], summary["r_p_au"])

    def test_rebound_1pn_negative_pdot_and_precession(self):
        res = simulate_rebound_precession(
            M_bh_msun=1e7,
            P_days=115.2,
            n_orbits=8,
            beta=0.90,
            energy_loss_fraction=0.00208,
            turbulence_jitter_frac=0.0,
        )
        self.assertEqual(len(res["pericenter_times_days"]), 8)
        self.assertAlmostEqual(res["pdot_pericenter"], res["theoretical_pdot"], delta=3e-4)
        self.assertLess(res["pdot_measured"], -0.002)
        self.assertGreater(res["mean_precession_deg"], 40.0)


if __name__ == "__main__":
    unittest.main()
