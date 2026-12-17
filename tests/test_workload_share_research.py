import unittest
import numpy as np
import pandas as pd
from ai2_nfl_historical_target_share import historical_first_allocation

class WorkloadShareResearch(unittest.TestCase):
    def setUp(self):
        self.skill = pd.DataFrame({"Name":["Lead Back","Reserve Back"],"Position":["RB","RB"]})
        self.profiles = {("SEA","lead back"):{"share":.65,"games":4,"season":2026,"week":15},
                         ("SEA","reserve back"):{"share":.10,"games":4,"season":2026,"week":15}}

    def allocate(self, profiles, strength=1.):
        return historical_first_allocation([12.,8.],5.,self.skill,profiles,
            team="SEA",season=2026,week=15,strength=strength,positions=("RB",),fixed_budget=3.)

    def test_conserves_budget_and_qb_carries(self):
        rates, other, audit = self.allocate(self.profiles)
        self.assertAlmostEqual(sum(rates)+other+3.,28.)
        self.assertGreaterEqual(other,0.)
        self.assertTrue(np.all(rates>=0))

    def test_neutral_is_identity(self):
        rates, other, _ = self.allocate(self.profiles,0.)
        np.testing.assert_array_equal(rates,[12.,8.])
        self.assertEqual(other,5.)

    def test_missing_evidence_is_identity(self):
        rates, other, _ = self.allocate({})
        np.testing.assert_array_equal(rates,[12.,8.])
        self.assertEqual(other,5.)

    def test_stale_evidence_rejected(self):
        from ai2_nfl_auto_baselines import _norm_name
        profiles = {("SEA",_norm_name("Lead Back")):{"share":.65,"games":4,"season":2026,"week":14}}
        with self.assertRaises(ValueError):
            self.allocate(profiles)

if __name__ == "__main__":
    unittest.main()
