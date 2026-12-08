import unittest
import numpy as np
import pandas as pd
from ai2_nfl_historical_target_share import historical_first_allocation

class HistoricalFirstTests(unittest.TestCase):
    def test_target_shares_preserve_non_wr_and_total(self):
        skill=pd.DataFrame([{"Name":"Example WR","Position":"WR"},{"Name":"Example RB","Position":"RB"}])
        profiles={("AAA","example wr"):{"season":2026,"week":10,"games":5,"share":.25}}
        a,o,diag=historical_first_allocation([5.,8.],19.,skill,profiles,team="AAA",season=2026,week=10,strength=1.)
        np.testing.assert_allclose(a,[8.,8.])
        self.assertAlmostEqual(o,16.)
        self.assertAlmostEqual(a.sum()+o,32.)
    def test_other_floor_and_missing_evidence(self):
        skill=pd.DataFrame([{"Name":"Example WR","Position":"WR"},{"Name":"Unknown WR","Position":"WR"}])
        profiles={("AAA","example wr"):{"season":2026,"week":10,"games":4,"share":.9}}
        a,o,diag=historical_first_allocation([5.,10.],1.,skill,profiles,team="AAA",season=2026,week=10,strength=1.)
        self.assertAlmostEqual(o,.8)
        self.assertAlmostEqual(a[1],10.)
        self.assertAlmostEqual(a.sum()+o,16.)
    def test_future_profile_rejected(self):
        skill=pd.DataFrame([{"Name":"Example WR","Position":"WR"}])
        with self.assertRaisesRegex(ValueError,"dated"):
            historical_first_allocation([5.],10.,skill,{("AAA","example wr"):{"season":2026,"week":11,"games":4,"share":.3}},team="AAA",season=2026,week=10,strength=1.)
