import unittest
import numpy as np
from ai2_nfl_joint_target_share import reconcile_other_share,SOURCE

class OtherShareTests(unittest.TestCase):
    def profile(self):
        return dict(source=SOURCE,season=2026,week=3,games=[
            dict(season=2026,week=1,attempts=30,targets={"alpha":10,"beta":12,"omitted":4},unattributed=4),
            dict(season=2026,week=2,attempts=30,targets={"alpha":9,"beta":15},unattributed=6)])
    def test_common_denominator_reduces_excess_other(self):
        x,o,d=reconcile_other_share([10.,12.],14.,["Alpha","Beta"],self.profile(),season=2026,week=3)
        self.assertLess(o,14.)
        self.assertAlmostEqual(x.sum()+o,36.)
        self.assertAlmostEqual(x[0]/x[1],10/12)
        self.assertEqual(d["matched_team_games"],2)
    def test_no_future_data(self):
        p=self.profile();p["games"][1]["week"]=3
        with self.assertRaises(ValueError):reconcile_other_share([10.,12.],14.,["Alpha","Beta"],p,season=2026,week=3)
    def test_no_profile_neutral(self):
        x,o,d=reconcile_other_share([10.,12.],14.,["Alpha","Beta"],None,season=2026,week=3)
        np.testing.assert_allclose(x,[10.,12.]);self.assertEqual(o,14.)
