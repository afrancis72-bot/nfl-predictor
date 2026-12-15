import unittest
import numpy as np
import pandas as pd
from ai2_nfl_draft_matchup import review_strength, paired_projection_rows, draft_exposure_limit

class DraftMatchupTests(unittest.TestCase):
    def test_strength(self):
        self.assertEqual(review_strength(.25,True),.25)
        self.assertEqual(review_strength(.5,True),.5)
        self.assertEqual(review_strength(0,False),0)
        with self.assertRaises(ValueError): review_strength(.25,False)
        # Full strength is an existing experimental manual-review option.
        self.assertEqual(review_strength(1,True),1.)
        for strength in (.25,.5,1.):
            with self.assertRaises(ValueError): review_strength(strength,False)
        for strength in (-.25,.75,1.25,True):
            with self.assertRaises(ValueError): review_strength(strength,True)
    def test_pair_by_id(self):
        p=pd.DataFrame([dict(ID="a",Name="A",TeamAbbrev="X",Position="RB"),dict(ID="b",Name="B",TeamAbbrev="Y",Position="WR")])
        draws=np.tile([12.,9.],(10000,1))
        neutral=np.tile([8.,10.],(10000,1))
        rows=paired_projection_rows(p,draws,p.iloc[::-1],neutral,seed=47,season=2026,week=12)
        self.assertEqual([r["delta_mean"] for r in rows],[2.,1.])
        with self.assertRaises(ValueError): paired_projection_rows(p,draws,p.iloc[:1],neutral,seed=47,season=2026,week=12)

    def test_fourteen_plus_manual_exposure(self):
        self.assertEqual(int(14*draft_exposure_limit(14)),4)
        self.assertLessEqual((4+1)/15,.35)
        self.assertEqual(draft_exposure_limit(20),.28)
