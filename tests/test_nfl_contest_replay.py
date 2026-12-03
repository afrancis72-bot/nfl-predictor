import unittest
import pandas as pd
import numpy as np
from scripts.backtest_nfl_contest_replay import contest_points,signature,stack,select
class ContestReplayTests(unittest.TestCase):
    def test_explicit_zero_not_missing(self):
        c=pd.DataFrame({"Player":["A","B","Eagles"],"Roster Position":["WR","RB","DST"],"FPTS":[0.,12.,-1.]})
        p=contest_points(c)
        self.assertEqual(p[("a","WR")],0.)
        self.assertEqual(p[("eagles","DST")],-1.)
        self.assertNotIn(("c","WR"),p)
    def test_reject_conflicting_points(self):
        c=pd.DataFrame({"Player":["A","A"],"Roster Position":["WR","WR"],"FPTS":[0.,1.]})
        with self.assertRaisesRegex(ValueError,"Conflicting"):
            contest_points(c)
    def test_stack_and_signature(self):
        c={"players":[{"ID":"2","Position":"WR","TeamAbbrev":"AAA"},
                      {"ID":"1","Position":"QB","TeamAbbrev":"AAA"}]}
        self.assertEqual(signature(c),("1","2"))
        self.assertTrue(stack(c))
        c["players"][0]["TeamAbbrev"]="BBB"
        self.assertFalse(stack(c))
    def test_incomplete_candidates_fail_closed(self):
        with self.assertRaisesRegex(ValueError,"Too few"):
            select([],[],np.zeros((100,0)))
if __name__=="__main__": unittest.main()
