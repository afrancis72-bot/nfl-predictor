import unittest
import numpy as np
import pandas as pd
from ai2_nfl_showdown import parse_showdown, select_showdown
from showdown_dk_export import export_showdown_ids

class ShowdownTests(unittest.TestCase):
    def fixture(self):
        rows=[]
        for i in range(12):
            for slot in ("CPT","FLEX"):
                rows.append({"Name":f"P{i}","ID":str(100+2*i+(slot=="CPT")),"Position":["QB","RB","WR","TE","K","DST"][i%6],
                             "TeamAbbrev":"CAR" if i<6 else "TB","Roster Position":slot,
                             "Salary":11400 if slot=="CPT" else 7600,"Game Info":"CAR@TB 11/30/2026 08:15PM ET","Status":""})
        return pd.DataFrame(rows)
    def test_portfolio(self):
        s,teams=parse_showdown(self.fixture().to_csv(index=False).encode())
        names=[f"P{i}" for i in range(12)]
        matrix=np.random.default_rng(42).normal(12,4,(500,12))
        result=select_showdown(s,names,matrix,count=4,exposure=.75)
        self.assertEqual(len(result),4)
        self.assertEqual(result.CPT.nunique(),4)
        slots=["CPT","FLEX1","FLEX2","FLEX3","FLEX4","FLEX5"]
        self.assertEqual(len({frozenset(r) for r in result[slots].to_numpy()}),4)
        self.assertLessEqual(pd.Series(result[slots].to_numpy().ravel()).value_counts().max(),3)
        self.assertTrue(result.Salary.eq(49400).all())
        self.assertEqual(len(export_showdown_ids(result,s)),4)
        self.assertTrue(result.equals(select_showdown(s,names,matrix,count=4,exposure=.75)))
    def test_missing_pair(self):
        with self.assertRaises(ValueError):
            parse_showdown(self.fixture().iloc[1:].to_csv(index=False).encode())
    def test_cap(self):
        s,_=parse_showdown(self.fixture().to_csv(index=False).encode())
        with self.assertRaises(ValueError):
            select_showdown(s,[f"P{i}" for i in range(12)],np.ones((100,12)),count=4,exposure=.25)

    def test_full_pool_fallback_keeps_constraints(self):
        from unittest.mock import patch
        s,_=parse_showdown(self.fixture().to_csv(index=False).encode())
        matrix=np.random.default_rng(22).normal(12,4,(500,12))
        with patch("ai2_nfl_showdown._exact_shortlist",return_value=None):
            result=select_showdown(s,[f"P{i}" for i in range(12)],matrix,count=4,exposure=.75)
        self.assertEqual(len(result),4)
        self.assertEqual(result.CPT.nunique(),4)
        self.assertEqual(len({frozenset(r) for r in result[["CPT","FLEX1","FLEX2","FLEX3","FLEX4","FLEX5"]].to_numpy()}),4)
        self.assertLessEqual(pd.Series(result[["CPT","FLEX1","FLEX2","FLEX3","FLEX4","FLEX5"]].to_numpy().ravel()).value_counts().max(),3)
        self.assertTrue(result["Selection method"].str.startswith("full eligible pool").all())
        self.assertEqual(len(export_showdown_ids(result,s)),4)

    def test_exact_shortlist_avoids_greedy_dead_end(self):
        from ai2_nfl_showdown import _exact_shortlist
        # Highest ranking roster shares too many players with either of two
        # complementary rosters. The lower pair is a feasible portfolio.
        candidates=[(100.,0,(1,2,3,4,5),49000),(90.,1,(0,2,6,7,8),49000),(89.,3,(4,5,9,10,11),49000)]
        chosen=_exact_shortlist(candidates,12,2,1)
        self.assertEqual([q[1] for q in chosen],[1,3])
