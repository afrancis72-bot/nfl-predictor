import unittest
import pandas as pd
from scripts.audit_nfl_player_selection import selection_groups,directional,paired_week_ci,ACT,HIST,MEAN,P90

class TestPlayerSelection(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({"season":[2021]*4,"week":[4]*4,"position":["WR"]*4,
            "player":["A","B","C","D"],"team":["AAA"]*4,"game":["AAA@BBB"]*4,
            ACT:[10.,20.,30.,40.],HIST:[10.,15.,35.,20.],
            MEAN:[9.,22.,28.,37.],P90:[16.,30.,40.,49.]})
    def test_perfect_ranking_even_with_low_predictions(self):
        r=selection_groups(self.fixture(),"model",MEAN)[0]
        self.assertEqual(r["precision"],1.)
        self.assertAlmostEqual(r["spearman"],1.)
        self.assertEqual(r["regret"],0.)
    def test_breakout_relative_to_history(self):
        r=selection_groups(self.fixture(),"model",MEAN,breakout=True)[0]
        self.assertEqual(r["precision"],1.)
        self.assertEqual(r["selected_actual_delta"],20.)
    def test_directional_deadband(self):
        r=directional(self.fixture())
        self.assertEqual(r["call_coverage_pct"],75.)
        self.assertEqual(r["correct_call_fraction"],1.)
    def test_cluster_comparison(self):
        f=self.fixture()
        f=pd.concat([f,f.assign(week=5)],ignore_index=True)
        g=pd.DataFrame(selection_groups(f,"model",MEAN))
        b=pd.DataFrame(selection_groups(f,"history",HIST))
        result=paired_week_ci(g,b,"precision")
        self.assertEqual(result["difference"],100.)
        self.assertEqual(result["95_ci"],[100.,100.])
        self.assertEqual(result["week_clusters"],2)
    def test_small_groups_not_graded(self):
        self.assertEqual(selection_groups(self.fixture().head(3),"model",MEAN),[])
if __name__=="__main__": unittest.main()
