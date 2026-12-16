import unittest
import pandas as pd
from scripts.backtest_nfl_learned_workload_simulator import pair_rows, grade


class PairedWorkloadTest(unittest.TestCase):
    def setUp(self):
        self.base = pd.DataFrame(dict(season=[2026,2026],week=[10,10],
            game=['A@B','C@D'],player=['a','b'],actual=[10.,20.],
            mean=[8.,24.],p90=[9.,30.]))
        self.new = self.base.assign(mean=[9.,21.],p90=[12.,24.])
        self.keys = ['season','week','game','player']

    def test_pairs_identical_sample_and_grades_mean_and_tail(self):
        joined = pair_rows(self.base,self.new,self.keys,'actual',['mean','p90'])
        r = grade(joined,'actual','mean','p90')
        self.assertEqual(r['n'],2)
        self.assertEqual(r['base']['mae'],3.)
        self.assertEqual(r['learned']['mae'],1.)
        self.assertEqual(r['mae_improvement'],2.)
        self.assertEqual(r['base']['p90_coverage'],.5)
        self.assertEqual(r['learned']['p90_coverage'],1.)
        self.assertGreater(r['p90_pinball_improvement'],0)

    def test_rejects_mismatched_cohorts_and_labels(self):
        for bad in (self.new.iloc[:1],self.new.assign(actual=[0.,20.]),
                    pd.concat([self.new,self.new.iloc[:1]],ignore_index=True)):
            with self.assertRaises(ValueError):
                pair_rows(self.base,bad,self.keys,'actual',['mean','p90'])


if __name__=='__main__':
    unittest.main()
