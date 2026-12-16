import unittest
import numpy as np
from ai2_nfl_learned_workload import COLS, TARGETS, train, multipliers

class LearnedWorkloadResearch(unittest.TestCase):
    def test_fit_and_predict(self):
        rows=[]
        for pos in ('RB','WR','TE'):
            for i in range(180):
                f=dict.fromkeys(COLS,float('nan'))
                f.update(e_car=10.,e_tgt=5.,w_games=float(i%12),w_sn1=float(i%2))
                rows.append((pos,[f[c] for c in COLS],{'car':12.,'tgt':6.}))
        models=train(rows)
        self.assertEqual(set(models),{(p,s) for p,s,_ in TARGETS})
        f=dict.fromkeys(COLS,float('nan'))
        f.update(e_car=10.,e_tgt=5.,w_games=6.,w_sn1=1.)
        targets,carries=multipliers(models,{'back':f,'receiver':f},{'back':'RB','receiver':'WR'})
        self.assertAlmostEqual(carries['back'],1.2,places=5)
        self.assertAlmostEqual(targets['receiver'],1.2,places=5)
        self.assertTrue(all(.4<=v<=2.5 for v in [*targets.values(),*carries.values()]))
