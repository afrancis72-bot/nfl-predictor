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


    def test_conservation(self):
        from ai2_nfl_learned_workload import conserve_workload
        v,o=conserve_workload([12,8],5,[1.5,.5])
        self.assertAlmostEqual(sum(v)+o,25)
        self.assertGreater(v[0],12)
        self.assertLess(v[1],8)
        v,o=conserve_workload([12,8],5,[1,1])
        np.testing.assert_array_equal(v,[12,8])
        self.assertEqual(o,5)
        with self.assertRaises(ValueError):
            conserve_workload([12,8],5,[3,1])


    def test_pregame_training_ignores_target_and_future_weeks(self):
        import pandas as pd
        from ai2_nfl_workload_training import collect_training_rows, before_week
        from ai2_nfl_workload_features import build_features
        from props_data import clean_weekly, make_rates

        raw = pd.DataFrame([
            dict(season=2025, week=w, player_name=name, recent_team='BUF',
                 position=pos, carries=car, targets=tgt, receptions=tgt,
                 receiving_yards=tgt*8, receiving_tds=0,
                 rushing_yards=car*4, rushing_tds=0)
            for w in range(1, 9)
            for name,pos,car,tgt in [('Back','RB',10+w,3), ('Receiver','WR',0,7+w),
                                     ('Tight End','TE',0,4)]
        ])
        altered = raw.copy()
        altered.loc[altered.week >= 7, ['carries','targets','receiving_yards']] = 9999
        rows, weeks = collect_training_rows(raw, 2025, 7)
        rows2, weeks2 = collect_training_rows(altered, 2025, 7)
        self.assertEqual(weeks, [[2025,5,3],[2025,6,3]])
        self.assertEqual(weeks, weeks2)
        self.assertEqual(len(rows), 6)
        for (p,v,y),(p2,v2,y2) in zip(rows,rows2):
            self.assertEqual(p,p2)
            np.testing.assert_allclose(v,v2,equal_nan=True)
            self.assertEqual(y,y2)
        for frame in (raw,altered):
            history=before_week(clean_weekly(frame),2025,7)
            rates=make_rates(history,2025,7,current_team_only=True)
            features,positions=build_features(history,rates,2025,7)
            self.assertEqual(features[('BUF','Back')]['w_games'],6)
            self.assertEqual(features[('BUF','Back')]['w_gap'],1)
            self.assertAlmostEqual(features[('BUF','Back')]['w_cs1'],1.)
            self.assertAlmostEqual(features[('BUF','Receiver')]['w_ts1'],13/20)
            self.assertEqual(positions[('BUF','Receiver')],'WR')

    def test_training_rejects_insufficient_history(self):
        import pandas as pd
        from ai2_nfl_workload_training import fit_pregame
        raw=pd.DataFrame([dict(season=2025,week=1,player_name='Back',
                               recent_team='BUF',position='RB',carries=10,targets=2)])
        with self.assertRaisesRegex(ValueError,'Insufficient workload training'):
            fit_pregame(raw,2025,2)
