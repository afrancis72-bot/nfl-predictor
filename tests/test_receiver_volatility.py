import unittest
import numpy as np
import pandas as pd
from ai2_nfl_receiver_volatility import estimate_sigma, profiles, BASE_SIGMA
from dfs_stats_engine import simulate_stat_driven_dfs
from scripts.backtest_nfl_receiver_volatility import event_grade
from test_ai2_nfl_team_pace_scoring import sim_fixture


class ReceiverVolatilityTests(unittest.TestCase):
    def test_sparse_neutral_and_variable_player(self):
        self.assertEqual(estimate_sigma([5,5],[20,100]),BASE_SIGMA)
        calm=estimate_sigma([5]*8,[50]*8)
        volatile=estimate_sigma([5]*8,[5,95,5,95,5,95,5,95])
        self.assertGreater(volatile,calm)
        self.assertTrue(.08<=calm<volatile<=.55)

    def test_no_current_week_or_future_leakage(self):
        h=pd.DataFrame([dict(season=2026,week=w,player_name='WAAA',recent_team='AAA',
            position='WR',receptions=5,receiving_yards=y)
            for w,y in enumerate([30,80,20,95,40,65],1)])
        before=profiles(h,2026,5)
        changed=h.copy()
        changed.loc[changed.week>=5,'receiving_yards']=999
        self.assertEqual(before,profiles(changed,2026,5))
        self.assertEqual(before[('AAA','waaa')]['latest_week'],4)

    def test_engine_neutral_and_conservation(self):
        pool,rates=sim_fixture()
        opts=dict(n_sims=1000,seed=31,allow_role_proxies=False)
        _,baseline,old=simulate_stat_driven_dfs(pool,rates,**opts)
        p=dict(sigma=.14,observed_games=6,observed_catches=30,
               target_season=2026,target_week=7,latest_week=6)
        extra=dict(volatility_target_season=2026,volatility_target_week=7)
        _,neutral,_=simulate_stat_driven_dfs(pool,rates,receiver_volatility={('AAA','waaa'):p},**extra,**opts)
        np.testing.assert_array_equal(baseline,neutral)
        _,_,new=simulate_stat_driven_dfs(pool,rates,receiver_volatility={
            ('AAA','waaa'):dict(p,sigma=.5)},**extra,**opts)
        self.assertEqual(new['__RECEIVER_VOLATILITY__|AAA']['WAAA'],.5)
        np.testing.assert_array_equal(old['WAAA']['targets'],new['WAAA']['targets'])
        np.testing.assert_array_equal(old['WAAA']['receptions'],new['WAAA']['receptions'])
        self.assertFalse(np.array_equal(old['WAAA']['receiving_yards'],new['WAAA']['receiving_yards']))
        for team in ('AAA','BBB'):
            total=sum(new[p+team]['receiving_yards'] for p in ('R','W','T'))
            total+=new[f'__OTHER_RECEIVER__|{team}']['receiving_yards']
            np.testing.assert_allclose(new['Q'+team]['passing_yards'],total,atol=.003)
        with self.assertRaises(ValueError):
            simulate_stat_driven_dfs(pool,rates,receiver_volatility={
                ('AAA','waaa'):dict(p,latest_week=7)},**extra,**opts)

    def test_event_brier(self):
        frame=pd.DataFrame(dict(season=[2026,2026],week=[5,5],game=['A@B','A@B'],
            actual_event=[0,1],probability_base=[.5,.5],probability_learned=[.2,.8]))
        r=event_grade(frame)
        self.assertAlmostEqual(r['base_brier'],.25)
        self.assertAlmostEqual(r['candidate_brier'],.04)
        self.assertGreater(r['brier_improvement'],0)


if __name__=='__main__':
    unittest.main()
