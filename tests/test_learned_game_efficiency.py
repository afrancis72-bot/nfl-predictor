import unittest
import numpy as np
from dfs_stats_engine import simulate_stat_driven_dfs
from ai2_nfl_learned_game_efficiency import game_features,train_drivers,factor,CHANNELS
from test_ai2_nfl_team_pace_scoring import sim_fixture


class LearnedEfficiencyTests(unittest.TestCase):
    def test_forecast_features_ignore_realized_outcomes(self):
        match=dict(home_team='AAA',away_team='BBB',spread_line=7,total_line=48,roof='dome')
        home=game_features(match,'AAA')
        self.assertGreater(home[1],0)
        self.assertGreater(home[2],0)
        self.assertLess(game_features(match,'BBB')[2],0)
        np.testing.assert_array_equal(home,game_features(
            dict(match,home_score=99,away_score=3,wind=90),'AAA'))

    def test_train_selects_prior_only_and_bounds_factors(self):
        rows=[]
        for channel in CHANNELS:
            for week in (5,6,15,16):
                for _ in range(25):
                    rows.append(dict(season=2025,week=week,channel=channel,
                        features=[1.,0.,0.,0.,0.],actual=115.,expected=100.,opportunities=20.))
        models,report=train_drivers(rows)
        self.assertTrue(all(x['enabled'] for x in report.values()))
        self.assertTrue(all(1.<factor(b,[1.,0.,0.,0.,0.])<=1.15 for b in models.values()))
        with self.assertRaises(ValueError):
            train_drivers(rows+[dict(rows[0],season=2026)])

    def test_engine_neutral_and_conserved_yard_adjustment(self):
        pool,rates=sim_fixture()
        opts=dict(n_sims=270,seed=31,allow_role_proxies=False)
        _,base,old=simulate_stat_driven_dfs(pool,rates,**opts)
        _,neutral,_=simulate_stat_driven_dfs(pool,rates,
            learned_game_efficiency={'AAA':{'pass_ypa':1.,'catch_rate':1.,'rb_ypc':1.}},**opts)
        np.testing.assert_array_equal(base,neutral)
        _,_,new=simulate_stat_driven_dfs(pool,rates,
            learned_game_efficiency={'AAA':{'pass_ypa':1.1,'rb_ypc':.9}},**opts)
        np.testing.assert_allclose(new['QAAA']['passing_yards'],old['QAAA']['passing_yards']*1.1,atol=.003)
        np.testing.assert_allclose(new['RAAA']['rushing_yards'],old['RAAA']['rushing_yards']*.9,atol=.003)
        receiver_yards=sum(new[p+'AAA']['receiving_yards'] for p in ('R','W','T'))
        receiver_yards+=new['__OTHER_RECEIVER__|AAA']['receiving_yards']
        np.testing.assert_allclose(new['QAAA']['passing_yards'],receiver_yards,atol=.003)
        np.testing.assert_array_equal(new['RAAA']['carries'],old['RAAA']['carries'])
        self.assertEqual(new['__LEARNED_GAME_EFFICIENCY__|AAA']['pass_ypa'],1.1)

    def test_invalid_factor_fails(self):
        pool,rates=sim_fixture()
        for factors in ({'AAA':{'pass_ypa':2.}},
                        {'AAA':{'free_points':1.}},
                        {'UNKNOWN':{'pass_ypa':1.}}):
            with self.assertRaises(ValueError):
                simulate_stat_driven_dfs(pool,rates,n_sims=20,learned_game_efficiency=factors)


if __name__=='__main__':
    unittest.main()
