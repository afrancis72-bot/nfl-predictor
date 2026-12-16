import unittest
import numpy as np
import pandas as pd
from ai2_nfl_explosive_plays import BINS,SOURCE,draw_gains,validate,profiles
from dfs_stats_engine import simulate_stat_driven_dfs
from test_ai2_nfl_team_pace_scoring import sim_fixture

class ExplosiveTests(unittest.TestCase):
    def record(self,channel='receiving'):
        p=np.zeros(len(BINS))
        p[BINS==5]=.75
        p[BINS==25]=.25
        return dict(probabilities=p.tolist(),mean=10.,source=SOURCE,
            target_season=2026,target_week=7,latest_week=6,observations=40,
            player_id='test',explosive_rate=.25)
    def test_draws_match_opportunity_and_conditional_mean(self):
        n=np.tile([0,1,2],10000)
        draws=draw_gains(np.random.default_rng(7),n,10.,self.record())
        self.assertTrue((draws[n==0]==0).all())
        self.assertAlmostEqual(draws[n==1].mean(),10.,delta=.25)
        self.assertTrue(np.isin(draws[n==1],[5.,25.]).all())
    def test_target_week_rejected(self):
        p={('AAA','waaa','receiving'):dict(self.record(),latest_week=7)}
        with self.assertRaises(ValueError):
            validate(p,2026,7)
    def test_engine_uses_real_draws_and_conserves_yards(self):
        pool,rates=sim_fixture()
        opts=dict(n_sims=300,seed=31,allow_role_proxies=False)
        _,base,old=simulate_stat_driven_dfs(pool,rates,**opts)
        extra=dict(explosive_target_season=2026,explosive_target_week=7)
        _,neutral,_=simulate_stat_driven_dfs(pool,rates,explosive_profiles={},**extra,**opts)
        np.testing.assert_array_equal(base,neutral)
        from ai2_nfl_auto_baselines import _norm_name
        _,_,new=simulate_stat_driven_dfs(pool,rates,explosive_profiles={
            ('AAA',_norm_name('WAAA'),'receiving'):self.record(),
            ('AAA',_norm_name('RAAA'),'rushing'):self.record('rushing')},**extra,**opts)
        self.assertEqual(len(new['__EXPLOSIVE_PLAYS__|AAA']),2)
        np.testing.assert_array_equal(old['WAAA']['receptions'],new['WAAA']['receptions'])
        np.testing.assert_array_equal(old['RAAA']['carries'],new['RAAA']['carries'])
        total=sum(new[p+'AAA']['receiving_yards'] for p in ('R','W','T'))
        total+=new['__OTHER_RECEIVER__|AAA']['receiving_yards']
        np.testing.assert_allclose(total,new['QAAA']['passing_yards'],atol=.003)
        self.assertFalse(np.array_equal(old['WAAA']['receiving_yards'],new['WAAA']['receiving_yards']))
    def test_td_modes_are_isolated_and_guard_preserved(self):
        from scripts.backtest_nfl_explosive_plays import mode_options, MODES
        self.assertEqual(set(MODES),{'explosive','redzone_only','catch_td_only'})
        for mode in MODES:
            opts=mode_options(mode,object(),[])
            self.assertFalse(opts.get('redzone_strength',0) and opts.get('receiving_td_weight',0))
        self.assertEqual(mode_options('redzone_only',None,[])['redzone_strength'],.5)
        self.assertEqual(mode_options('catch_td_only',None,[])['receiving_td_weight'],.5)
        pool,rates=sim_fixture()
        with self.assertRaisesRegex(ValueError,'cannot stack'):
            simulate_stat_driven_dfs(pool,rates,n_sims=40,redzone_strength=.5,receiving_td_weight=.5)

    def test_pregame_pbp_only(self):
        weekly=pd.DataFrame([dict(season=2026,week=1,player_id='p',player_name='WAAA',
            recent_team='AAA',position='WR')])
        pbp=pd.DataFrame([dict(season=2026,week=1 if i<110 else 7,season_type='REG',
            game_id='g1' if i<110 else 'g7',play_id=i,posteam='AAA',play_type='pass',
            complete_pass=1,rush_attempt=0,receiver_player_id='p',rusher_player_id=None,
            yards_gained=10 if i<110 else 99,two_point_attempt=0,qb_kneel=0)
            for i in range(120)])
        before=profiles(pbp,weekly,2026,7)
        self.assertTrue(before)
        pbp.loc[pbp.week==7,'yards_gained']=1
        self.assertEqual(before,profiles(pbp,weekly,2026,7))

if __name__=='__main__':
    unittest.main()
