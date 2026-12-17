"""Combined research path: true simulation, source dates and strict pairing."""
import unittest
import numpy as np
from ai2_nfl_simulation_adapter import run_verified_stat_simulation
from ai2_nfl_explosive_plays import BINS,SOURCE
from ai2_nfl_auto_baselines import _norm_name
from dfs_stats_engine import _clean_name
from scripts.backtest_nfl_combined_engine import mode_options,verify_application,MODES
from test_ai2_nfl_team_pace_scoring import sim_fixture


class CombinedEngineTests(unittest.TestCase):
    def record(self):
        prob=np.zeros(len(BINS))
        prob[BINS==5]=.75
        prob[BINS==25]=.25
        return dict(probabilities=prob.tolist(),mean=10.,source=SOURCE,
            target_season=2026,target_week=7,latest_week=6,observations=40,
            player_id='fixture',explosive_rate=.25)

    def test_three_arms_and_application_checks(self):
        m,p=object(),object()
        w,e=[],[]
        self.assertEqual(mode_options('control',m,p,w,e),{})
        self.assertNotIn('explosive_pbp',mode_options('workload',m,p,w,e))
        self.assertIs(mode_options('combined',m,p,w,e)['learned_workload_models'],m)
        self.assertIs(mode_options('combined',m,p,w,e)['explosive_pbp'],p)
        coverage=[dict(week=7,game='AAA@BBB')]
        workload=[dict(week=7,game='AAA@BBB',team=t,ledger_present=True,
                       nonneutral_by_channel={'carries':1,'targets':1}) for t in ('AAA','BBB')]
        explosive=[dict(week=7,game='AAA@BBB',team='AAA',channel=c)
                   for c in ('receiving','rushing')]
        verify_application('control',coverage,[],[])
        verify_application('workload',coverage,workload,[])
        verify_application('combined',coverage,workload,explosive)
        for mode,wa,ea in (('control',workload,[]),('workload',workload,explosive),
                           ('combined',workload,[]),('combined',workload[:1],explosive)):
            with self.assertRaises(ValueError):
                verify_application(mode,coverage,wa,ea)

    def test_combined_adapter_changes_real_stats_and_preserves_accounting(self):
        pool,rates=sim_fixture()
        options=dict(n_sims=500,seed=31)
        factors={('AAA',_clean_name('WAAA')):{'targets':1.2},
                 ('AAA',_clean_name('RAAA')):{'carries':1.2}}
        gains={('AAA',_norm_name('WAAA'),'receiving'):self.record(),
               ('AAA',_norm_name('RAAA'),'rushing'):self.record()}
        _,base,_=run_verified_stat_simulation(pool,rates,**options)
        _,work,ws=run_verified_stat_simulation(pool,rates,
            learned_workload_factors=factors,**options)
        _,combined,cs=run_verified_stat_simulation(pool,rates,
            learned_workload_factors=factors,explosive_profiles=gains,
            explosive_target_season=2026,explosive_target_week=7,**options)
        self.assertFalse(np.array_equal(base,work))
        self.assertFalse(np.array_equal(work,combined))
        self.assertEqual(ws['__LEARNED_WORKLOAD__|AAA'],cs['__LEARNED_WORKLOAD__|AAA'])
        self.assertEqual(len(cs['__EXPLOSIVE_PLAYS__|AAA']),2)
        self.assertFalse(np.array_equal(ws['WAAA']['receiving_yards'],cs['WAAA']['receiving_yards']))
        np.testing.assert_array_equal(ws['WAAA']['targets'],cs['WAAA']['targets'])
        np.testing.assert_array_equal(ws['RAAA']['carries'],cs['RAAA']['carries'])
        for team in ('AAA','BBB'):
            skill=[cs[p+team] for p in ('R','W','T')]
            other=cs[f'__OTHER_RECEIVER__|{team}']
            qb=cs['Q'+team]
            for q,r in (('completions','receptions'),('passing_tds','receiving_tds'),
                        ('passing_yards','receiving_yards')):
                np.testing.assert_allclose(qb[q],sum(s[r] for s in skill)+other[r],atol=.003)
        with self.assertRaises(ValueError):
            run_verified_stat_simulation(pool,rates,learned_workload_factors=factors,
                explosive_profiles=gains,explosive_target_season=2026,
                explosive_target_week=6,**options)

if __name__=='__main__':
    unittest.main()
