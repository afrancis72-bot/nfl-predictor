import unittest
import numpy as np
from ai2_nfl_role_evidence import player_opportunity_evidence
from ai2_nfl_draft_personnel import availability_masks
from dfs_stats_engine import simulate_stat_driven_dfs
from test_ai2_nfl_team_pace_scoring import sim_fixture

class ConditionalQuestionableTests(unittest.TestCase):
    def test_active_conditional_does_not_zero_half(self):
        mask=availability_masks([True,False],100,np.random.default_rng(42),conditional_active=True)
        self.assertTrue(mask.all())
    def test_role_gate_only_explicit_draft_skill_opt_in(self):
        for pos, stats in [('WR',dict(observed_targets_pg=6,projected_targets=6)),('TE',dict(observed_targets_pg=5,projected_targets=5)),('RB',dict(observed_carries_pg=12,projected_touches=12))]:
            r=dict(Position=pos,Salary=6900,draft_role_first=True,dk_status='Q',opportunity_verified=True,observed_games=8,**stats)
            self.assertFalse(player_opportunity_evidence(r)[0])
            r['conditional_skill_active']=True
            self.assertTrue(player_opportunity_evidence(r)[0])
            self.assertFalse(player_opportunity_evidence(dict(r,opportunity_verified=False))[0])
        self.assertFalse(player_opportunity_evidence(dict(Position='QB',Salary=6500,dk_status='Q',conditional_skill_active=True))[0])
    def test_engine_conservation_and_conditional_ledger(self):
        pool,rates=sim_fixture()
        pool['dk_status']=''
        pool.loc[pool.Name.eq('WAAA'),'dk_status']='Q'
        _,scores,stats=simulate_stat_driven_dfs(pool,rates,n_sims=300,seed=53,allow_role_proxies=False,draft_personnel=True,draft_questionable_conditional_active=True)
        self.assertTrue(np.isfinite(scores).all())
        q=stats['__DRAFT_PERSONNEL__|AAA']['questionable_worlds'][0]
        self.assertTrue(q['conditional_active'])
        self.assertEqual(q['active_world_fraction'],1.)
        self.assertIsNone(q['inactive'])
        self.assertGreater(q['active']['named_target_means']['WAAA'],0.)
        for field in ('receiving_yards','receiving_tds'):
            pass_field={'receiving_yards':'passing_yards','receiving_tds':'passing_tds'}[field]
            total=sum(stats[n][field] for n in ('WAAA','RAAA','TAAA'))+stats['__OTHER_RECEIVER__|AAA'][field]
            np.testing.assert_allclose(total,stats['QAAA'][pass_field],atol=.001)
