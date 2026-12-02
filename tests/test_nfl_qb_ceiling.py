import unittest
import numpy as np
import pandas as pd
from ai2_nfl_qb_style import classify_qb,qb_style_from_games,qb_td_priors
from ai2_nfl_role_defense_engine import role_channel_profiles,validated_role_lookup
from dfs_stats_engine import simulate_stat_driven_dfs
from test_nfl_role_defense_stat_engine import history
from test_ai2_nfl_team_pace_scoring import sim_fixture

class QBCeilingTests(unittest.TestCase):
    def test_workload_style_and_sparse_relief(self):
        self.assertEqual(classify_qb(7,45,8),"mobile")
        self.assertEqual(classify_qb(2,8,8),"pocket")
        self.assertIsNone(classify_qb(7,45,2))
        self.assertIsNone(qb_style_from_games([dict(attempts=7,carries=1,rushing_yards=1)]*8))
        self.assertEqual(qb_style_from_games([dict(attempts=25,carries=8,rushing_yards=40)]*3),"mobile")

    def test_style_evidence_uses_prior_games(self):
        h=history()
        qb=h.position.eq("QB")
        h.loc[qb,["carries","rushing_yards","rushing_tds"]]=[8,40,1]
        p,_=role_channel_profiles(h,2025,11,qb_style=True)
        self.assertIn("QB1_mobile",set(p.role))
        changed=h.copy()
        changed.loc[qb & h.week.eq(11),["carries","rushing_yards"]]=[1,0]
        q,_=role_channel_profiles(changed,2025,11,qb_style=True)
        pd.testing.assert_frame_equal(p,q)
        lookup=validated_role_lookup(p,season=2025,week=11,strength=.5,qb_style=True)
        self.assertTrue(any(k[1]=="QB1_mobile" for k in lookup))
        # Test the two independent rejection paths separately; pooled QB
        # carries are also experimental and may be encountered first.
        styled=p[p.role.eq("QB1_mobile")]
        self.assertFalse(styled.empty)
        with self.assertRaisesRegex(ValueError,"Unknown QB workload style"):
            validated_role_lookup(styled,season=2025,week=11,strength=.5)
        pooled_carries=p[p.role.eq("QB1") & p.channel.eq("carries")]
        self.assertFalse(pooled_carries.empty)
        with self.assertRaisesRegex(ValueError,"Unknown role stat channel"):
            validated_role_lookup(pooled_carries,season=2025,week=11,strength=.5)

    def test_default_unchanged_and_experiment_is_scored(self):
        pool,rates=sim_fixture()
        _,base,_=simulate_stat_driven_dfs(pool,rates,n_sims=160,seed=78,allow_role_proxies=False)
        _,same,_=simulate_stat_driven_dfs(pool,rates,n_sims=160,seed=78,allow_role_proxies=False,ceiling_experiment=False)
        np.testing.assert_array_equal(base,same)
        _,new,stats=simulate_stat_driven_dfs(pool,rates,n_sims=160,seed=78,allow_role_proxies=False,ceiling_experiment=True)
        self.assertTrue(np.isfinite(new).all())
        self.assertFalse(np.array_equal(base,new))
        self.assertFalse(stats["__CEILING_EXPERIMENT__"]["validated"])
        self.assertEqual(stats["__CEILING_EXPERIMENT__"]["target_concentration"],60.)
        for team in ("AAA","BBB"):
            o=stats[f"__OPPORTUNITY__|{team}"]
            self.assertAlmostEqual(o["target_budget_before"],o["target_budget_after"])
            self.assertAlmostEqual(o["carry_budget_before"],o["carry_budget_after"])

    def test_priors_ignore_target_week(self):
        rows=[]
        for i in range(20):
            for w in range(1,10):
                mobile=i<10
                rows.append(dict(season=2025,week=w,season_type="REG",
                    player_id=str(i),player_name=f"QB{i}",position="QB",recent_team=f"T{i}",
                    attempts=30,carries=8 if mobile else 3,rushing_yards=40 if mobile else 8,
                    rushing_tds=1 if mobile else 0))
        h=pd.DataFrame(rows)
        p=qb_td_priors(h,2025,9)
        self.assertGreater(p["mobile"]["td_per_carry"],p["pocket"]["td_per_carry"])
        h.loc[h.week.eq(9),"rushing_tds"]=3
        self.assertEqual(p,qb_td_priors(h,2025,9))

if __name__=="__main__":
    unittest.main()
