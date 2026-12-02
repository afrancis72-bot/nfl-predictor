import unittest
from copy import deepcopy
import numpy as np
import pandas as pd
from ai2_nfl_joint_target_share import pregame_target_profiles,reconcile_target_share,SOURCE
from dfs_stats_engine import simulate_stat_driven_dfs
from test_ai2_nfl_team_pace_scoring import sim_fixture

def history():
    rows=[]
    for wk in range(1,8):
        for team in ("AAA","BBB"):
            for prefix,pos,targets in (("Q","QB",0),("W","WR",12),("R","RB",5),("T","TE",4),("O","WR",6)):
                rows.append(dict(season=2026,week=wk,season_type="REG",
                    recent_team=team,player_name=prefix+team,position=pos,
                    attempts=32 if pos=="QB" else 0,targets=targets))
    return pd.DataFrame(rows)

class JointTargetTests(unittest.TestCase):
    def test_pregame_only_and_joint_denominator(self):
        h=history()
        p=pregame_target_profiles(h,2026,7)
        h.loc[h.week.eq(7),"targets"]=99
        self.assertEqual(p,pregame_target_profiles(h,2026,7))
        self.assertEqual(len(p["AAA"]["games"]),6)
        self.assertEqual(p["AAA"]["games"][0]["unattributed"],5.)
        self.assertEqual(p["AAA"]["games"][0]["attempts"],32.)

    def test_share_shift_preserves_other_and_total(self):
        p=pregame_target_profiles(history(),2026,7)["AAA"]
        a,b,d=reconcile_target_share([7.,3.,4.],18.,["WAAA","RAAA","TAAA"],p,season=2026,week=7,strength=.7)
        self.assertEqual(d["status"],"applied")
        self.assertGreater(a[0],7.)
        self.assertGreaterEqual(b,11.-1e-8)
        self.assertAlmostEqual(a.sum()+b,32.)
        self.assertAlmostEqual(d["measured_unattributed_share"],5/32)
        self.assertAlmostEqual(d["measured_omitted_share"],6/32)

    def test_missing_or_wrong_week_profile(self):
        a,b,d=reconcile_target_share([7.,3.],20.,["WAAA","RAAA"],None,season=2026,week=7)
        np.testing.assert_array_equal(a,[7.,3.])
        self.assertEqual(b,20.)
        p=pregame_target_profiles(history(),2026,7)["AAA"]
        with self.assertRaisesRegex(ValueError,"wrong target week"):
            reconcile_target_share([7.,3.],20.,["WAAA","RAAA"],p,season=2026,week=8)
        bad=deepcopy(p);bad["games"][0]["week"]=7
        with self.assertRaisesRegex(ValueError,"Target/future"):
            reconcile_target_share([7.,3.],20.,["WAAA","RAAA"],bad,season=2026,week=7)

    def test_simulated_attempt_conservation(self):
        pool,rates=sim_fixture()
        p=pregame_target_profiles(history(),2026,7)
        _,base,_=simulate_stat_driven_dfs(pool,rates,n_sims=120,seed=14,allow_role_proxies=False)
        _,same,_=simulate_stat_driven_dfs(pool,rates,n_sims=120,seed=14,allow_role_proxies=False,joint_target_strength=0.)
        np.testing.assert_array_equal(base,same)
        _,new,d=simulate_stat_driven_dfs(pool,rates,n_sims=120,seed=14,allow_role_proxies=False,
            joint_target_profiles=p,joint_target_strength=.7,joint_target_season=2026,joint_target_week=7)
        self.assertFalse(np.array_equal(base,new))
        for team in ("AAA","BBB"):
            audit=d[f"__JOINT_TARGET_ALLOCATION__|{team}"]
            self.assertEqual(audit["status"],"applied")
            count=sum(d[n+team]["targets"] for n in ("R","W","T"))+d[f"__OTHER_RECEIVER__|{team}"]["targets"]
            np.testing.assert_array_equal(count,d["Q"+team]["pass_attempts"])

if __name__=="__main__": unittest.main()
