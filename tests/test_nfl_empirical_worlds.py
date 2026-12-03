import unittest
from copy import deepcopy
import numpy as np
import pandas as pd
from ai2_nfl_empirical_worlds import (pregame_world_profile,sample_world_residuals,
    bounded_count,audit_game_world,SOURCE,FIELDS)
from dfs_stats_engine import simulate_stat_driven_dfs
from test_ai2_nfl_team_pace_scoring import sim_fixture

def prior_data():
    history=[]; schedule=[]
    for week in range(1,19):
        for i in range(8):
            a=f"T{i*2}"; b=f"T{i*2+1}"
            schedule.append(dict(season=2025,week=week,game_type="REG",game_id=f"2025-{week}-{i}",away_team=a,home_team=b,away_score=21,home_score=14))
            for j,t in enumerate((a,b)):
                p=30+(week+i+j)%8; c=25+(week+i)%5
                history.append(dict(season=2025,week=week,season_type="REG",recent_team=t,player_name="QB"+t,position="QB",attempts=p,sacks_suffered=2,carries=3,passing_tds=(week+i+j)%4,rushing_tds=0))
                history.append(dict(season=2025,week=week,season_type="REG",recent_team=t,player_name="RB"+t,position="RB",attempts=0,sacks_suffered=0,carries=c,passing_tds=0,rushing_tds=(week+i)%3))
    return pd.DataFrame(history),pd.DataFrame(schedule)

class EmpiricalWorldTests(unittest.TestCase):
    def test_pregame_pairs_never_use_target_outcome(self):
        h,s=prior_data()
        base=pregame_world_profile(h,s,2026,4)
        future=h.iloc[:2].copy();future["season"]=2026;future["week"]=4;future["passing_tds"]=8
        later=s.iloc[:1].copy();later["season"]=2026;later["week"]=4;later["game_id"]="future"
        self.assertEqual(base,pregame_world_profile(pd.concat([h,future]),pd.concat([s,later]),2026,4))
        self.assertGreaterEqual(len(base["pairs"]),80)
        bad=deepcopy(base);bad["pairs"][0]["season"]=2026;bad["pairs"][0]["week"]=4
        with self.assertRaisesRegex(ValueError,"Target/future"):
            sample_world_residuals(bad,2026,4,100,np.random.default_rng(5))

    def test_paired_sample_and_capacity(self):
        h,s=prior_data();profile=pregame_world_profile(h,s,2026,4)
        r=sample_world_residuals(profile,2026,4,1000,np.random.default_rng(8))
        self.assertEqual(r.shape,(1000,2,4))
        d=bounded_count(np.random.default_rng(8),r[:,0,0],65,90,40)
        self.assertTrue(np.all((d>=40)&(d<=90)))
        self.assertLess(abs(d.mean()-65),.1)
        cap=np.arange(1000)%3
        x=bounded_count(np.random.default_rng(9),r[:,0,2],1.3,cap)
        self.assertTrue((x<=cap).all())
        self.assertLess(abs(x.mean()-cap.mean()),.1)

    def test_score_conservation_and_disabled_equivalence(self):
        h,s=prior_data();p=pregame_world_profile(h,s,2026,4)
        pool,rates=sim_fixture()
        _,base,_=simulate_stat_driven_dfs(pool,rates,n_sims=120,seed=17,allow_role_proxies=False)
        _,same,_=simulate_stat_driven_dfs(pool,rates,n_sims=120,seed=17,allow_role_proxies=False,empirical_world_mode="off")
        np.testing.assert_array_equal(base,same)
        for mode in ("volume","scoring","both"):
            _,new,d=simulate_stat_driven_dfs(pool,rates,n_sims=120,seed=17,allow_role_proxies=False,
                empirical_world_mode=mode,empirical_world_profile=p,empirical_world_season=2026,empirical_world_week=4)
            self.assertFalse(np.array_equal(base,new))
            for t in ("AAA","BBB"):
                q=d["Q"+t];tally=d[f"__TEAM_SCORING__|{t}"];v=d[f"__TEAM_PLAYS__|{t}"]
                np.testing.assert_array_equal(tally["simulated_offensive_tds"],tally["simulated_pass_tds"]+tally["simulated_rush_tds"])
                np.testing.assert_array_equal(tally["simulated_pass_tds"],q["passing_tds"])
                np.testing.assert_array_equal(v["simulated_plays"],v["simulated_dropbacks"]+v["simulated_rushes"])
                np.testing.assert_array_equal(v["simulated_dropbacks"],q["pass_attempts"]+v["simulated_sacks"])
                np.testing.assert_array_equal(q["passing_tds"],sum(d[n+t]["receiving_tds"] for n in ("W","R","T"))+d[f"__OTHER_RECEIVER__|{t}"]["receiving_tds"])
                self.assertTrue((tally["simulated_offensive_tds"]<=8).all())
        with self.assertRaisesRegex(ValueError,"verified dated evidence"):
            simulate_stat_driven_dfs(pool,rates,n_sims=120,empirical_world_mode="both")

if __name__=="__main__": unittest.main()
