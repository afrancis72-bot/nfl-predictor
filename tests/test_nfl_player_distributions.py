import unittest
from copy import deepcopy
import numpy as np
import pandas as pd
from ai2_nfl_player_distributions import (pregame_player_profiles,validate_profile,
    scenario_shares,conversion_weights,team_profile,key)
from dfs_stats_engine import simulate_stat_driven_dfs
from test_ai2_nfl_team_pace_scoring import sim_fixture

def history():
    rows=[]
    for w in range(1,10):
        for t in ("AAA","BBB"):
            for prefix,pos,targets,rec,carries,rec_td,rush_td in (
                ("Q","QB",0,0,5,0,1 if w%2 else 0),
                ("W","WR",18 if w%2 else 2,10 if w%2 else 1,0,2 if w%2 else 0,0),
                ("R","RB",4,3,23 if w%2 else 5,0,1 if w%2 else 0),
                ("T","TE",5,4,0,1 if w%3==0 else 0,0),
                ("O","WR",3,2,0,0,0),
                ("B","RB",2,1,5 if w%2 else 23,0,0)):
                rows.append(dict(season=2026,week=w,season_type="REG",recent_team=t,
                    player_name=prefix+t,position=pos,attempts=36 if pos=="QB" else 0,
                    targets=targets,receptions=rec,carries=carries,receiving_tds=rec_td,rushing_tds=rush_td))
    return pd.DataFrame(rows)

class PlayerDistributionTests(unittest.TestCase):
    def test_no_target_game_and_dated_validation(self):
        h=history(); p=pregame_player_profiles(h,2026,9)
        h.loc[h.week.eq(9),"targets"]=100
        self.assertEqual(p,pregame_player_profiles(h,2026,9))
        self.assertEqual(len(p["teams"]["AAA"]["games"]),8)
        validate_profile(p,2026,9)
        with self.assertRaisesRegex(ValueError,"wrong-week"):
            validate_profile(p,2026,10)
        bad=deepcopy(p); bad["teams"]["AAA"]["games"][0]["week"]=9
        with self.assertRaisesRegex(ValueError,"target/future"):
            validate_profile(bad,2026,9)

    def test_share_variation_without_extra_budget(self):
        p=pregame_player_profiles(history(),2026,9)
        data=team_profile(p,"AAA"); base=np.array([.25,.10,.0,.65])
        totals=np.arange(500)%15+25
        s,d=scenario_shares(base,totals,[key("WAAA","WR"),key("TAAA","TE"),key("RAAA","RB")],data,"receiving",np.random.default_rng(5))
        self.assertEqual(d["status"],"applied")
        self.assertGreater(s[:,0].std(),.01)
        np.testing.assert_allclose(s.sum(axis=1),1.)
        np.testing.assert_allclose(np.average(s,axis=0,weights=totals),base,atol=1e-6)
        self.assertTrue((s[:,2]==0).all())
        # Missing observations are neutral rather than artificial zero shares.
        empty={"games":[],"conversion":{}}
        a,d=scenario_shares(base,totals,[key("WAAA","WR"),key("TAAA","TE"),key("RAAA","RB")],empty,"receiving",np.random.default_rng(5))
        np.testing.assert_allclose(a,np.broadcast_to(base,a.shape))
        self.assertEqual(d["status"],"neutral_insufficient_history")

    def test_conversion_evidence_is_shrunk_and_bounded(self):
        p=pregame_player_profiles(history(),2026,9)
        weights,diag=conversion_weights([key("WAAA","WR"),key("RAAA","RB")],team_profile(p,"AAA"),p,"receiving")
        self.assertEqual(len(weights),3)
        self.assertGreater(weights[0],weights[1])
        self.assertEqual(weights[-1],1.)
        self.assertTrue(((weights>=.35)&(weights<=2.5)).all())
        self.assertEqual(diag[0]["source"],"player_shrunk")

    def test_engine_conservation_and_disabled_equivalence(self):
        pool,rates=sim_fixture()
        p=pregame_player_profiles(history(),2026,9)
        _,base,_=simulate_stat_driven_dfs(pool,rates,n_sims=160,seed=17,allow_role_proxies=False)
        _,same,_=simulate_stat_driven_dfs(pool,rates,n_sims=160,seed=17,allow_role_proxies=False,player_distribution_mode="off")
        np.testing.assert_array_equal(base,same)
        for mode in ("workload","conversion","both"):
            _,changed,d=simulate_stat_driven_dfs(pool,rates,n_sims=160,seed=17,allow_role_proxies=False,
                player_distribution_mode=mode,player_distribution_profile=p,player_distribution_season=2026,player_distribution_week=9)
            self.assertFalse(np.array_equal(changed,base))
            for t in ("AAA","BBB"):
                self.assertEqual(d[f"__PLAYER_DISTRIBUTION__|{t}"]["mode"],mode)
                q=d["Q"+t]
                np.testing.assert_array_equal(sum(d[n+t]["targets"] for n in ("W","R","T"))+d[f"__OTHER_RECEIVER__|{t}"]["targets"],q["pass_attempts"])
                np.testing.assert_array_equal(sum(d[n+t]["receiving_tds"] for n in ("W","R","T"))+d[f"__OTHER_RECEIVER__|{t}"]["receiving_tds"],q["passing_tds"])
                np.testing.assert_array_equal(sum(d[n+t]["rushing_tds"] for n in ("W","R","T","Q"))+d[f"__OTHER_RUSHER__|{t}"]["rushing_tds"],d[f"__TEAM_SCORING__|{t}"]["simulated_rush_tds"])
                for n in ("W","R","T"):
                    self.assertTrue((d[n+t]["receiving_tds"]<=d[n+t]["receptions"]).all())
                    self.assertTrue((d[n+t]["rushing_tds"]<=d[n+t]["carries"]).all())

if __name__=="__main__": unittest.main()
