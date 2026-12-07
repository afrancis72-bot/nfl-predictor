"""Rebuild regression: same-role factors reach actual allocation, not just inputs."""
import unittest
import numpy as np
from dfs_stats_engine import simulate_stat_driven_dfs
from test_ai2_nfl_team_pace_scoring import sim_fixture

class FinalRoleDefenseTests(unittest.TestCase):
    def test_final_role_adjustments_preserve_team_budgets(self):
        pool,rates=sim_fixture()
        _,neutral,old=simulate_stat_driven_dfs(pool,rates,n_sims=600,seed=113,allow_role_proxies=False)
        ledger=[{"player":"WAAA","team":"AAA","opponent":"BBB",
                 "factor_by_stat_channel":{"targets":1.18,"catch_rate":1.12,"receive_ypt":1.15,"receive_td_rate":1.18}},
                {"player":"RAAA","team":"AAA","opponent":"BBB",
                 "factor_by_stat_channel":{"carries":.82,"rush_ypc":.85,"rush_td_rate":.82}},
                {"player":"QAAA","team":"AAA","opponent":"BBB",
                 "factor_by_stat_channel":{"pass_attempts":1.10,"pass_ypa":1.10}}]
        _,changed,new=simulate_stat_driven_dfs(pool,rates,n_sims=600,seed=113,
                    allow_role_proxies=False,role_channel_ledger=ledger)
        self.assertFalse(np.array_equal(neutral,changed))
        self.assertTrue(np.isfinite(changed).all())
        self.assertGreater(new["__TEAM_PASS_BASELINE__|AAA"]["pregame_pass_attempt_forecast"],
                           old["__TEAM_PASS_BASELINE__|AAA"]["pregame_pass_attempt_forecast"])
        self.assertEqual(new["__FINAL_ROLE_DEFENSE__|AAA"]["receiver_td_factors"]["WAAA"],1.18)
        self.assertEqual(new["__FINAL_ROLE_DEFENSE__|AAA"]["rusher_td_factors"]["RAAA"],.82)
        for team in ("AAA","BBB"):
            o=new["__OPPORTUNITY__|"+team]
            self.assertAlmostEqual(sum(o["active_target_rates_pg"].values())+
                                   o["other_target_allocation_budget_pg"],o["target_budget_after"])
            self.assertAlmostEqual(sum(o["active_carry_rates_pg"].values())+
                                   o["other_carry_allocation_budget_pg"],o["carry_budget_after"])
            p=new["__TEAM_PLAYS__|"+team]
            np.testing.assert_array_equal(p["simulated_plays"],p["simulated_dropbacks"]+p["simulated_rushes"])

    def test_invalid_factor_refused(self):
        pool,rates=sim_fixture()
        with self.assertRaisesRegex(ValueError,"outside validated bounds"):
            simulate_stat_driven_dfs(pool,rates,n_sims=100,role_channel_ledger=[
                {"player":"WAAA","team":"AAA","opponent":"BBB","factor_by_stat_channel":{"targets":2.}}])

if __name__=="__main__":
    unittest.main()
