"""Regression for portfolio-aware construction; no live sources or locks."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
from ai2_nfl_configurable_portfolio import PortfolioSettings, eligible, score_candidates, verify_selected
from ai2_nfl_diversified_search import search_diversified, build_diversified_portfolio
from test_ai2_nfl_configurable_portfolio import fixture


class DiversifiedSearchTests(unittest.TestCase):
    def test_concentrated_pool_recovers_full_portfolio_with_same_worlds(self):
        candidates,players,draws=fixture(20)
        initial=score_candidates(candidates[:1],players,draws)
        prepared=players.to_dict("records")
        frozen=draws.copy()
        for combos in (True,False):
            with self.subTest(combinations=combos):
                settings=PortfolioSettings(max_exposure=.35,max_shared=5,salary_floor=48900,
                    mean_floor=.85,min_player_points=6.,min_receivers=1,limit_combinations=combos,style="Ceiling")
                ranked,report,scored=build_diversified_portfolio(initial,prepared,players,draws,10,settings,seed=42)
                self.assertEqual(len(ranked),10)
                verify_selected(ranked,settings)
                pool,_,_=eligible(scored,settings)
                self.assertTrue(all(x["candidate"] in [y["candidate"] for y in pool] for x in ranked))
                self.assertEqual(len(initial),1)
                self.assertEqual(report["settings"]["limit_combinations"],combos)
                self.assertGreater(report["portfolio_aware_search"]["added_candidates"],0)
                np.testing.assert_array_equal(draws,frozen)

    def test_role_and_salary_gates_and_no_invented_lineups(self):
        candidates,players,draws=fixture(5)
        prepared=players.to_dict("records")
        blocked={p["ID"] for p in prepared if p["Position"]=="QB"}
        for p in prepared:
            if p["ID"] in blocked:p["opportunity_verified"]=False
        settings=PortfolioSettings(salary_floor=48900,min_player_points=6.)
        combined,full,report=search_diversified([],prepared,players,draws,10,settings,seed=42,time_limit=.3)
        self.assertFalse(full)
        self.assertEqual(combined,[])
        self.assertEqual(report["added_candidates"],0)

    def test_solver_interrupted_never_relaxes(self):
        candidates,players,draws=fixture(4)
        initial=score_candidates(candidates[:1],players,draws)
        settings=PortfolioSettings(salary_floor=48900,limit_combinations=True)
        with patch("ai2_nfl_diversified_search.milp",return_value=SimpleNamespace(x=None,status=1)),patch(
            "ai2_nfl_configurable_portfolio.milp",return_value=SimpleNamespace(x=None,status=1)):
            ranked,report,scored=build_diversified_portfolio(initial,players.to_dict("records"),players,draws,30,settings,seed=42)
        self.assertEqual(len(ranked),1)
        self.assertTrue(report["settings"]["limit_combinations"])
        self.assertIsNone(report["suggestion"])
        verify_selected(ranked,settings)


if __name__=="__main__":
    unittest.main()
