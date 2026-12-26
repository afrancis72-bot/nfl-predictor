"""Portfolio feasibility regressions; synthetic candidates, not real slate replay."""
import unittest
from collections import defaultdict
from unittest.mock import patch
from types import SimpleNamespace
from time import monotonic
import numpy as np
from ai2_nfl_configurable_portfolio import (PortfolioSettings, build_configurable_portfolio,
    score_candidates, verify_selected)
from test_ai2_nfl_configurable_portfolio import fixture

class PortfolioTimeoutTests(unittest.TestCase):
    def test_1281_candidates_30_lineups_preserve_all_restrictions(self):
        rng = np.random.default_rng(17)
        templates, _, _ = fixture(60)
        players = defaultdict(list)
        for template in templates:
            for p in template["players"]:
                players[p["Position"],p["TeamAbbrev"]].append(p)
        scored = []
        seen = set()
        while len(scored)<1281:
            t = templates[len(scored)%len(templates)]
            roster = [dict(players[p["Position"],p["TeamAbbrev"]][int(rng.integers(len(players[p["Position"],p["TeamAbbrev"]])) )]) for p in t["players"]]
            ids = tuple(sorted(p["ID"] for p in roster))
            if len(set(ids))!=9 or ids in seen:
                continue
            roster[0]["Salary"] += 600
            seen.add(ids)
            q = float(rng.uniform(140,156))
            scored.append(dict(candidate=dict(players=roster,salary=sum(p["Salary"] for p in roster)),
                               simulated_mean=q,simulated_p90=q+35,simulated_p99=q+55))
        settings = PortfolioSettings()
        start=monotonic()
        with patch("ai2_nfl_configurable_portfolio.milp",side_effect=AssertionError("No solver needed for full feasible portfolio")):
            ranked, report = build_configurable_portfolio(scored,30,settings)
        self.assertEqual(len(ranked),30)
        self.assertEqual(report["qualifying_candidates"],1281)
        self.assertEqual(report["settings"]["max_exposure"],.35)
        self.assertIn("not proven optimal",report["status"])
        verify_selected(ranked,settings)
        print("1281-candidate 30-lineup stress fixture elapsed:", round(monotonic()-start,3), "seconds")

    def test_timeout_retains_verified_partial_no_relaxation(self):
        candidates, players, draws = fixture(3)
        scored=score_candidates(candidates,players,draws)
        settings=PortfolioSettings(salary_floor=47500,max_exposure=.1)
        with patch("ai2_nfl_configurable_portfolio.milp",return_value=SimpleNamespace(status=1,x=None)) as solver:
            ranked,report=build_configurable_portfolio(scored,30,settings)
        self.assertEqual(len(ranked),3)
        self.assertEqual(report["generated"],3)
        self.assertEqual(report["tests"],[])
        self.assertIsNone(report["suggestion"])
        self.assertIn("interrupted",report["status"])
        self.assertEqual(solver.call_count,1)
        verify_selected(ranked,settings)

if __name__=="__main__":
    unittest.main()
