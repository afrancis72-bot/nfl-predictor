"""Synthetic structural tests, not historical performance validation."""
import unittest
from collections import Counter
from dataclasses import replace
import numpy as np
import pandas as pd
from ai2_nfl_configurable_portfolio import (
    PortfolioSettings, score_candidates, build_configurable_portfolio,
    eligible, verify_selected)
from ai2_nfl_export import export_classic_candidates
from ai2_nfl_portfolio_audit import portfolio_audit_csv


def fixture(n=26):
    # Six-team slate; deliberately independent identities between rosters,
    # preserving team stack, legal FLEX, salary and no opposing DST.
    teams=["BUF","MIA","KC","DEN","BAL","PIT"]
    matchup=dict(zip(teams,["MIA","BUF","DEN","KC","PIT","BAL"]))
    candidates=[];players=[]
    for i in range(n):
        qb=teams[i%6]
        rb2=teams[(i+2)%6]
        dst=qb
        safe=[t for t in teams if t!=matchup[dst]]
        roster=[]
        for j,(pos,team,salary) in enumerate([
            ("QB",qb,6500),("RB",qb,6500),("RB",rb2,6500),
            ("WR",qb,5500),("WR",safe[2],5500),("WR",safe[3],5500),
            ("TE",qb,4500),("WR",safe[4],5500),("DST",dst,3000)]):
            p=dict(ID=f"{i}-{j}",Name=f"Player {i}-{j}",Position=pos,TeamAbbrev=team,
                opponent=matchup[team],Salary=salary,opportunity_verified=True,
                projected_targets=6.,projected_touches=15.,proj=15.)
            roster.append(p);players.append(p)
        candidates.append(dict(players=roster,salary=sum(p["Salary"] for p in roster)))
    draws=np.random.default_rng(5).normal(15,4,(300,len(players)))
    return candidates,pd.DataFrame(players),draws


class ConfigurablePortfolioTests(unittest.TestCase):
    def test_full_25_and_export_and_actual_audit(self):
        c,p,d=fixture()
        settings=PortfolioSettings(max_exposure=.60,max_shared=7,salary_floor=47500,mean_floor=.85,limit_combinations=False)
        scored=score_candidates(c,p,d)
        ranked,report=build_configurable_portfolio(scored,25,settings,diagnostics=False)
        self.assertEqual(len(ranked),25)
        self.assertEqual(report["generated"],25)
        verify_selected(ranked,settings)
        self.assertEqual(len(export_classic_candidates([x["candidate"] for x in ranked]).splitlines()),26)
        self.assertIn("60%",portfolio_audit_csv(ranked,seed=42).decode())
        self.assertEqual(report["settings"]["max_shared"],7)

    def test_partial_and_one_appearance_exception(self):
        c,p,d=fixture(3)
        scored=score_candidates(c,p,d)
        settings=PortfolioSettings(salary_floor=47500,max_exposure=.1,max_shared=7,limit_combinations=False)
        ranked,report=build_configurable_portfolio(scored,25,settings,diagnostics=False)
        self.assertEqual(len(ranked),3)
        self.assertEqual(report["generated"],3)
        verify_selected(ranked,settings)

    def test_actual_exposure_not_requested_count_and_diagnostic(self):
        c,p,d=fixture(3)
        # Every candidate shares the same QB and receiver; <=60% actual
        # exposure permits only a single roster under the one-use exception.
        for candidate in c[1:]:
            candidate["players"][0]=c[0]["players"][0]
            # Preserve stack by using original TE with same team as anchor.
            candidate["players"][3]=c[0]["players"][3]
            for player in candidate["players"]:
                if player["Position"]=="DST":
                    player["TeamAbbrev"]="BUF";player["opponent"]="MIA"
                elif player["TeamAbbrev"]=="MIA":
                    player["TeamAbbrev"]="KC";player["opponent"]="DEN"
            # ensure two RB teams remain distinct
            rb=[x for x in candidate["players"] if x["Position"]=="RB"]
            rb[0]["TeamAbbrev"]="BUF";rb[0]["opponent"]="MIA"
            rb[1]["TeamAbbrev"]="KC";rb[1]["opponent"]="DEN"
        settings=PortfolioSettings(salary_floor=47500,max_exposure=.60,max_shared=7,limit_combinations=False)
        scored=score_candidates(c,p,d)
        ranked,report=build_configurable_portfolio(scored,25,settings)
        self.assertEqual(len(ranked),1)
        self.assertTrue(report["tests"])
        self.assertEqual(report["settings"]["max_exposure"],.60)
        verify_selected(ranked,settings)
        self.assertEqual(report["requested"],25)

    def test_zero_and_verified_relaxation(self):
        c,p,d=fixture(5)
        scored=score_candidates(c,p,d)
        settings=PortfolioSettings(salary_floor=50000,max_exposure=1.,max_shared=7,limit_combinations=False)
        ranked,report=build_configurable_portfolio(scored,4,settings)
        self.assertEqual(ranked,[])
        self.assertEqual(report["qualifying_candidates"],0)
        # All fixture rosters total $48,?00; use 100-dollar floor check
        self.assertTrue(report["tests"])

    def test_role_risk_and_overlap_independent(self):
        c,p,d=fixture(3)
        # same full roster is deduplicated; no duplicate entry can be emitted
        scored=score_candidates([c[0],c[0]],p,d)
        self.assertEqual(len(scored),1)
        settings=PortfolioSettings(salary_floor=47500,max_exposure=1.,max_shared=8,limit_combinations=False)
        ranked,_=build_configurable_portfolio(scored,3,settings,diagnostics=False)
        self.assertEqual(len(ranked),1)
        c[0]["players"][0]["conditional_qb_active"]=True
        with self.assertRaises(ValueError):
            score_candidates([c[0]],p,d)

    def test_projection_and_stack_filters(self):
        c,p,d=fixture(2)
        scored=score_candidates(c,p,d)
        settings=PortfolioSettings(salary_floor=47500,mean_floor=.70,min_player_points=20.)
        pool,rejections,_=eligible(scored,settings)
        self.assertEqual(len(pool),0)
        self.assertEqual(rejections["Minimum player projection"],2)
        self.assertEqual(len(eligible(scored,replace(settings,min_player_points=0,min_receivers=2))[0]),2)

if __name__=="__main__":
    unittest.main()
