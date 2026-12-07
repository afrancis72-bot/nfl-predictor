"""Regression tests for the NFL rebuild; synthetic cases test policy, not skill."""
import unittest
import pandas as pd
from props_data import make_rates, COUNT_COLS
from ai2_nfl_portfolio_risk import (maximum_player_appearances,
    combination_conflicts, portfolio_combination_violations, injury_stress_report)
from ai2_nfl_role_evidence import player_opportunity_evidence


def player(ident, pos="WR", salary=6000, **kwargs):
    return {"ID":str(ident),"Name":str(ident),"Position":pos,
            "Salary":salary,"proj":12.,**kwargs}


class RebuildRegression(unittest.TestCase):
    def test_current_team_only(self):
        def observation(season,week,team,carries):
            row={c:0. for c in COUNT_COLS.values()}
            row.update(season=season,week=week,recent_team=team,
                       player_name="Example Back",player_id="test",
                       position="RB",carries=carries,rushing_yards=carries*2)
            return row
        raw=pd.DataFrame([observation(2025,17,"AAA",22),
                          observation(2026,2,"AAA",18),
                          observation(2026,7,"BBB",3),
                          observation(2026,11,"BBB",4),
                          observation(2026,14,"BBB",30)])
        r=make_rates(raw,2026,14,prior_seasons=0,current_team_only=True).iloc[0]
        self.assertEqual(r["games_played"],2)
        self.assertEqual(r["team"],"BBB")
        self.assertAlmostEqual(r["carries_pg"],(3*.87**4+4)/(.87**4+1))
        self.assertAlmostEqual(r["current_team_max_dk"],.8)

    def test_single_use_all_offensive_positions(self):
        for pos in ("QB","RB","WR","TE"):
            self.assertEqual(maximum_player_appearances(player(1,pos,5499),15,.35),1)
            self.assertEqual(maximum_player_appearances(player(1,pos,5500),15,.35),5)
        self.assertEqual(maximum_player_appearances(player(1,"DST",3000),15,.35),5)

    def test_pair_and_triple(self):
        self.assertFalse(combination_conflicts([player(i) for i in (1,2,5)], [["1","2","3"]]))
        self.assertTrue(combination_conflicts([player(i) for i in (1,2,5)], [["1","2","3"],["1","2","4"]]))
        self.assertTrue(combination_conflicts([player(i) for i in (1,2,3,7)], [["1","2","3","4"]]))
        self.assertTrue(portfolio_combination_violations([[player(i) for i in (1,2,3)], [player(i) for i in (1,2,3,4)]]))

    def test_carter_like_anomaly(self):
        p=player("carter","RB",4000,observed_current_team_max_dk=2.4)
        p["proj"]=8.06
        self.assertFalse(player_opportunity_evidence(p)[0])

    def test_role_block_even_in_draft(self):
        p=player("restrepo","WR",3200,pregame_role_gate="BLOCK",
                 draft_role_first=True,opportunity_verified=True,
                 observed_games=5,observed_targets_pg=5,projected_targets=5)
        self.assertFalse(player_opportunity_evidence(p)[0])

    def test_stress_report_tracks_unaffected_coexposure(self):
        ranks=[{"candidate":{"players":[player(i) for i in ids]},"simulated_mean":130}
               for ids in [(1,2),(1,3),(2,4)]]
        row=next(x for x in injury_stress_report(ranks) if x["player_id"]=="1")
        self.assertEqual(row["affected_count"],2)
        self.assertEqual(row["unaffected_lineups"],1)
        self.assertEqual(next(x for x in row["coexposures"] if x["player"]=="2")["unaffected"],1)
        self.assertEqual(row["zero_score_sensitivity"][0]["mean_minus_player_mean"],118)


if __name__ == "__main__":
    unittest.main()
