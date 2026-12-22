"""Offline configurable one-click workflow and simulation reuse regression."""
import csv
import io
import unittest
from unittest.mock import patch
from dataclasses import replace
import pandas as pd
from ai2_nfl_oneclick import build_oneclick_portfolio
from ai2_nfl_configurable_portfolio import PortfolioSettings, verify_selected

class ConfigurableOneClickTests(unittest.TestCase):
    def test_three_game_25_lineup_and_rebuild(self):
        games=3
        matchups = [("ARI", "DAL"), ("LV", "NYJ"), ("KC", "DEN")][:games]
        salary, observations = [], []
        index = 0
        for away, home in matchups:
            game = f"{away}@{home} 11/01/2026 01:00PM ET"
            for team in (away, home):
                roster = [("QB", 1, 7000), ("RB", 3, 6500),
                          ("WR", 3, 5500), ("TE", 2, 4500), ("DST", 1, 3200)]
                for pos, quantity, price in roster:
                    for k in range(quantity):
                        index += 1
                        name = f"{team} {pos} {k}"
                        status = "OUT" if team == "DAL" and pos == "RB" and k == 0 else ""
                        salary.append({"ID":str(index), "Name":name, "Position":pos,
                            "Salary":price, "TeamAbbrev":team, "Status":status, "Game Info":game})
                        if pos == "DST":
                            continue
                        for week in range(1,8):
                            stat = {"player_display_name":name,"player_name":name,
                                    "player_id":str(index),"recent_team":team,
                                    "position":pos, "season":2026,"week":week,"season_type":"REG",
                                    "attempts":34 if pos=="QB" else 0,
                                    "completions":23 if pos=="QB" else 0,
                                    "passing_yards":240 if pos=="QB" else 0,
                                    "passing_tds":1.5 if pos=="QB" else 0,
                                    "passing_interceptions":0.7 if pos=="QB" else 0,
                                    "sacks_suffered":2 if pos=="QB" else 0,
                                    "carries":3 if pos=="QB" else 15 if pos=="RB" else 0,
                                    "rushing_yards":18 if pos=="QB" else 65 if pos=="RB" else 0,
                                    "rushing_tds":0.2 if pos=="QB" else 0.5 if pos=="RB" else 0,
                                    "targets":3 if pos=="RB" else 7 if pos=="WR" else 4 if pos=="TE" else 0,
                                    "receptions":2 if pos=="RB" else 5 if pos=="WR" else 3 if pos=="TE" else 0,
                                    "receiving_yards":20 if pos=="RB" else 70 if pos=="WR" else 37 if pos=="TE" else 0,
                                    "receiving_tds":0.1 if pos=="RB" else 0.35 if pos=="WR" else 0.2 if pos=="TE" else 0}
                            observations.append(stat)
        writer_buffer = io.StringIO()
        writer = csv.DictWriter(writer_buffer,fieldnames=list(salary[0]))
        writer.writeheader()
        writer.writerows(salary)
        saved = ("test_slate.csv",writer_buffer.getvalue().encode(),"2026-10-28T22:00:00+00:00")
        history = pd.DataFrame(observations)
        settings=PortfolioSettings(max_exposure=.60,max_shared=7,salary_floor=47500,
            mean_floor=.85,limit_combinations=False)
        snapshot={}
        # Block external lookup paths for deterministic software-only fixture.
        with patch("ai2_nfl_auto_intelligence.fetch_weekly",return_value=history), patch(
             "ai2_nfl_auto_intelligence.fetch_official_injury_statuses",return_value=({},{"source":"test fixture"})), patch(
             "ai2_nfl_game_market.fetch_schedule_lines",side_effect=OSError("offline fixture")):
            result=build_oneclick_portfolio(saved,seed=42,count=25,portfolio_settings=settings,
                simulation_snapshot=snapshot,retain_review_worlds=True)
        self.assertEqual(result["configurable_portfolio"]["generated"],25)
        self.assertEqual(len(result["ranked"]),25)
        verify_selected(result["ranked"],settings)
        self.assertNotIn("DAL RB 0",[p["Name"] for x in result["ranked"] for p in x["candidate"]["players"]])
        self.assertIn("inputs",snapshot)
        original_worlds=snapshot["inputs"]["selection_draws"]
        original_scored=snapshot["candidate_cache"]["scored"]
        stricter=replace(settings,max_shared=6)
        with patch("ai2_nfl_oneclick.collect_automatic_baselines",side_effect=AssertionError("must reuse source")), patch(
             "ai2_nfl_oneclick.run_verified_stat_simulation",side_effect=AssertionError("must reuse worlds")), patch(
             "ai2_nfl_oneclick.build_classic_candidates",side_effect=AssertionError("must reuse scored candidates")):
            rerun=build_oneclick_portfolio(saved,seed=42,count=15,portfolio_settings=stricter,
                simulation_snapshot=snapshot,retain_review_worlds=True)
        self.assertIs(snapshot["inputs"]["selection_draws"],original_worlds)
        self.assertIs(snapshot["candidate_cache"]["scored"],original_scored)
        self.assertEqual(rerun["configurable_portfolio"]["requested"],15)
        self.assertEqual(rerun["configurable_portfolio"]["settings"]["max_shared"],6)
        self.assertEqual(result["player_prop_forecasts"],rerun["player_prop_forecasts"])
        with self.assertRaisesRegex(ValueError,"do not match"):
            build_oneclick_portfolio(saved,seed=43,count=15,portfolio_settings=stricter,
                simulation_snapshot=snapshot)

if __name__=="__main__":
    unittest.main()
