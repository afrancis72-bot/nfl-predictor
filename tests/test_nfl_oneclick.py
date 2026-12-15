import unittest
from unittest.mock import patch
from ai2_nfl_oneclick import build_oneclick_portfolio, _slate_week

class OneClickTests(unittest.TestCase):
    def setUp(self):
        csv = ("ID,Name,Position,Salary,Game Info,TeamAbbrev\\n"
               "1,Example,QB,6500,DAL@ARI 11/01/2026 01:00PM ET,DAL\\n")
        self.saved = ("salary.csv", csv.replace("\\n", "\n").encode(),
                      "2026-10-27T22:00:00+00:00")

    def test_week_from_dk_slate(self):
        self.assertEqual(_slate_week(self.saved), (2026, 8))

    @patch("ai2_nfl_oneclick.create_observed_model_pool")
    @patch("ai2_nfl_oneclick.collect_automatic_baselines")
    def test_auto_research_without_projection_upload(self, research, pool):
        research.return_value = {"blockers": [], "injury_meta": {"source": "test"},
                                 "pregame_role_evidence": {"sample": {"Role gate": "PASS"}}}
        pool.side_effect = ValueError("Not enough observed players")
        with self.assertRaisesRegex(ValueError, "Not enough observed players"):
            build_oneclick_portfolio(self.saved, None, seed=42)
        research.assert_called_once_with(self.saved, 2026, 8)
        pool.assert_called_once()


    @patch("ai2_nfl_oneclick.export_classic_candidates", return_value="QB,RB,...\\n")
    @patch("ai2_nfl_oneclick.select_simulated_portfolio")
    @patch("ai2_nfl_oneclick.build_classic_candidates")
    @patch("ai2_nfl_oneclick.run_verified_stat_simulation")
    @patch("ai2_nfl_oneclick.create_observed_model_pool")
    @patch("ai2_nfl_oneclick.collect_automatic_baselines")
    def test_build_20_uses_own_stats_and_one_injury_pass(
            self, research, model_pool, simulation, candidates, selection, exporter):
        import numpy as np
        import pandas as pd
        research.return_value = {
            "blockers": [], "injury_meta": {"source": "https://www.nfl.com/injuries/",
                                           "checked_utc": "2026-10-28T22:00:00Z",
                                           "practice_rows": []},
            "players": __import__("pandas").DataFrame(
                [{"Name": "Breece Hall", "Team": "NYJ",
                  "current_status": "Q", "DK Status": "Q"}]),
            "questionable_count": 1,
            "excluded_count": 0,
            "pregame_role_evidence": {"sample": {"Role gate": "PASS"}},
            "opponent_allowances": pd.DataFrame([dict(
                defense="ARI", position="WR", multiplier=1.23,
                player_game_observations=60,
                source="nflverse observed pregame opponent_team, player-week partial DK")]),
            "opponent_relative_profiles": pd.DataFrame([dict(
                defense="ARI", position="WR", observations=26,
                shrunk_excess_dk=1.47,
                mean_player_baseline_dk=11.05,
                mean_actual_dk=13.12)]),
            "opponent_component_profiles": pd.DataFrame([dict(
                defense="ARI", position="WR",
                channel="receive_yards_per_target",
                expected_yards_per_opp=8.5,
                actual_yards_per_opp=9.7,
                shrunk_efficiency_pct=3.1,
                observations=33, opportunities=210)]),
            "opponent_role_profiles": pd.DataFrame([dict(
                defense="ARI", role="WR1", position="WR", n=7, games=7,
                baseline_dk_avg=15.2, actual_dk_avg=19.2,
                raw_excess_dk=4., shrunk_excess_dk=2.15,
                observed_positive_pct=71.4, source="nflverse pregame")]),
            "opponent_role_details": pd.DataFrame([dict(
                season=2026, week=5, defense="ARI", offense="SEA",
                player="Previous Top WR", position="WR", role="WR1",
                baseline_dk=15.2, actual_dk=19.2, excess_dk=4.,
                prior_games=5, usual_usage=8.1)]),
            "opponent_role_slate": [dict(
                Player="Example Receiver", Team="DAL", Opponent="ARI",
                Position="WR", Role="WR1",
                **{"Defense versus role (raw DK above own average)":4.})]
        }
        players = pd.DataFrame([
            {"ID": str(i), "Name": f"P{i}", "Position": "WR", "Salary": 5000,
             "proj": 10.0, "projection_source": "observed", "TeamAbbrev":"DAL", "game":"DAL@ARI"}
            for i in range(9)])
        # A prior week's changed opinion must not become an invisible ban.
        players.loc[0, "Name"] = "Malik Willis"
        players.loc[2, "Name"] = "Adonai Mitchell"
        raw = pd.DataFrame([{"player": "P0", "team": "DAL", "position": "WR", "games_played": 7, "source": "nflverse weekly stats", "targets_pg": 5.0, "carries_pg": 0.0}])
        outs = [{"player": "Unavailable", "team": "DAL"}]
        model_pool.return_value = (players, raw, outs, {"complete_games":1})
        simulation.return_value = (players, np.full((10000,9), 11.0),
                                   {"P1": {"targets": np.full(10000, 6),
                                            "carries": np.zeros(10000)}})
        candidates.return_value = [{"players": players.to_dict("records"), "salary":50000} for _ in range(20)]
        selection.return_value = [
            {"candidate": {"players": players.to_dict("records"),"salary":50000},
             "contest_tier":"$3" if i < 5 else "$0.50",
             "simulated_mean":99.0,"simulated_p90":105.0,
             "simulated_p99":120.0,"p90_per_1000":2.1}
            for i in range(20)]
        # One-click orchestration test uses a stub scoring ledger. Full
        # scoring component math is tested in dedicated reconciliation tests.
        verified = [
            {"Player":p["Name"],"Team":p["TeamAbbrev"],
             "Position":p["Position"],"DraftKings ID":str(p["ID"]),
             "Audit status":"Verified: per-simulation DK points match components",
             "Sim mean DK":11.0,"Rebuilt mean DK":11.0}
            for p in players.to_dict("records")
        ]
        with patch("ai2_nfl_oneclick.returning_rb_competition",
                   return_value=({}, [])), patch(
                   "ai2_nfl_oneclick.summarize_simulated_players",
                   return_value=verified):
            output = build_oneclick_portfolio(self.saved, seed=117)
        self.assertEqual(len(output["summary"]), 20)
        self.assertEqual(output["seed"], 117)
        self.assertEqual(output["csv"], "QB,RB,...\\n")
        self.assertEqual(simulation.call_args.kwargs["out_players"], outs)
        self.assertIs(simulation.call_args.args[1], raw)
        self.assertEqual(simulation.call_args.kwargs["seed"],117)
        # The previous 0.25 opponent proxy lost to neutral on independent
        # 2026 holdout, so it must remain OFF in the real one-click path.
        self.assertEqual(simulation.call_args.kwargs["defense_weight"],0.0)
        self.assertEqual(
            simulation.call_args.kwargs["defense_profiles"][("ARI","WR")]["factor"],
            1.23)
        self.assertAlmostEqual(
            next(r["Applied yard efficiency multiplier"]
                 for r in output["opponent_matchup_report"]
                 if r["Offense"] == "DAL" and r["Position"] == "WR"), 1.0, places=4)
        relative = next(
            r for r in output["opponent_matchup_report"]
            if r["Offense"] == "DAL" and r["Position"] == "WR")
        self.assertEqual(relative["Opponent-relative DK excess (shrunk)"], 1.47)
        self.assertEqual(relative["Opponent-relative samples"], 26)
        self.assertIs(relative["Opponent-relative adjustment applied"], False)
        channel = next(
            r for r in output["opponent_component_report"]
            if r["Offense"] == "DAL" and r["Position"] == "WR")
        self.assertEqual(channel["Mechanism"], "receive_yards_per_target")
        self.assertEqual(channel["Quality-adjusted efficiency delta %"], 3.1)
        self.assertEqual(channel["Effect on current simulation"],
                         "None - research only")
        self.assertEqual(len(output["opponent_role_player_report"]), 1)
        self.assertEqual(
            output["opponent_role_player_report"][0][
                "Defense versus role (raw DK above own average)"], 4.)
        self.assertEqual(
            output["opponent_role_defense_report"][0]["role"], "WR1")
        self.assertEqual(
            output["opponent_role_prior_opponents"][0]["excess_dk"], 4.)
        self.assertEqual(simulation.call_args.kwargs["defense_weight"], 0.)
        self.assertEqual(candidates.call_args.kwargs["seed"],117)
        modeled = {row["Name"]:row for row in candidates.call_args.args[0]}
        self.assertEqual(modeled["P1"]["projected_targets"],6.0)
        self.assertEqual(modeled["P1"]["projected_touches"],6.0)
        self.assertIn("Malik Willis", modeled)
        self.assertIn("Adonai Mitchell", modeled)
        self.assertEqual(output["audit"]["user_vetoed"], [])
        self.assertEqual(output["pregame_report"]["official_injury_url"],
                         "https://www.nfl.com/injuries/")
        self.assertEqual(output["pregame_report"]["injuries"][0]["Player"],
                         "Breece Hall")



    @patch("ai2_nfl_oneclick.run_verified_stat_simulation")
    @patch("ai2_nfl_oneclick.create_observed_model_pool")
    @patch("ai2_nfl_oneclick.collect_automatic_baselines")
    def test_missing_player_stat_details_block_lineup_generation(
            self, research, pool, simulation):
        import numpy as np
        import pandas as pd
        research.return_value = {
            "blockers":[],
            "injury_meta":{"source":"https://www.nfl.com/injuries/"},
            "pregame_role_evidence": {"sample": {"Role gate": "PASS"}},
            "players": pd.DataFrame([{"Name": "Sample Receiver", "Team": "DAL",
                                      "current_status": "", "DK Status": ""}])}
        players=pd.DataFrame([{
            "ID":"100","Name":"Sample Receiver","Position":"WR",
            "Salary":6200,"TeamAbbrev":"DAL","proj":13.0,"game":"DAL@ARI",
            "projection_source":"nflverse weekly stats"}])
        pool.return_value=(players,pd.DataFrame([{"player":"Sample Receiver"}]),
                           [],{"complete_games":1})
        # Old failure: fantasy points present, no football stats.
        simulation.return_value=(players,np.full((10000,1),11.),
                                 {"__MODEL_VERSION__":"broken"})
        with patch("ai2_nfl_oneclick.returning_rb_competition",
                   return_value=({}, [])), self.assertRaisesRegex(
                   ValueError, "scoring components could not be verified"):
            build_oneclick_portfolio(self.saved,seed=10)

    def test_seed_bounds(self):
        with self.assertRaisesRegex(ValueError, "seed"):
            build_oneclick_portfolio(self.saved, None, seed=-1)

    def test_seed_string_not_silently_accepted(self):
        with self.assertRaisesRegex(ValueError, "seed"):
            build_oneclick_portfolio(self.saved, None, seed="42")

if __name__ == "__main__":
    unittest.main()
