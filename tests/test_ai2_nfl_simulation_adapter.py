"""Fail-closed NFL simulation adapter tests (no real-data validation claim)."""
import unittest
from unittest.mock import patch
import pandas as pd
from ai2_nfl_simulation_adapter import run_verified_stat_simulation


def pool():
    return pd.DataFrame([dict(ID="101", Name="Example QB", Position="QB",
                              TeamAbbrev="AAA", Salary=6500, game="AAA@BBB",
                              proj=20.0, optimizer_eligible=True,
                              weekly_projection_valid=True, opportunity_verified=True),
                         dict(ID="102", Name="Example RB", Position="RB",
                              TeamAbbrev="BBB", Salary=5100, game="AAA@BBB",
                              proj=11.0, optimizer_eligible=True,
                              weekly_projection_valid=True, opportunity_verified=True)])


def rates():
    return pd.DataFrame([dict(player="Example QB", team="AAA", position="QB",
                              games_played=6, pass_attempts_pg=32,
                              carries_pg=3, targets_pg=0, source="NFLVERSE_OBSERVED"),
                         dict(player="Example RB", team="BBB", position="RB",
                              games_played=6, pass_attempts_pg=0, carries_pg=12,
                              targets_pg=3, source="NFLVERSE_OBSERVED")])


class AdapterTests(unittest.TestCase):
    def test_verified_inputs_reach_engine(self):
        with patch("ai2_nfl_simulation_adapter.simulate_stat_driven_dfs",
                   return_value=("players", "points", "stats")) as engine:
            result = run_verified_stat_simulation(pool(), rates(), n_sims=10000)
        self.assertEqual(result, ("players", "points", "stats"))
        engine.assert_called_once()
        self.assertIs(engine.call_args.kwargs["allow_role_proxies"], False)

    def test_source_checked_defense_weight_reaches_stat_engine(self):
        from ai2_nfl_defensive_efficiency import build_defense_profiles
        allowances = pd.DataFrame([dict(
            defense="AAA", position="RB", multiplier=1.20,
            player_game_observations=60,
            source="nflverse observed pregame opponent_team, player-week partial DK")])
        profiles = build_defense_profiles(allowances, 2026, 11)
        with patch("ai2_nfl_simulation_adapter.simulate_stat_driven_dfs",
                   return_value=("players", "points", "stats")) as engine:
            run_verified_stat_simulation(
                pool(), rates(), defense_profiles=profiles, defense_weight=.25)
        self.assertEqual(engine.call_args.kwargs["defense_profiles"], profiles)
        self.assertEqual(engine.call_args.kwargs["defense_weight"], .25)

    def test_role_specific_prior_changes_stat_engine_inputs_not_points(self):
        from ai2_nfl_role_defense_engine import SOURCE
        p = pd.DataFrame([{
            "defense":"AAA","role":"RB1","position":"RB",
            "channel":"carries","observations":8,"defense_games":6,
            "opportunities":90.,"raw_relative_pct":.20,
            "shrunk_relative_pct":.10,"source":SOURCE,
            "target_season":2026,"target_week":11,
        }])
        ranks=[{
            "Player":"Example RB","Team":"BBB","Opponent":"AAA",
            "Position":"RB","Role":"RB1","Slate status":"",
            "Player history games":6,
            "Role evidence":"Pregame within-team usage rank; not official lineup or coverage",
        }]
        originals = rates()
        with patch("ai2_nfl_simulation_adapter.simulate_stat_driven_dfs",
                   return_value=("players","points",{})) as engine:
            _pl,_sc,ledger=run_verified_stat_simulation(
                pool(), originals, role_defense_profiles=p,
                role_defense_assignments=ranks, role_defense_strength=1.,
                role_defense_target_season=2026,
                role_defense_target_week=11)
        # Rebuild strength 1.0 must leave historical inputs unchanged and
        # pass a single validated factor to the final allocation stage.
        adjusted=engine.call_args.args[1]
        self.assertAlmostEqual(
            float(adjusted.loc[adjusted.player=="Example RB","carries_pg"].iloc[0]),
            12.)
        effects=engine.call_args.kwargs["role_channel_ledger"]
        self.assertEqual(len(effects),1)
        self.assertEqual(effects[0]["player"],"Example RB")
        self.assertAlmostEqual(effects[0]["factor_by_stat_channel"]["carries"],1.10)
        self.assertAlmostEqual(float(originals.iloc[1].carries_pg),12.)
        self.assertEqual(ledger["__ROLE_DEFENSE_STAT_CHANNELS__"]["adjusted_players"],1)
        self.assertFalse(ledger["__ROLE_DEFENSE_STAT_CHANNELS__"][
            "independent_simulator_accuracy_validated"])

    def test_unsourced_defensive_adjustment_rejected(self):
        fake = {("AAA", "RB"): {
            "source": "made up factor", "sample": 100, "factor": 1.25}}
        with self.assertRaisesRegex(ValueError, "Unverified defensive"):
            run_verified_stat_simulation(
                pool(), rates(), defense_profiles=fake, defense_weight=.25)

    def test_invalid_defense_weight_rejected(self):
        with self.assertRaisesRegex(ValueError, "Defensive matchup weight"):
            run_verified_stat_simulation(
                pool(), rates(), defense_weight=float("nan"))

    def test_ineligible_player_never_reaches_engine(self):
        p = pool()
        p.loc[len(p)] = dict(ID="999", Name="Ineligible WR", Position="WR",
                             TeamAbbrev="AAA", Salary=3000, game="AAA@BBB",
                             proj=0.0, optimizer_eligible=False,
                             weekly_projection_valid=False, opportunity_verified=False)
        with patch("ai2_nfl_simulation_adapter.simulate_stat_driven_dfs",
                   return_value=("players", "points", "stats")) as engine:
            run_verified_stat_simulation(p, rates())
        passed_pool = engine.call_args.args[0]
        self.assertEqual(set(passed_pool["ID"].astype(str)), {"101", "102"})
        self.assertNotIn("999", passed_pool["ID"].astype(str).tolist())

    def test_unverified_opportunity_blocks(self):
        p = pool()
        p.loc[0, "opportunity_verified"] = False
        with self.assertRaisesRegex(ValueError, "verified"):
            run_verified_stat_simulation(p, rates())

    def test_role_proxy_blocks(self):
        r = rates()
        r.loc[0, "source"] = "ROLE_PROXY_NO_HISTORY"
        with self.assertRaisesRegex(ValueError, "role-proxy"):
            run_verified_stat_simulation(pool(), r)

    def test_missing_provenance_blocks(self):
        with self.assertRaisesRegex(ValueError, "provenance"):
            run_verified_stat_simulation(pool(), rates().drop(columns="source"))

    def test_incomplete_game_blocks(self):
        p = pool().iloc[:1].copy()
        with self.assertRaisesRegex(ValueError, "Incomplete matchup"):
            run_verified_stat_simulation(p, rates())

    def test_missing_draftkings_id_blocks(self):
        p = pool()
        p.loc[0, "ID"] = ""
        with self.assertRaisesRegex(ValueError, "nonempty DraftKings ID"):
            run_verified_stat_simulation(p, rates())

    def test_fractional_simulation_count_blocks(self):
        with self.assertRaisesRegex(ValueError, "integer"):
            run_verified_stat_simulation(pool(), rates(), n_sims=10000.5)

    def test_non_numeric_historical_rate_blocks(self):
        r = rates()
        r["pass_attempts_pg"] = r["pass_attempts_pg"].astype(object)
        r.loc[0, "pass_attempts_pg"] = "unknown"
        with self.assertRaisesRegex(ValueError, "Invalid historical opportunity"):
            run_verified_stat_simulation(pool(), r)

    def test_inapplicable_opportunity_nulls_are_allowed(self):
        r = rates()
        r.loc[1, "pass_attempts_pg"] = float("nan")
        with patch("ai2_nfl_simulation_adapter.simulate_stat_driven_dfs",
                   return_value=("players", "points", "stats")) as engine:
            run_verified_stat_simulation(pool(), r)
        engine.assert_called_once()

    def test_missing_applicable_targets_blocks(self):
        r = rates()
        r.loc[1, "targets_pg"] = float("nan")
        with self.assertRaisesRegex(ValueError, "targets_pg"):
            run_verified_stat_simulation(pool(), r)

    def test_nonfinite_projection_blocks(self):
        p = pool()
        p.loc[0, "proj"] = float("nan")
        with self.assertRaisesRegex(ValueError, "positive finite independent projection"):
            run_verified_stat_simulation(p, rates())

    def test_invalid_salary_blocks(self):
        p = pool()
        p.loc[0, "Salary"] = 0
        with self.assertRaisesRegex(ValueError, "positive finite DraftKings salary"):
            run_verified_stat_simulation(p, rates())

    def test_unsupported_position_blocks(self):
        p = pool()
        p.loc[0, "Position"] = "K"
        with self.assertRaisesRegex(ValueError, "Unsupported NFL roster position"):
            run_verified_stat_simulation(p, rates())

    def test_missing_historical_games_blocks(self):
        r = rates()
        r.loc[0, "games_played"] = 0
        with self.assertRaisesRegex(ValueError, "games_played"):
            run_verified_stat_simulation(pool(), r)

    def test_blank_source_blocks(self):
        r = rates()
        r.loc[0, "source"] = ""
        with self.assertRaisesRegex(ValueError, "nonempty"):
            run_verified_stat_simulation(pool(), r)

    def test_missing_matchup_blocks(self):
        p = pool()
        p.loc[0, "game"] = ""
        with self.assertRaisesRegex(ValueError, "matchup"):
            run_verified_stat_simulation(p, rates())


if __name__ == "__main__":
    unittest.main()
