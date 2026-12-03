import unittest
import pandas as pd
from props_data import make_rates
from ai2_nfl_context_rates import contextual_rates
from ai2_nfl_opponent_relative import prior_player_baselines_for_grading
from ai2_nfl_role_defense_engine import CHANNELS

def fixture():
    rows=[]; games=[]
    for week in range(1,9):
        away=week%2==0
        rows.append(dict(season=2026,week=week,season_type="REG",
            player_id="qb1",player_name="Test QB",recent_team="BUF",
            position="QB",opponent_team="NE",attempts=30,completions=20,
            passing_yards=300 if away else 180,passing_tds=2,
            interceptions=0,carries=6,rushing_yards=30,rushing_tds=1,
            receptions=0,receiving_yards=0,receiving_tds=0,targets=0))
        games.append(dict(season=2026,week=week,game_type="REG",
            away_team="BUF" if away else "NE",home_team="NE" if away else "BUF",
            location="Home",roof="outdoors",wind=25 if week==7 else 5))
    games.append(dict(season=2026,week=9,game_type="REG",
        away_team="BUF",home_team="NE",location="Home",roof="outdoors",wind=5))
    salary=[{"Name":"Test QB","TeamAbbrev":"BUF","Position":"QB","Game Info":"BUF@NE 11/08/2026 01:00PM ET"}]
    return pd.DataFrame(rows),pd.DataFrame(games),salary

class ContextTests(unittest.TestCase):
    def test_away_and_wind_have_bounded_auditable_effect(self):
        history,schedule,salary=fixture()
        rates=make_rates(history,2026,9)
        revised,audit=contextual_rates(rates,history,schedule,salary,2026,9)
        row=next(x for x in audit if x["stat"]=="pass_yards_pg")
        self.assertEqual(row["venue_games"],4)
        self.assertEqual(row["severe_wind_games"],1)
        self.assertGreater(row["venue_factor"],1.)
        self.assertGreater(revised.iloc[0].pass_yards_pg,rates.iloc[0].pass_yards_pg)
        self.assertLessEqual(revised.iloc[0].pass_yards_pg,1.15*rates.iloc[0].pass_yards_pg)
        self.assertLessEqual(revised.iloc[0].completions_pg,revised.iloc[0].pass_attempts_pg)

    def test_future_results_cannot_change_pregame_rates(self):
        history,schedule,salary=fixture()
        rates=make_rates(history,2026,9)
        first,a=contextual_rates(rates,history,schedule,salary,2026,9)
        future=history.iloc[[0]].assign(week=9,passing_yards=9999)
        second,b=contextual_rates(rates,pd.concat([history,future]),schedule,salary,2026,9)
        pd.testing.assert_frame_equal(first,second)
        self.assertEqual(a,b)

    def test_missing_target_schedule_is_neutral(self):
        history,schedule,salary=fixture()
        rates=make_rates(history,2026,9)
        revised,audit=contextual_rates(rates,history,schedule[schedule.week<9],salary,2026,9)
        pd.testing.assert_frame_equal(rates,revised)
        self.assertEqual(audit,[])

    def test_relief_appearances_not_defensive_evidence(self):
        history,_,_=fixture()
        history.loc[history.week<=3,"attempts"]=2
        history.loc[history.week<=3,"carries"]=0
        self.assertTrue(prior_player_baselines_for_grading(history,2026,4).empty)
        self.assertFalse(prior_player_baselines_for_grading(history,2026,7).empty)
        history.loc[history.week==7,["attempts","carries"]]=0
        self.assertTrue(prior_player_baselines_for_grading(history,2026,7).empty)
        self.assertIn("rush_ypc",CHANNELS["QB"])

if __name__=="__main__":
    unittest.main()
