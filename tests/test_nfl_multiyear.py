"""No-network regression for frozen multi-season selection and game coverage."""
import unittest
import pandas as pd
from scripts.backtest_nfl_multiyear import (
    ARMS, DEVELOP, YEARS, weeks_for, frozen_games, select_candidate, summarize_coverage
)

def scores(year,offset):
    rows=[]
    for game in ("AAA@BBB","CCC@DDD"):
        for i,pos in enumerate(("QB","RB","WR","TE")):
            actual=10.+i
            rows.append({"season":year,"week":5,"game":game,"player":pos+" "+game,
                "team":game.split("@")[0],"position":pos,"actual_partial_dk":actual,
                "history_mean_partial_dk":actual+5.,"simulated_mean_dk":actual+offset,
                "simulated_p10_dk":actual-3.,"simulated_p90_dk":actual+4.})
    return pd.DataFrame(rows)

class MultiYearTests(unittest.TestCase):
    def test_frozen_calendar_excludes_future_and_postseason(self):
        rows=[dict(season=2026,week=w,game_type="REG",game_id=str(w),
            home_team="BBB",away_team="AAA",home_score=10,away_score=7)
            for w in weeks_for(2026)]
        rows += [dict(rows[-1],week=13,game_id="future",home_score=None),
                 dict(rows[-1],week=12,game_id="post",game_type="POST")]
        result,missing=frozen_games(pd.DataFrame(rows),2026)
        self.assertEqual(len(result),9)
        self.assertEqual(missing,[])
        rows[0]["home_score"]=None
        with self.assertRaisesRegex(ValueError,"Missing completed schedule"):
            frozen_games(pd.DataFrame(rows),2026)

    def test_canceled_game_explicit_not_generic_missing_data(self):
        rows=[dict(season=2022,week=w,game_type="REG",game_id=str(w),
            home_team="BBB",away_team="AAA",home_score=10,away_score=7)
            for w in weeks_for(2022)]
        rows.append(dict(rows[-1],week=17,game_id="canceled",
                        away_team="BUF",home_team="CIN",home_score=None,away_score=None))
        _,missing=frozen_games(pd.DataFrame(rows),2022)
        self.assertEqual(missing,["canceled"])
        rows[-1]["home_team"]="AAA"
        with self.assertRaisesRegex(ValueError,"Unverified completed-game"):
            frozen_games(pd.DataFrame(rows),2022)

    def test_selection_cannot_use_reference_or_confirmation(self):
        data={year:{arm:scores(year,2. if arm=="both" else 4.) for arm in ARMS}
              for year in YEARS}
        picked,_=select_candidate(data)
        self.assertEqual(picked,"both")
        for year in (2024,2025,2026):
            data[year]["both"]=scores(year,40.)
            data[year]["joint_share"]=scores(year,.1)
        self.assertEqual(select_candidate(data)[0],picked)
        for year in DEVELOP:
            data[year]["both"]=scores(year,4.)
        self.assertEqual(select_candidate(data)[0],"neutral")

    def test_week4_context_warmup_is_explicit_and_only_week4(self):
        from scripts.backtest_nfl_player_dk_means import checked_context_coverage
        schedule=pd.DataFrame([dict(season=2025,week=w,home_team="AAA",
            away_team="BBB",game_type="REG") for w in range(1,6)])
        players=[{"TeamAbbrev":"AAA"},{"TeamAbbrev":"BBB"}]
        status=checked_context_coverage([],schedule,players,2025,4,
                                        allow_week4_warmup=True)
        self.assertEqual(status["status"],"neutral_insufficient_current_season_games")
        self.assertEqual(status["stat_rows"],0)
        with self.assertRaisesRegex(ValueError,"Missing pregame contextual evidence"):
            checked_context_coverage([],schedule,players,2025,4)
        with self.assertRaisesRegex(ValueError,"Missing pregame contextual evidence"):
            checked_context_coverage([],schedule,players,2025,5,allow_week4_warmup=True)
        with self.assertRaisesRegex(ValueError,"Missing schedule evidence"):
            checked_context_coverage([],schedule[schedule.week.ne(2)],players,
                                     2025,4,allow_week4_warmup=True)
        with self.assertRaisesRegex(ValueError,"Missing schedule evidence"):
            checked_context_coverage([],schedule,[{"TeamAbbrev":"CCC"}],
                                     2025,4,allow_week4_warmup=True)
        self.assertEqual(checked_context_coverage([{}],schedule,players,2025,5)
                         ["status"],"scored_context")

    def test_coverage_does_not_hide_omissions(self):
        frame=pd.DataFrame([dict(position="WR",modeled_players=4,observed_players=5,
            modeled_without_observed_row=1,observed_not_in_pregame_pool=2,graded_player_games=3)])
        self.assertEqual(summarize_coverage(frame)["WR"]["observed_not_in_pregame_pool"],2)

if __name__=="__main__": unittest.main()
