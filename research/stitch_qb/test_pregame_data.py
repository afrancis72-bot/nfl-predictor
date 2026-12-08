"""Run: python -m unittest -v test_pregame_data   (no internet needed)"""
import datetime as dt
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import pregame_data as P


def game(**k):
    g = dict(season="2023", week="5", game_id="2023_05_A_B", home_team="B", away_team="A",
             location="Home", game_type="REG", stadium_id="GNB00", result="3",
             home_qb_id="real", away_qb_id="real", ko=P.kickoff("2023-10-08", "13:00"))
    g.update(k)
    g["cutoff"] = g["ko"] - dt.timedelta(minutes=60)
    return g


class Tests(unittest.TestCase):
    def test_kickoff_handles_daylight_saving(self):
        f = lambda d: P.kickoff(d, "13:00").hour
        self.assertEqual([f("2023-11-04"), f("2023-11-05"), f("2024-01-07")], [17, 18, 18])
        self.assertEqual([f("2026-10-31"), f("2026-11-01")], [17, 18])

    def test_starter_rule(self):
        c = [(2, "b"), (1, "a"), (3, "c")]
        self.assertEqual(P.choose_starter(c, {"a", "b"}, set())[0], "a")
        self.assertEqual(P.choose_starter(c, {"b", "c"}, set())[0], "b")      # QB1 inactive
        self.assertEqual(P.choose_starter(c, None, {"a"})[0], "b")            # QB1 ruled out
        self.assertEqual(P.choose_starter(c, {"z"}, set())[0], "z")           # emergency signing
        self.assertIsNone(P.choose_starter(c, {"y", "z"}, set())[0])          # never guess

    def test_starter_ignores_who_really_played(self):
        depth = [dict(game_id="2023_05_A_B", team=t, position="QB", rank=1, gsis_id="qb" + t)
                 for t in "AB"]
        a = P.build_starters([game()], depth, [], [])
        b = P.build_starters([game(home_qb_id="x", away_qb_id="y", result="-40")], depth, [], [])
        self.assertEqual(a, b)
        self.assertEqual(len(a), 2)

    def test_late_injury_news_dropped(self):
        cols = "season,week,team,gsis_id,position,report_status,practice_status,date_modified\n"
        rows = ("2023,5,A,early,WR,Out,,2023-10-06T18:00:00Z\n"
                "2023,5,A,late,WR,Out,,2023-10-08T16:30:00Z\n"
                "2023,5,A,undated,WR,Out,,\n")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for y in P.SEASONS:
                (d / f"injuries_{y}.csv").write_text(cols + (rows if y == 2023 else ""))
            got, drop = P.build_injuries(d, [game()])
            self.assertEqual({r["gsis_id"]: r["grade"] for r in got},
                             {"early": "A", "undated": "B"})
            self.assertEqual(drop[2023, "published after cutoff"], 1)
            # our own dated copy proves the undated row, but only if saved before the cutoff
            (d / "injury_archive").mkdir()
            for stamp, grade in (("20231009T000000Z", "B"), ("20231007T000000Z", "A")):
                (d / "injury_archive" / f"{stamp}_2023.csv").write_text(cols + rows)
                got, _ = P.build_injuries(d, [game()])
                self.assertEqual({r["gsis_id"]: r["grade"] for r in got}["undated"], grade)

    def test_depth_snapshot_never_from_after_cutoff(self):
        head = "dt,team,gsis_id,espn_id,pos_abb,pos_rank\n"
        rows = ("2023-10-07T07:00:00Z,A,old,1,QB,1\n"
                "2023-10-08T07:00:00Z,A,,77,QB,1\n"
                "2023-10-09T07:00:00Z,A,future,3,QB,1\n"
                "2023-09-01T07:00:00Z,B,stale,4,QB,1\n")
        with tempfile.TemporaryDirectory() as d:
            for y in P.SEASONS:
                (Path(d) / f"depth_charts_{y}.csv").write_text(head + (rows if y == 2023 else ""))
            got = P.build_depth(Path(d), [game()], {"77": "mapped"})
        self.assertEqual([r["gsis_id"] for r in got], ["mapped"])

    def test_forecast_respects_publication_delay(self):
        g = game()  # kickoff 17Z, cutoff 16Z
        r = lambda run, f, w: dict(runtime=f"2023-10-08 {run}:00:00", ftime=f"2023-10-08 {f}:00:00",
                                   wsp=w, tmp="50")
        rows = [r("07", "18", "7"), r("13", "15", "1"), r("13", "18", "13"), r("15", "18", "99")]
        self.assertEqual(P.pick_forecast(rows, g["ko"], g["cutoff"])["wsp"], "13")
        self.assertIsNone(P.pick_forecast(rows[3:], g["ko"], g["cutoff"]))

    def test_weather_sites(self):
        with tempfile.TemporaryDirectory() as d:
            f = lambda **k: P.build_weather(Path(d), [game(**k)])
            self.assertEqual(f(stadium_id="DET00")[0]["roof"], "dome")
            self.assertEqual(f(stadium_id="DAL00")[0]["roof"], "retractable")
            self.assertEqual(f(location="Neutral"), [])   # site not trusted
            self.assertEqual(f(), [])                     # no forecast file: missing, not guessed

    def test_validate_stops_leaks(self):
        ok = dict(injuries=[], depth=[], weather=[], starters=[], active=[])
        bad = dict(game_id="2023_05_A_B", published="2023-10-08T16:30:00Z", grade="A")
        P.validate([game()], ok)
        with self.assertRaises(ValueError):
            P.validate([game()], dict(ok, injuries=[bad]))
        with self.assertRaises(ValueError):
            P.validate([game()], dict(ok, injuries=[dict(bad, published="")]))

    def test_apply_weather_removes_game_day_values(self):
        with tempfile.TemporaryDirectory() as d:
            P.write(Path(d) / "pregame_weather.csv", ["game_id", "roof", "wind_mph", "temp_f"],
                    [dict(game_id="2023_05_A_B", roof="outdoors", wind_mph="12.5", temp_f="41"),
                     dict(game_id="2023_05_C_D", roof="retractable", wind_mph="", temp_f="")])
            mk = lambda t: NS(pre=NS(season=2023, week=5, team=t, roof="leak", wind=1, temp=1))
            a, c, x = P.apply_weather([mk("B"), mk("C"), mk("X")], d)
        self.assertEqual((a.pre.roof, a.pre.wind, a.pre.temp), ("outdoors", 12.5, 41.0))
        for g in (c, x):
            self.assertEqual((g.pre.roof, g.pre.wind, g.pre.temp), (None, None, None))


if __name__ == "__main__":
    unittest.main()