import unittest
import pandas as pd
from scripts.audit_nfl_historical_salary import parse_salary,join_slate,ACT,HIST,MEAN,P90
class HistoricalSalaryTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({"Position":["WR","RB","DST"],"Name":["A.J. Brown","Test Runner","Eagles"],
            "ID":[1,2,3],"Roster Position":["WR/FLEX","RB/FLEX","DST"],"Salary":[7000,5000,3000],
            "Game Info":["PHI@WSH 10/04/2026 01:00PM ET"]*3,"TeamAbbrev":["PHI","WSH","PHI"]})
    def test_normalized_match_and_coverage(self):
        salary,date=parse_salary(self.fixture(),2026,4,min_games=1)
        self.assertEqual(date,"2026-10-04")
        scores=pd.DataFrame({"season":[2026]*3,"week":[4]*3,"game":["PHI@WAS"]*3,"team":["PHI","WAS","PHI"],
            "position":["WR","RB","WR"],"player":["AJ Brown","Test Runner","Unlisted"],
            ACT:[20.,15.,5.],HIST:[15.,14.,4.],MEAN:[16.,12.,6.],P90:[25.,20.,8.]})
        f,c=join_slate(salary,scores)
        self.assertEqual(len(f),2)
        self.assertEqual(c["salary_offense"],2)
        self.assertEqual(c["eligible_matched_source_players"],3)
        self.assertAlmostEqual(c["forecast_match_pct"],200/3)
        self.assertEqual(c["full_salary_offense_match_pct"],100.)
    def test_reject_wrong_slate(self):
        for bad in ("PHI@WSH 10/04/2026 08:20PM ET","PHI@WSH 10/03/2026 01:00PM ET"):
            f=self.fixture();f["Game Info"]=bad
            with self.assertRaisesRegex(ValueError,"Sunday afternoon"):
                parse_salary(f,2026,4,min_games=1)
    def test_reject_duplicate_ids_and_captain(self):
        f=self.fixture();f.loc[1,"ID"]=1
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            parse_salary(f,2026,4,min_games=1)
        f=self.fixture();f.loc[0,"Roster Position"]="CPT"
        with self.assertRaisesRegex(ValueError,"Classic"):
            parse_salary(f,2026,4,min_games=1)
if __name__=="__main__": unittest.main()
