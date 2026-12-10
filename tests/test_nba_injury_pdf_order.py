"""Regression tests for the unified NBA official injury PDF parser."""
import unittest
from unittest.mock import patch
from datetime import date
from nba_engine import injury_report as I

HEADER = "Injury Report: 12/10/26 10:30 AM"
COLUMNS = "Game Date   Game Time   Matchup   Team   Player Name   Current Status   Reason"
def page(rows, n=1, total=1, reverse=False):
    lines=[HEADER,COLUMNS,*rows,f"Page {n} of {total}"]
    return "\n".join(lines[::-1] if reverse else lines)

class Page:
    def __init__(self, text):self.text=text
    def extract_text(self, **kw):return self.text

class ParserTest(unittest.TestCase):
    def parse(self, pages, games=("CHI@ORL",), partial=True):
        with patch.object(I,"PdfReader",return_value=type("Reader",(),{"pages":[Page(p) for p in pages]})()):
            return I.parse_official_injury_pdf(b"%PDF-test",target_games=games,document_date=date(2026,12,10),allow_partial=partial)

    def test_both_directions(self):
        rows=["12/10/2026   07:00 (ET)   CHI@ORL   Chicago Bulls   Test, Alex   Out   Injury",
              "    Example, Chris   Questionable   Illness",
              "    Orlando Magic   Sample, Jordan   Available   Injury"]
        for reverse in (False,True):
            with self.subTest(reverse=reverse):
                df=self.parse([page(rows,reverse=reverse)])
                self.assertEqual(df.attrs["submitted_games"],["CHI@ORL"])
                self.assertEqual(list(zip(df.team,df.player,df.status)),
                                 [("CHI","Alex Test","Out"),("CHI","Chris Example","Questionable"),("ORL","Jordan Sample","Available")])
    def test_page_break_mixed_orders(self):
        a=page(["CHI@ORL   Chicago Bulls   Test, Alex   Out   Injury"],1,2,True)
        b=page(["   Example, Chris   Probable   Illness","   Orlando Magic   Sample, Jordan   Doubtful   Injury"],2,2)
        df=self.parse([a,b])
        self.assertEqual(list(df.team),["CHI","CHI","ORL"])
        self.assertEqual(I.injury_exclusions(df,{"CHI":1,"ORL":1})[0],{("CHI","alextest"),("ORL","jordansample")})
    def test_partial_games(self):
        df=self.parse([page(["CHI@ORL   Chicago Bulls   Test, Alex   Out   Injury",
                             "   Orlando Magic   NOT YET SUBMITTED",
                             "DET@PHI   Detroit Pistons   Example, Chris   Out   Injury",
                             "   Philadelphia 76ers   Sample, Jordan   Available   Injury"])],("CHI@ORL","DET@PHI","IND@WAS"))
        self.assertEqual(df.attrs["submitted_games"],["DET@PHI"])
        self.assertEqual(df.attrs["pending_games"],["CHI@ORL","IND@WAS"])
        self.assertEqual(set(df.game),{"DET@PHI"})
    def test_no_unverified_context(self):
        for row in ("Test, Alex   Out   Injury","CHI@ORL   Detroit Pistons   Test, Alex   Out   Injury"):
            with self.subTest(row=row),self.assertRaises(ValueError):
                self.parse([page([row])])
    def test_ambiguous_order(self):
        with self.assertRaisesRegex(ValueError,"reading order"):
            self.parse(["CHI@ORL   Chicago Bulls   Test, Alex   Out   Injury"])
    def test_incomplete_name(self):
        with self.assertRaises(ValueError):
            self.parse([page(["CHI@ORL   Chicago Bulls   Alex Test   Out   Injury"])])
    def test_split_name(self):
        df=self.parse([page(["CHI@ORL   Chicago Bulls   Test,   Alex   Out   Injury",
                             "Orlando Magic   Udeh   Jr.,Ernest   Out   Injury"])])
        self.assertEqual(list(df.player),["Alex Test","Ernest Udeh Jr."])
    def test_conflicting_status(self):
        with self.assertRaises(ValueError):
            self.parse([page(["CHI@ORL   Chicago Bulls   Test, Alex   Out   Injury",
                              "Test, Alex   Available   Injury",
                              "Orlando Magic   Sample, Jordan   Probable   Injury"])])
    def test_pdf_kerning(self):
        df=self.parse([page(["CHI@ORL   Chi cagoBulls   Test,Alex   Out   Injury",
                             "OrlandoMagic   Sample,Jordan   Available   Injury",
                             "DET@PHI   DetroitPistons   NOT YETSUBMITTED",
                             "Philadelphia76ers   Example,Chris   Out   Injury"])],("CHI@ORL","DET@PHI"))
        self.assertEqual(df.attrs["submitted_games"],["CHI@ORL"])
        self.assertEqual(df.attrs["pending_games"],["DET@PHI"])
        self.assertEqual(list(zip(df.team,df.player)),[("CHI","Alex Test"),("ORL","Jordan Sample")])
    def test_strict_partial(self):
        with self.assertRaises(ValueError):
            self.parse([page(["CHI@ORL   Chicago Bulls   NOT YET SUBMITTED",
                              "Orlando Magic   NOT YET SUBMITTED"])],partial=False)

if __name__=="__main__":unittest.main()
