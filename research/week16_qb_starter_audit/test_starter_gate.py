import unittest
from starter_gate import audit_starters, require_starters

NOW = "2026-12-23T16:30:00Z"
def record(t, p, kind="official_announcement", published="2026-12-22T20:02:00Z", week=16):
    # Synthetic unit-test fixture, not a source verification record.
    return dict(team=t, player=p, kind=kind, published_at=published,
                source_url="https://example.com/fixture", season=2026, week=week)
def audit(teams, modeled, evidence):
    return audit_starters(teams, modeled, evidence, season=2026, week=16, as_of=NOW)

class GateTests(unittest.TestCase):
    def test_announced_starter_overrides_newer_generic_chart(self):
        claims = [record("ATL","Andy Dalton","depth_chart","2026-12-23T12:00:00Z"),
                  record("ATL","Daniel Jones")]
        self.assertIn("Expected Daniel Jones", audit(["ATL"],[("ATL","Andy Dalton")],claims)["ATL"])
        self.assertEqual(audit(["ATL"],[("ATL","Daniel Jones")],claims),{})
    def test_no_history_starter_not_silently_replaced(self):
        self.assertIn("modeled NONE", audit(["PIT"],[],[record("PIT","Will Howard")])["PIT"])
    def test_miami_backup(self):
        self.assertIn("Expected Malik Willis", audit(["MIA"],[("MIA","Kyle McCord")],
                      [record("MIA","Malik Willis","depth_chart")])["MIA"])
    def test_missing_stale_future_and_wrong_week(self):
        for claims in ([],[record("ATL","Daniel Jones",published="2026-12-19T00:00:00Z")],
                       [record("ATL","Daniel Jones",published="2026-12-24T00:00:00Z")],
                       [record("ATL","Daniel Jones",week=15)]):
            self.assertIn("No current",audit(["ATL"],[("ATL","Andy Dalton")],claims)["ATL"])
    def test_conflict(self):
        self.assertIn("Conflicting",audit(["ATL"],[("ATL","Andy Dalton")],
                          [record("ATL","Daniel Jones"),record("ATL","Andy Dalton")])["ATL"])
    def test_multiple_modeled_qbs(self):
        self.assertIn("ATL",audit(["ATL"],[("ATL","Daniel Jones"),("ATL","Andy Dalton")],
                                 [record("ATL","Daniel Jones")]))
    def test_fail_closed(self):
        with self.assertRaisesRegex(ValueError,"QB starter gate failed"):
            require_starters(["ATL"],[],[],season=2026,week=16,as_of=NOW)
    def test_full_slate_missing_team(self):
        self.assertEqual(set(audit(["ATL","PIT"],[("ATL","Daniel Jones")],
                                   [record("ATL","Daniel Jones")])),{"PIT"})

if __name__ == "__main__":
    unittest.main()
