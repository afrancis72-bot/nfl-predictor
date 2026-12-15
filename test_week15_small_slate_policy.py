import unittest
from ai2_nfl_portfolio_risk import maximum_player_appearances, overlap_conflicts

class SmallSlatePolicyTests(unittest.TestCase):
    def test_integer_exposure(self):
        p = {"Position": "WR", "Salary": 7000}
        for count, expected in [(1,1),(4,2),(5,2)]:
            self.assertEqual(maximum_player_appearances(p,count,.5,small_slate=True),expected)

    def test_value_player_policy(self):
        p = {"Position": "WR", "Salary": 4200}
        self.assertEqual(maximum_player_appearances(p,4,.5),1)
        self.assertEqual(maximum_player_appearances(p,4,.5,small_slate=True),2)

    def test_uncertain_rb_cap_preserved(self):
        p = {"Position": "RB", "Salary": 6000, "emerging_role_limited": True}
        self.assertEqual(maximum_player_appearances(p,4,1.,small_slate=True),1)

    def test_overlap(self):
        roster = [{"ID": str(i)} for i in range(9)]
        self.assertFalse(overlap_conflicts(roster,[list(map(str,range(7)))],max_shared=7))
        self.assertTrue(overlap_conflicts(roster,[list(map(str,range(8)))],max_shared=7))
        self.assertTrue(overlap_conflicts(roster,[list(map(str,range(9)))],max_shared=7))

if __name__ == "__main__":
    unittest.main()
