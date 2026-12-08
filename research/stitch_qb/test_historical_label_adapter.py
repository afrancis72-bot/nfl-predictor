import unittest
from historical_label_adapter import build_team_game

def roster():
    return [dict(gsis_id=q,position=p,status="ACT") for q,p in
            [("q1","QB"),("q2","QB"),("rb","RB"),("wr","WR")]]

def play(i,**kw):
    r=dict(season="2024",week="1",posteam="A",defteam="B",play_id=str(i),
           passer_player_id="",rusher_player_id="",receiver_player_id="",
           yardline_100="10",air_yards="5",play_type="run")
    return dict(r,**kw)

class AdapterTests(unittest.TestCase):
    def test_qb_change_on_run(self):
        ps=[play(1,play_type="pass",pass_attempt="1",passer_player_id="q1",
                 receiver_player_id="wr",complete_pass="1",passing_yards="5"),
            play(2,rush_attempt="1",rusher_player_id="q2",rushing_yards="4"),
            play(3,rush_attempt="1",rusher_player_id="q2",rushing_yards="6",rush_touchdown="1"),
            play(4,rush_attempt="1",rusher_player_id="rb",rushing_yards="2")]
        g=build_team_game(ps,roster(),"q1")
        self.assertEqual(g.qbs["q2"].stats()["carries"],2)
        self.assertEqual(g.qbs["q2"].stats()["rush_yards"],10)
        self.assertEqual(g.qbs["q2"].stats()["rush_tds"],1)
        self.assertEqual(g.runners["rb"][0],1)
        self.assertNotIn("q2",g.runners)
        g.validate()
    def test_wrong_pregame_starter_remains_wrong(self):
        ps=[play(1,rush_attempt="1",rusher_player_id="rb",rushing_yards="2"),
            play(2,rush_attempt="1",rusher_player_id="q2",rushing_yards="4")]
        g=build_team_game(ps,roster(),"q1")
        self.assertEqual(g.pre.starter,"q1")
        self.assertEqual(g.pre.backup,"q2")
        self.assertNotIn("q1",g.qbs)
        self.assertEqual(g.qbs["q2"].plays,2)
    def test_scramble_and_redzone(self):
        ps=[play(1,qb_scramble="1",rush_attempt="1",rusher_player_id="q2",
                 rushing_yards="10",rush_touchdown="1")]
        g=build_team_game(ps,roster(),"q2")
        self.assertEqual(g.qbs["q2"].scrambles,1)
        self.assertEqual(g.qbs["q2"].carries,0)
        self.assertEqual(g.rz_rush["q2"]["2 in10"],[1,1])
        g.validate()
    def test_labels_cannot_change_pregame(self):
        a=build_team_game([play(1,rush_attempt="1",rusher_player_id="q1",rushing_yards="5")],roster(),"q1")
        b=build_team_game([play(1,rush_attempt="1",rusher_player_id="q2",rushing_yards="20")],roster(),"q1")
        self.assertEqual(vars(a.pre),vars(b.pre))
    def test_game_specific_position(self):
        ps=[play(1,pass_attempt="1",passer_player_id="q2",receiver_player_id="wr")]
        self.assertIn("q2",build_team_game(ps,roster(),"q1").qbs)
        rr=roster();rr[1]["position"]="TE"
        with self.assertRaises(ValueError):build_team_game(ps,rr,"q1")

if __name__=="__main__":unittest.main()
