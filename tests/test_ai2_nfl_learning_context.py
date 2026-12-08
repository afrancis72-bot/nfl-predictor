import unittest
import pandas as pd
from ai2_nfl_learning_context import aggregate_pbp,add_context

class ContextTests(unittest.TestCase):
    def test_prior_week_only_and_zone_counts(self):
        plays=[]
        for w,d in [(1,8),(2,50),(3,2)]:
            plays.append(dict(season=2025,week=w,season_type="REG",game_id=str(w),posteam="TEN",yardline_100=d,
                pass_attempt=1,rush_attempt=0,receiver_player_id="id-1",rusher_player_id=None,
                two_point_attempt=0,air_yards=10,complete_pass=1))
        p,t=aggregate_pbp(pd.DataFrame(plays),2025)
        h=pd.DataFrame([dict(season=2025,week=w,player_name="Test Player",player_id="id-1",recent_team="TEN",position="TE") for w in (1,2,3)])
        panel=pd.DataFrame([dict(season=2025,week=3,name="test player",team="TEN",position="TE")])
        z=add_context(panel,h,p,t)
        self.assertEqual(z.context_pbp_covered.iloc[0],1)
        self.assertEqual(z.context_pbp3_targets.iloc[0],1)
        self.assertEqual(z.context_pbp3_rz10_targets.iloc[0],.5)
        self.assertEqual(z.context_pbp3_endzone_targets_proxy.iloc[0],.5)
if __name__=="__main__":unittest.main()
