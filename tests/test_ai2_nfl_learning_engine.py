import unittest
import pandas as pd
import numpy as np
from ai2_nfl_learning_engine import build_week_features,feature_columns,fit_and_predict,observed_games

class LearningSafetyTests(unittest.TestCase):
    def test_no_target_week_features(self):
        h=pd.DataFrame({"season":[2025],"week":[5]})
        with self.assertRaisesRegex(ValueError,"future"):
            build_week_features(h,pd.DataFrame(),2025,5)

    def test_allowlist_rejects_outcomes(self):
        x=pd.DataFrame({"last3_targets":[2.],"season_dk":[4.],"actual_dk":[30.],
                        "postgame_score":[30.],"week":[5],"role_rank":[1.]})
        self.assertEqual(set(feature_columns(x)),{"last3_targets","season_dk","role_rank"})

    def test_chronological_train_test_required(self):
        x=pd.DataFrame({"season":[2025],"week":[5]})
        with self.assertRaisesRegex(ValueError,"overlaps"):
            fit_and_predict(x,x)

    def test_snap_confirmed_zero_and_missing_are_distinct(self):
        h=pd.DataFrame([{"season":2025,"week":1,"player_name":"Player One","recent_team":"TEN","position":"TE",
                         "rushing_yards":0,"rushing_tds":0,"receiving_yards":20,"receptions":2,"receiving_tds":0}])
        s=pd.DataFrame([{"season":2025,"week":1,"player":"Player Two","team":"TEN","position":"TE",
                         "offense_snaps":20,"offense_pct":30}])
        x=observed_games(h,s)
        self.assertEqual(len(x),2)
        self.assertEqual(x.loc[x.snap_only_zero,"dk"].iloc[0],0.)
        self.assertEqual(x.loc[~x.snap_only_zero,"dk"].iloc[0],4.)

if __name__=="__main__":unittest.main()
