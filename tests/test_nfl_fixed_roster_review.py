import csv,io,unittest
import numpy as np
from ai2_nfl_fixed_roster_review import evaluate_fixed_files,summarize_groups,SLOTS

class FixedRosterReviewTests(unittest.TestCase):
    def setup_worlds(self):
        positions=["QB","RB","RB","WR","WR","WR","TE","RB","DST"]
        teams=["DET","MIN","CAR","DET","GB","TEN","BUF","ATL","DEN"]
        salaries=[6000,7000,6000,6000,5000,5000,4000,8000,3000]
        rows=[dict(ID=str(i+1),Name=f"Player {i+1}",Position=p,TeamAbbrev=t,
                   Salary=s,opponent="NYJ",opportunity_verified=True,projected_targets=6,
                   projected_touches=15) for i,(p,t,s) in enumerate(zip(positions,teams,salaries))]
        x=np.zeros((7000,9));x[3500:]=10
        y=np.zeros((3000,9));y[1500:]=20
        return dict(ids=[str(i+1) for i in range(9)],roster_rows=rows,selection=x,holdout=y,seed=89)
    def csv(self,values=None):
        f=io.StringIO();w=csv.writer(f);w.writerow(["Construction",*SLOTS]);w.writerow(["Balanced",*(values or [f"Player {i} ({i})" for i in range(1,10)])]);return f.getvalue().encode()
    def test_joint_worlds_and_group(self):
        z=evaluate_fixed_files([("test.csv",self.csv())],self.setup_worlds())[0]
        self.assertEqual(z["Status"],"Scored")
        self.assertEqual(z["Salary"],50000)
        self.assertEqual(z["Selection Mean"],45)
        self.assertEqual(z["Selection P90"],90)
        self.assertEqual(z["Holdout P90"],180)
        self.assertEqual(z["RB salary"],21000)
        self.assertEqual(z["WR+TE salary"],20000)
        self.assertEqual(summarize_groups([z])[0]["Scored"],1)
    def test_missing_id_no_fabricated_score(self):
        z=evaluate_fixed_files([("test.csv",self.csv(["999"]+[str(i) for i in range(2,10)]))],self.setup_worlds())[0]
        self.assertEqual(z["Status"],"Not scored")
        self.assertNotIn("Selection Mean",z)
    def test_invalid_slot_no_score(self):
        vals=[str(i) for i in range(1,10)];vals[0],vals[1]=vals[1],vals[0]
        z=evaluate_fixed_files([("test.csv",self.csv(vals))],self.setup_worlds())[0]
        self.assertEqual(z["Status"],"Not scored")
    def test_unstacked_flag(self):
        worlds=self.setup_worlds();worlds["roster_rows"][3]["TeamAbbrev"]="NYG"
        z=evaluate_fixed_files([("test.csv",self.csv())],worlds)[0]
        self.assertEqual(z["Status"],"Scored — review flags")
        self.assertIn("No direct QB",z["Flags"])
