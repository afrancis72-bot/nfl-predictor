"""Read-only trace of 2024 receiving TD discrepancies. No model scoring."""
import pandas as pd
import json
from pathlib import Path
out=Path("td_trace");out.mkdir(exist_ok=True)
ids={"2024_03_DET_ARI":"DET","2024_04_SEA_DET":"DET","2024_08_TEN_DET":"DET","2024_09_DEN_BAL":"DEN","2024_13_SF_BUF":"BUF","2024_15_WAS_NO":"NO","2024_17_DET_SF":"DET"}
url="https://github.com/nflverse/nflverse-data/releases/download"
p=pd.read_parquet(f"{url}/pbp/play_by_play_2024.parquet")
w=pd.read_csv(f"{url}/stats_player/stats_player_week_2024.csv")
r=pd.read_csv(f"{url}/weekly_rosters/roster_weekly_2024.csv")
wanted=["game_id","posteam","play_id","desc","play_type","pass_attempt","complete_pass","pass_touchdown","rush_touchdown","touchdown","td_player_id","td_player_name","receiver_player_id","receiver_player_name","passer_player_id","passer_player_name","lateral_reception","lateral_receiver_player_id","lateral_receiver_player_name","lateral_receiving_yards","rusher_player_id","rusher_player_name","two_point_attempt","passing_yards"]
cols=[c for c in wanted if c in p]
d=p[p.game_id.isin(ids)&p.apply(lambda x:ids.get(x.game_id)==x.posteam,axis=1)&(p.pass_touchdown.fillna(0).eq(1)|p.lateral_reception.fillna(0).eq(1))][cols]
d.to_csv(out/"plays.csv",index=False)
for row in d.fillna("").to_dict("records"):
    print("TD_PLAY",json.dumps(row,default=str),flush=True)
# No invented exclusions. Show same player identifiers with roster and weekly names.
for gid,t in ids.items():
    week=int(gid.split("_")[1])
    rr=r[(r.week==week)&(r.team==t)]
    q=rr[rr.position.eq("QB")].gsis_id.tolist()
    print("QB_ROSTER",gid,t,json.dumps(q),flush=True)
print("DIAGNOSTIC_ONLY_NO_ENGINE_CHANGES",flush=True)
