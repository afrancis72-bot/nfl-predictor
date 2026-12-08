"""Stage raw data for an independent local starter replay.
Only select columns; no labels, prediction, training or changes to engines.
Retain postseason for exact reproduction; season_type permits REG-only comparison.
"""
from pathlib import Path
import hashlib,json
import pandas as pd
import pregame_data as P

data=Path("starter_replay_inputs");data.mkdir(exist_ok=True)
P.fetch(P.GAMES,data/"games.csv",tries=2)
cols=["game_id","season","week","season_type","play_id","posteam","defteam","play_type","pass_attempt","sack","qb_scramble","rush_attempt","complete_pass","interception","passing_yards","rushing_yards","pass_touchdown","rush_touchdown","two_point_attempt","passer_player_id","receiver_player_id","rusher_player_id","air_yards","yardline_100","qb_hit","home_team"]
manifest=[]
for y in P.SEASONS:
    p=pd.read_parquet(f"{P.NFLVERSE}/pbp/play_by_play_{y}.parquet",columns=cols)
    p.to_csv(data/f"play_by_play_{y}.csv.gz",index=False,compression="gzip")
    # Full source rosters and snap counts; required by Stitch's unchanged code.
    for tag,base in (("weekly_rosters","roster_weekly"),("snap_counts","snap_counts")):
        name=f"{base}_{y}.csv"
        P.fetch(f"{P.NFLVERSE}/{tag}/{name}",data/name,tries=2)
    print("STAGED",y,len(p),p.season_type.value_counts().to_dict(),flush=True)
for f in sorted(data.iterdir()):
    manifest.append(dict(file=f.name,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
(data/"manifest.json").write_text(json.dumps(manifest,indent=2))
print("SOURCE_FILES",len(manifest),"BYTES",sum(r["bytes"] for r in manifest),flush=True)
