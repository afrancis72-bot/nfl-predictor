"""Source audit: recreate pregame tables from public inputs, no model scoring.
Exact supplied archive remains in chat; compare independent source-derived
tables to supplied digests before allowing any historical inference.
"""
import hashlib
import json
import csv
from pathlib import Path
import pandas as pd
import pregame_data as P
data=Path("DATA");data.mkdir(exist_ok=True)
out=Path("OUT");out.mkdir(exist_ok=True)
P.fetch(P.GAMES,data/"games.csv",tries=2)
games=P.load_games(data)
# Only played games; postseason is excluded later for model comparisons.
played=[g for g in games if g["result"]]
P.write(out/"kickoffs.csv",["game_id","season","week","game_type","home_team","away_team","gameday","gametime"],[{k:g[k] for k in ["game_id","season","week","game_type","home_team","away_team","gameday","gametime"]} for g in played])
# Retrospective actual QB IDs are audit labels ONLY, never a model input.
P.write(out/"retrospective_qb_audit.csv",["game_id","season","week","game_type","home_team","away_team","home_qb_id","away_qb_id"],[{k:g[k] for k in ["game_id","season","week","game_type","home_team","away_team","home_qb_id","away_qb_id"]} for g in played])
for y in P.SEASONS:
    for tag,base in (("depth_charts","depth_charts"),("injuries","injuries"),("weekly_rosters","roster_weekly")):
        name=f"{base}_{y}.csv"
        P.fetch(f"{P.NFLVERSE}/{tag}/{name}",data/name,tries=2)
        print("SOURCE_LOADED",name,flush=True)
inj,dropped=P.build_injuries(data,games)
active,espn=P.build_active(data,games)
depth=P.build_depth(data,games,espn)
T=dict(injuries=inj,active=active,depth=depth,weather=[],starters=P.build_starters(games,depth,active,inj))
P.validate(games,T)
for k,rows in T.items():
    if rows:P.write(out/f"pregame_{k}.csv",list(rows[0]),rows)
expected={"active":"a5fb4b200493ecc6725d751ff6a7b6c6a4be36dbf7a4a7c234bbb3cec5958c6b","depth":"07a163b78b7f71b4f9e844c1f22111077a4c8248630937c1db352d899096906d","injuries":"b88987300acf1d21352618e519e0486d79782311392a7f98e3568d14454e22a3","starters":"7f9993c0dca41e2b99356bf9006a5a0b57d93cf9db1271d4d933dbad35f05515"}
for k,v in expected.items():
    f=out/f"pregame_{k}.csv"
    h=hashlib.sha256(f.read_bytes()).hexdigest()
    print("REBUILT_TABLE",k,len(T[k]),h,"exact_match",h==v,flush=True)
# Include roster names for independently matching the seeded official-source spot checks.
sample=["2025_12_MIN_GB","2021_16_DEN_LV","2021_04_CLE_MIN","2026_07_CLE_TEN","2022_20_DAL_SF","2022_15_LA_GB","2022_12_LAC_ARI","2022_01_BAL_NYJ","2026_06_DAL_GB","2021_15_ATL_SF","2025_17_HOU_LAC","2026_06_WAS_SF","2024_18_JAX_IND","2021_12_TB_IND","2025_05_MIA_CAR","2024_01_MIN_NYG","2021_05_CHI_LV","2021_04_TB_NE","2021_13_SF_SEA","2022_11_TEN_GB"]
ids={(x["season"],x["week"],x["team"],x["gsis_id"]):x for x in active if x["game_id"] in sample}
names=[]
for y in P.SEASONS:
    for a in P.read(data/f"roster_weekly_{y}.csv"):
        key=tuple(a[k] for k in ("season","week","team","gsis_id"))
        if key in ids:names.append(dict(ids[key],name=a.get("full_name") or a.get("player_name") or (a.get("first_name","")+" "+a.get("last_name",""))))
if names:P.write(out/"sample_roster_names.csv",list(names[0]),names)
print("PREGAME_GATE: manual official-source checks and supplied-archive timestamp audit still required",flush=True)
