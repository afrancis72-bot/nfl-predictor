"""Read-only provenance inventory. Never infer starter/active status from outcomes.
This script deliberately does NOT authorize a historical defense backtest.
A timestamped, complete pregame starter/active snapshot must be independently verified first.
"""
import json
from pathlib import Path
import requests
import pandas as pd

BASE="https://github.com/nflverse/nflverse-data/releases/download"
SOURCES={
    "weekly_rosters":("rosters_weekly","roster_weekly_{year}.parquet"),
    "depth_charts":("depth_charts","depth_charts_{year}.parquet"),
    "injuries":("injuries","injuries_{year}.parquet"),
}
out=Path("defense_data_audit");out.mkdir(exist_ok=True)
report={"gate":"BLOCKED_PENDING_VERIFIED_PREGAME_SNAPSHOTS","sources":[]}
for year in range(2021,2027):
    for name,(tag,pattern) in SOURCES.items():
        url=f"{BASE}/{tag}/{pattern.format(year=year)}"
        row={"season":year,"source":name,"url":url}
        try:
            df=pd.read_parquet(url)
            row["rows"]=len(df);row["columns"]=list(df.columns)
            for col in df.columns:
                if any(k in col.lower() for k in ("timestamp","date","time","status","depth","position")):
                    val=df[col].dropna()
                    row[col]={"non_null":int(len(val)),"examples":[str(x) for x in val.drop_duplicates().head(8)]}
            row["available"]=True
        except Exception as e:
            row["available"]=False;row["error"]=str(e)
        report["sources"].append(row)
        print("SOURCE_AUDIT",json.dumps(row),flush=True)
report["requirements"]=[
    "Complete active-player and starter identities published before each decision cutoff, including 2021-24.",
    "Verify publication timestamp semantics and distinguish announced starters from postgame participation.",
    "List every skipped team-game; compare advanced-loader per-season and per-player statistics to independent weekly box scores.",
    "Exclude environment, script and unverified personnel groups; no proxy starters or active flags.",
    "Run shuffled negative control before effect selection; keep original criteria and stop gates."
]
(out/"provenance.json").write_text(json.dumps(report,indent=2))
print("PREGAME_GATE",report["gate"],flush=True)
