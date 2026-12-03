"""Salary-aware audit using archived DK CSVs, immutable prior forecast artifacts.

Only observed, matched player performances are graded. No postgame outcome
enters selection; never fill missing forecasts with actual scores. Archive
files are external research evidence, not redistributed by this program.
"""
from __future__ import annotations
import argparse, hashlib, io, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from scripts.audit_nfl_player_selection import load,selection_groups,summarize,paired_week_ci,ACT,HIST,MEAN,P90

ARCHIVE="https://raw.githubusercontent.com/Biscuits4Lunch/DKNFLData/c11d27a949a1bb5c92ba7381f9d4cc480d2242fa/"
RECENT="https://raw.githubusercontent.com/alexbfit/gridiron-sim/cfe16bb27e5e34d7bb4681cf6759ea1eb34a9200/"
SOURCES={}
for w in (4,5,6,7,8,9,10,12):
    SOURCES[(2022,w)]=ARCHIVE+f"2022/DKSalaries-week{w}.csv"
for w in (4,5,7,8,9,10,11,12,13,15,17,18):
    SOURCES[(2023,w)]=ARCHIVE+f"2023/WEEK{w}/DKSalaries-Week{w}.csv"
SOURCES[(2023,16)]=ARCHIVE+"2023/WEEK16/DKSalaries-Week16_12-24.csv"
for w in (4,5,6,7,8,9,10,11,12,13,14,15,16,17):
    suffix="_sunday" if w in (4,7,12,15) else ""
    prefix="week" if w==12 else "Week"
    SOURCES[(2024,w)]=ARCHIVE+f"2024/WEEK{w}/DKSalaries-{prefix}{w}{suffix}.csv"
SOURCES[(2026,4)]=RECENT+"data/slates/DKSalaries_2026_wk04_main.csv"
CONTEST=RECENT+"data/contests/DK-2026-04-main_firstdown_196151356.csv"
SKILL={"QB","RB","WR","TE"}
def norm(s):
    return re.sub(r"[^a-z0-9]","",str(s).lower())
def team(s):
    v=str(s).strip().upper()
    return {"JAC":"JAX","WSH":"WAS","OAK":"LV","SD":"LAC","STL":"LAR","LA":"LAR"}.get(v,v)
def game(s):
    parts=str(s).upper().split("@")
    if len(parts)!=2: raise ValueError("Invalid matchup")
    return "@".join(team(x) for x in parts)
def fetch(url):
    r=requests.get(url,timeout=(15,90));r.raise_for_status()
    b=r.content
    return pd.read_csv(io.BytesIO(b),low_memory=False),hashlib.sha256(b).hexdigest()

def parse_salary(f,year,week,*,min_games=5):
    required={"Position","Name","ID","Salary","Game Info","TeamAbbrev","Roster Position"}
    if not required.issubset(f): raise ValueError("Missing original DK salary columns")
    f=f.copy()
    f["position"]=f.Position.astype(str).str.upper()
    if not f.position.isin(SKILL|{"DST"}).all() or f["Roster Position"].astype(str).str.contains("CPT|CAPTAIN",case=False).any():
        raise ValueError("Not a Classic pool")
    f["salary"]=pd.to_numeric(f.Salary,errors="coerce")
    if f.salary.isna().any() or not f.salary.between(1000,15000).all() or (f.salary%100!=0).any():
        raise ValueError("Invalid salary")
    if f.ID.isna().any() or f.ID.duplicated().any(): raise ValueError("Duplicate or absent DK IDs")
    info=f["Game Info"].astype(str).str.extract(r"^([A-Z]+@[A-Z]+) (\d{1,2}/\d{1,2}/\d{4}) (\d{1,2}:\d{2}[AP]M) ET$")
    if info.isna().any().any(): raise ValueError("Unverified kickoff metadata")
    dates=pd.to_datetime(info[1],format="%m/%d/%Y")
    times=pd.to_datetime(info[2],format="%I:%M%p")
    # Restrict to one archived Sunday afternoon pool; no claim that every
    # such export is the official widest main slate.
    if dates.nunique()!=1 or dates.iloc[0].weekday()!=6 or not (times.dt.hour*60+times.dt.minute).between(13*60,16*60+30).all():
        raise ValueError("Not a single Sunday afternoon pool")
    if dates.iloc[0].year not in (year,year+1): raise ValueError("Wrong season date")
    f["game"]=info[0].map(game);f["team"]=f.TeamAbbrev.map(team)
    if not all(t in g.split("@") for t,g in zip(f.team,f.game)) or f.game.nunique()<min_games:
        raise ValueError("Incomplete or invalid Sunday game pool")
    f["name_key"]=f.Name.map(norm)
    if f[["game","team","position","name_key"]].duplicated().any():
        raise ValueError("Ambiguous salary player identity")
    f["season"]=year;f["week"]=week
    return f,dates.iloc[0].strftime("%Y-%m-%d")

JOIN=["season","week","game","team","position","name_key"]
def normalize_scores(f):
    f=f.copy();f["game"]=f.game.map(game);f["team"]=f.team.map(team);f["name_key"]=f.player.map(norm)
    if f.duplicated(JOIN).any(): raise ValueError("Ambiguous forecast player identity")
    return f

def join_slate(salary,f):
    f=normalize_scores(f)
    f=f[(f.season==salary.season.iloc[0])&(f.week==salary.week.iloc[0])&f.game.isin(salary.game)]
    skill=salary[salary.position.isin(SKILL)].copy()
    matches=f.merge(skill[JOIN+["salary","ID"]],on=JOIN,how="inner",validate="one_to_one")
    # Coverage of the matched source forecast set vs full salary pool is
    # reported separately: many listed players never receive any usage.
    return matches,{"salary_players":len(salary),"salary_offense":len(skill),
        "eligible_matched_source_players":len(f),"matched":len(matches),
        "forecast_match_pct":100*len(matches)/len(f) if len(f) else 0.,
        "full_salary_offense_match_pct":100*len(matches)/len(skill) if len(skill) else 0.}

def audit(frames):
    manifests=[];parts={k:[] for k in frames}; errors=[]
    for (y,w),url in SOURCES.items():
        try:
            raw,digest=fetch(url); salary,date=parse_salary(raw,y,w)
            # Require all archive games to exist in the historical replay
            # universe; a postponed/skipped game prevents complete matching.
            known=normalize_scores(frames["neutral"])
            known=known[(known.season==y)&(known.week==w)]
            if not set(salary.game).issubset(set(known.game)): raise ValueError("Archive game set not supported by replay")
            matches,cov=join_slate(salary,frames["neutral"])
            if cov["forecast_match_pct"]<90 or len(matches)<40: raise ValueError(f"Insufficient matched forecast coverage: {cov}")
            for arm,f in frames.items():
                j,c=join_slate(salary,f)
                if c!=cov: raise ValueError("Model join cohort differs")
                parts[arm].append(j)
            manifests.append({"year":y,"week":w,"date":date,"url":url,"sha256":digest,
                "games":sorted(salary.game.unique().tolist()),**cov})
        except (ValueError,requests.RequestException) as exc:
            errors.append({"year":y,"week":w,"url":url,"reason":str(exc)})
    if not manifests: raise ValueError(f"No eligible archive slates: {errors}")
    joined={a:pd.concat(p,ignore_index=True) for a,p in parts.items()}
    rows=[]
    for arm,f in joined.items():
        # Points per $1000 is a simple value proxy, NOT the lineup objective.
        q=f.copy()
        for col in (ACT,HIST,MEAN,P90): q[col]=q[col]*1000/q.salary
        if arm=="neutral": rows+=selection_groups(q,"history_value",HIST)
        rows+=selection_groups(q,arm+"_mean_value",MEAN)
        rows+=selection_groups(q,arm+"_p90_value",P90)
    detail=pd.DataFrame(rows); summary={}
    for period,years in (("development",(2022,2023)),("reference",(2024,)),("confirmation",(2026,))):
        d=detail[detail.season.isin(years)]
        if d.empty: continue
        result={}
        for model,g in d.groupby("model"):
            s=summarize(g)
            # Existing shared helper calls these DK points; here units are
            # explicitly points per $1000, not raw points.
            s["selected_actual_points_per_1000"]=s.pop("selected_actual_dk")
            s["selected_actual_value_above_history"]=s.pop("selected_actual_above_history")
            s["top_value_regret"]=s.pop("top_quartile_regret")
            if model!="history_value":
                s["hit_diff_vs_history_pp"]=paired_week_ci(g,d[d.model=="history_value"],"precision")
            result[model]=s
        summary[period]=result
    return joined,manifests,errors,summary,detail

def contest_check(joined):
    # Real contest results for one archived main slate. Do not use these to
    # train, select, infer salary, or substitute missing projections.
    c,digest=fetch(CONTEST)
    need={"Rank","Points","Lineup","Player","Roster Position","FPTS"}
    if not need.issubset(c): raise ValueError("Unexpected contest schema")
    entries=c.dropna(subset=["Rank","Points","Lineup"]).copy()
    scores=pd.to_numeric(entries.Points,errors="raise")
    if entries.empty or "EntryId" not in entries or entries.EntryId.duplicated().any(): raise ValueError("Invalid contest entries")
    player=c.dropna(subset=["Player","Roster Position","FPTS"]).copy()
    player["name_key"]=player.Player.map(norm);player["position"]=player["Roster Position"].astype(str).str.upper()
    player["official_points"]=pd.to_numeric(player.FPTS,errors="raise")
    player=player[player.position.isin(SKILL)]
    # Contest files identify by player name and position; reject ambiguous keys.
    if player.groupby(["name_key","position"]).official_points.nunique().gt(1).any():
        raise ValueError("Conflicting contest player points")
    player=player.drop_duplicates(["name_key","position"])
    f=joined["neutral"];f=f[(f.season==2026)&(f.week==4)].copy()
    if f.empty: raise ValueError("No eligible salary-matched 2026 week 4")
    if f.duplicated(["name_key","position"]).any(): raise ValueError("Ambiguous contest identity")
    m=f.merge(player[["name_key","position","official_points"]],on=["name_key","position"],validate="one_to_one")
    if m.empty: raise ValueError("No contest-score matches")
    delta=m.official_points-m[ACT]
    return {"source":CONTEST,"sha256":digest,"entries":len(entries),"winner_points":float(scores.max()),
        "median_entry_points":float(scores.median()),"score_reconciliation_players":len(m),
        "salary_forecast_players":len(f),"partial_score_within_0_01_pct":100*float(delta.abs().le(.01).mean()),
        "mean_official_minus_partial":float(delta.mean()),"max_absolute_score_difference":float(delta.abs().max()),
        "cash_threshold":None,"payouts_available":False}

def main():
    p=argparse.ArgumentParser();p.add_argument("--artifact-dir",required=True);p.add_argument("--out-dir",required=True);a=p.parse_args()
    frames,provenance=load(a.artifact_dir)
    joined,manifest,errors,summary,detail=audit(frames)
    try: contest=contest_check(joined)
    except (ValueError,requests.RequestException) as exc: contest={"status":"unverified","reason":str(exc)}
    report={"accepted":manifest,"excluded":errors,"value_summary":summary,"contest_pilot":contest,
        "production_gate":"LOCKED","limitations":["Only matched historical appearances. Archived pools are not independently verified complete main slates.",
        "No salaries for 2021 or 2025 in pilot. One 2026 confirmation week is insufficient for generalization.",
        "Points per $1000 is not lineup performance. Partial offensive points do not include all DK scoring.",
        "No historical inactives/ownership reconstruction, DST forecasts, full lineup or ROI test.",
        "External archives are pinned and hashed; their accuracy and reuse rights are not guaranteed."]}
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    (out/"salary_report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    detail.to_csv(out/"value_groups.csv",index=False)
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)
if __name__=="__main__": main()
