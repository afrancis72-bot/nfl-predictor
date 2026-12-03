"""Measure incremental stadium/weather information, not a DK points boost.
Train 2021-23, report 2024-26 separately. Actual historical roof/wind is an
oracle condition, not proof it was known before kickoff. No live scoring change.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from props_data import fetch_weekly,clean_weekly
from props_matchup import SCHEDULE_URL
from scripts.backtest_nfl_player_dk_means import GAMES_SOURCE
from scripts.backtest_nfl_multiyear import download_reader
from ai2_nfl_matchups import canonical_team

METRICS=("attempts","completion_rate","yards_per_attempt","td_rate")
RAW=("attempts","completions","passing_yards","passing_tds")
CATS=("indoor","wind10_19","wind20_plus","outdoor_unknown_wind")
def condition(roof,wind):
    roof=str(roof).strip().lower()
    if roof in ("dome","closed"): return "indoor"
    if roof not in ("outdoors","open"): return "unknown_roof"
    try: wind=float(wind)
    except (TypeError,ValueError): wind=float("nan")
    if not np.isfinite(wind) or wind<0: return "outdoor_unknown_wind"
    if wind>=20: return "wind20_plus"
    if wind>=10: return "wind10_19"
    return "calm_outdoor"

def totals_to_metrics(z):
    z=np.asarray(z,float)
    return np.array([z[0],z[1]/z[0],z[2]/z[0],z[3]/z[0]])

def observations(history,schedule):
    h=clean_weekly(history)
    h=h[h.position.astype(str).str.upper().eq("QB")].copy()
    h["team"]=h.recent_team.map(canonical_team)
    for k in RAW:h[k]=pd.to_numeric(h[k],errors="coerce")
    totals=h.groupby(["season","week","team"])[list(RAW)].sum(min_count=1)
    s=schedule[schedule.game_type.astype(str).str.upper().eq("REG") & schedule.home_score.notna() & schedule.away_score.notna()].copy()
    s=s[((s.season>=2020)&(s.season<=2025))|((s.season==2026)&(s.week<=12))]
    if s.game_id.duplicated().any():raise ValueError("Duplicate schedule game")
    rows=[];missing=[]
    for g in s.itertuples():
        home,away=map(canonical_team,(g.home_team,g.away_team))
        for team,opp,is_home in ((home,away,1),(away,home,0)):
            k=(g.season,g.week,team)
            if k not in totals.index:
                missing.append(str(g.game_id)+":"+team);continue
            z=totals.loc[k].to_numpy(float)
            if not np.isfinite(z).all() or not 10<=z[0]<=65 or not 0<=z[1]<=z[0] or not 0<=z[3]<=z[1]:
                missing.append(str(g.game_id)+":"+team);continue
            rows.append(dict(season=int(g.season),week=int(g.week),game=str(g.game_id),team=team,opp=opp,
                home=is_home if str(getattr(g,"location","")).lower()!="neutral" else 0,
                condition=condition(getattr(g,"roof",None),getattr(g,"wind",None)),raw=z,actual=totals_to_metrics(z)))
    return rows,missing

def features(rows):
    own=defaultdict(list);against=defaultdict(list);result=[]
    groups=defaultdict(list)
    for z in rows:groups[z["season"],z["week"]].append(z)
    def prior(vals):
        a=np.asarray(vals[-8:],float)
        # Average attempts per game, remaining stats per attempt.
        return totals_to_metrics(a.mean(0))
    for (yr,wk),batch in sorted(groups.items()):
        for z in batch:
            a,b=own[z["team"]],against[z["opp"]]
            if yr>=2021 and len(a)>=4 and len(b)>=4 and z["condition"]!="unknown_roof":
                base=np.r_[1.,z["home"],prior(a),prior(b)]
                result.append(dict(z,base=base,weather=np.array([float(z["condition"]==k) for k in CATS])))
        # No same-week outcomes can influence any feature for that week.
        for z in batch:
            own[z["team"]].append(z["raw"]);against[z["opp"]].append(z["raw"])
    return result

def fit(rows,weather):
    x=np.asarray([np.r_[z["base"],z["weather"]] if weather else z["base"] for z in rows])
    y=np.asarray([z["actual"] for z in rows])
    w=np.asarray([z["raw"][0] for z in rows])
    # Same fixed ridge for both arms; standardize predictors on training only.
    center=x.mean(0);scale=x.std(0);center[0]=0;scale[0]=1;scale[scale<1e-9]=1
    a=(x-center)/scale
    betas=[]
    for j in range(y.shape[1]):
        weights=np.ones(len(w)) if j==0 else w/w.mean()
        pen=np.eye(a.shape[1]);pen[0,0]=0
        betas.append(np.linalg.solve(a.T@(a*weights[:,None])+pen,a.T@(y[:,j]*weights)))
    return center,scale,np.asarray(betas).T

def predict(rows,model,weather):
    center,scale,beta=model
    x=np.asarray([np.r_[z["base"],z["weather"]] if weather else z["base"] for z in rows])
    return ((x-center)/scale)@beta

def measure(rows):
    train=[z for z in rows if 2021<=z["season"]<=2023]
    if len(train)<1000:raise ValueError("Insufficient training coverage")
    base=fit(train,False);weather=fit(train,True)
    output={}
    for yr in (2024,2025,2026):
        cohort=[z for z in rows if z["season"]==yr]
        if not cohort:raise ValueError(f"Missing {yr}")
        a=np.asarray([z["actual"] for z in cohort]);p=predict(cohort,base,False);q=predict(cohort,weather,True)
        weights=np.asarray([z["raw"][0] for z in cohort])
        report={}
        for j,k in enumerate(METRICS):
            w=np.ones(len(a)) if j==0 else weights
            e=float(np.average(abs(a[:,j]-p[:,j]),weights=w));f=float(np.average(abs(a[:,j]-q[:,j]),weights=w))
            report[k]={"neutral_mae":e,"weather_mae":f,"improvement_pct":100*(e-f)/e}
        by_condition={}
        for cat in ("calm_outdoor",)+CATS:
            mask=np.array([z["condition"]==cat for z in cohort])
            if not mask.any():continue
            by_condition[cat]={"team_games":int(mask.sum()),"actual":dict(zip(METRICS,a[mask].mean(0).tolist())),
                "neutral_bias":dict(zip(METRICS,(p[mask]-a[mask]).mean(0).tolist())),
                "weather_bias":dict(zip(METRICS,(q[mask]-a[mask]).mean(0).tolist()))}
        output[str(yr)]={"team_games":len(cohort),"metrics":report,"conditions":by_condition}
    effect=weather[2][-len(CATS):,:]/weather[1][-len(CATS):,None]
    return {"training_team_games":len(train),"effects_vs_calm_outdoor":{cat:dict(zip(METRICS,vec.tolist())) for cat,vec in zip(CATS,effect)},
            "holdout":output,"live_enabled":False}

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args()
    manifest={};reader=download_reader(manifest)
    for url in dict.fromkeys((GAMES_SOURCE,SCHEDULE_URL)):
        s=reader(url)
        if {"roof","wind","season","week","game_type","home_score","away_score","game_id","home_team","away_team"}.issubset(s):break
    else:raise ValueError("Roof and wind data unavailable")
    h=fetch_weekly(list(range(2020,2027)),reader=reader)
    rows,missing=observations(h,s);f=features(rows)
    report=measure(f);report.update(missing_box_score_team_games=missing,source_manifest=manifest,
      caveat="Historical observed roof and wind, not an archived pregame forecast; no causal or player-specific effect claimed.")
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/"stadium.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in report.items() if k!="source_manifest"},indent=2,allow_nan=False))
if __name__=="__main__":main()
