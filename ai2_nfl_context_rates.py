"""Pregame contextual rate experiment; never certifies lineup entry.

Apply bounded within-player venue and season/recent blending to observed
football rates, not fantasy points. Missing schedule evidence is neutral.
Weather uses observed outdoor wind only; no inference from temperature/rain.
"""
import numpy as np
import pandas as pd
from props_data import included_history, COUNT_COLS
from ai2_nfl_matchups import canonical_team

def _key(name, team, pos):
    from ai2_nfl_auto_baselines import _norm_name
    return _norm_name(name), canonical_team(team), str(pos).upper()

def schedule_context(schedule):
    needed={"season","week","home_team","away_team"}
    if not needed.issubset(schedule.columns):
        raise ValueError("Schedule context fields missing")
    result={}
    for r in schedule.to_dict("records"):
        if str(r.get("game_type","REG")).upper()!="REG":
            continue
        if pd.isna(r["season"]) or pd.isna(r["week"]):
            continue
        neutral=str(r.get("location","")).lower()=="neutral"
        roof=str(r.get("roof","")).lower()
        try: wind=float(r.get("wind",np.nan))
        except (ValueError,TypeError): wind=np.nan
        severe=bool(roof in {"outdoors","open"} and np.isfinite(wind) and wind>=20)
        for side,field in (("home","home_team"),("away","away_team")):
            k=(int(r["season"]),int(r["week"]),canonical_team(r[field]))
            v=("neutral" if neutral else side,severe)
            if k in result: raise ValueError("Duplicate schedule team/week")
            result[k]=v
    return result

def contextual_rates(rates, history, schedule, salary_rows, season, week,
                     *, season_weight=.35, venue_prior=8., cap=.15):
    """Return copy of rates and per-stat evidence rows; strict pregame cutoff.

    Small-sample venue estimates shrink toward neutral; weather downweights
    severe historical wind only for passing/receiving efficiency measures,
    not rushing, workload, or touchdowns. No data means no adjustment.
    """
    if not 0<=season_weight<=1 or venue_prior<=0 or not 0<=cap<=.25:
        raise ValueError("Invalid contextual coefficients")
    lookup=schedule_context(schedule)
    h=included_history(history,season,week)
    h=h[h.season.eq(int(season))].copy()
    h["_key"]=[_key(r.player_name,r.recent_team,r.position) for r in h.itertuples()]
    h["_venue"],h["_severe"]=zip(*[lookup.get((int(r.season),int(r.week),canonical_team(r.recent_team)),("unknown",False)) for r in h.itertuples()]) if len(h) else ([],[])
    groups={k:g.sort_values("week") for k,g in h.groupby("_key",sort=False)}
    targets={}
    for r in salary_rows:
        k=_key(r.get("Name",""),r.get("TeamAbbrev",""),r.get("Position",""))
        game=str(r.get("Game Info","")).split()
        if not game or "@" not in game[0]: continue
        a,b=map(canonical_team,game[0].split("@",1))
        venue="away" if k[1]==a else "home" if k[1]==b else "unknown"
        # Require agreement between independent schedule and DK game.
        target=lookup.get((int(season),int(week),k[1]),("unknown",False))[0]
        targets[k]=venue if venue==target else "unknown"
    out=rates.copy()
    ledger=[]
    for i,r in rates.iterrows():
        k=_key(r["player"],r["team"],r["position"])
        g=groups.get(k)
        venue=targets.get(k,"unknown")
        if g is None or venue=="unknown": continue
        # Ignore ambiguous identities instead of joining unrelated players.
        if "player_id" in g and g.player_id.dropna().nunique()>1: continue
        if g.week.duplicated().any(): continue
        if k[2]=="QB":
            g=g[(g.attempts.fillna(0)>=15)|(g.carries.fillna(0)>=8)]
        if len(g)<4: continue
        for dest,raw in COUNT_COLS.items():
            if dest not in out or raw not in g: continue
            baseline=float(pd.to_numeric(r[dest],errors="coerce"))
            if not np.isfinite(baseline) or baseline<0: continue
            z=g[g[raw].notna()]
            if len(z)<4: continue
            values=z[raw].to_numpy(float)
            if (values<0).any(): continue
            weights=np.ones(len(z))
            if dest in {"pass_yards_pg","completions_pg","receiving_yards_pg","receptions_pg"}:
                weights=np.where(z["_severe"].to_numpy(bool),.5,1.)
            season_mean=float(np.average(values,weights=weights))
            # Keep recent baseline dominant and limit any combined movement.
            blended=(1-season_weight)*baseline+season_weight*season_mean
            same=z[z["_venue"].eq(venue)]
            n=len(same)
            venue_mean=float(same[raw].mean()) if n else np.nan
            factor=1.
            if n>=3 and season_mean>0:
                factor=float(np.clip(1+n/(n+venue_prior)*(venue_mean/season_mean-1),1-cap,1+cap))
            adjusted=float(np.clip(blended*factor,baseline*(1-cap),baseline*(1+cap))) if baseline>0 else baseline
            out.at[i,dest]=adjusted
            ledger.append(dict(player=r["player"],team=r["team"],position=k[2],stat=dest,
                target_venue=venue,season_games=len(z),venue_games=n,
                severe_wind_games=int(z["_severe"].sum()),raw_rate=baseline,
                season_rate=season_mean,venue_rate=venue_mean if n else None,
                venue_factor=factor,adjusted_rate=adjusted,source="nflverse pregame player and schedule context"))
    # Physical rate consistency. Make this explicit in the exported audit.
    if {"completions_pg","pass_attempts_pg"}.issubset(out):
        out["completions_pg"]=np.minimum(out["completions_pg"],out["pass_attempts_pg"])
    if {"receptions_pg","targets_pg"}.issubset(out):
        out["receptions_pg"]=np.minimum(out["receptions_pg"],out["targets_pg"])
    return out,ledger
