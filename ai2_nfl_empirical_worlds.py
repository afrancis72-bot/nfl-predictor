"""Research-only empirical paired football-game residuals.

Learn joint play/dropback and passing/rushing TD variability from completed
two-team games. Each residual is relative to an earlier-game-only team
estimate; center residuals across both sides, then sample an entire pair.
No target-week outcomes, fantasy-score offsets, or simulated drive claims.
"""
from collections import defaultdict,deque
import numpy as np
import pandas as pd
from ai2_nfl_matchups import canonical_team
from ai2_nfl_team_environment import measured_team_games

SOURCE="nflverse prior completed paired team-game residuals"
FIELDS=("plays","dropbacks","passing_tds","rushing_tds")
MODES=("off","volume","scoring","both")

def pregame_world_profile(history,schedules,season,week):
    year,wk=int(season),int(week)
    games=measured_team_games(history,year,wk)
    games=games[games.season.ge(year-1)].copy()
    games["dropbacks"]=games.passes+games.sacks
    games=games.dropna(subset=list(FIELDS))
    games=games[(games.passing_tds>=0)&(games.rushing_tds>=0)&
                (games.passing_tds<=games.passes)&
                (games.rushing_tds<=games.plays-games.dropbacks)&
                (games.passing_tds+games.rushing_tds<=8)]
    if games.duplicated(["season","week","team"]).any():
        raise ValueError("Duplicate observed team-game")
    required={"season","week","home_team","away_team","game_type","game_id","home_score","away_score"}
    if not required.issubset(schedules.columns):
        raise ValueError("Missing paired world schedule fields")
    s=schedules[(schedules.season.ge(year-1))&
                ((schedules.season.lt(year))|((schedules.season.eq(year))&schedules.week.lt(wk)))&
                schedules.game_type.eq("REG")&schedules.home_score.notna()&schedules.away_score.notna()].copy()
    if s.game_id.duplicated().any(): raise ValueError("Duplicate paired world games")
    lookup={(int(r.season),int(r.week),r.team):np.array([getattr(r,f) for f in FIELDS],float)
            for r in games.itertuples(index=False)}
    previous=defaultdict(lambda:deque(maxlen=6))
    pairs=[]; count=0; league=np.zeros(len(FIELDS))
    # Freeze every team's prior BEFORE processing any game in that week.
    for (sy,sw),frame in s.groupby(["season","week"],sort=True):
        updates=[]
        for row in frame.itertuples(index=False):
            teams=[canonical_team(row.away_team),canonical_team(row.home_team)]
            obs=[lookup.get((int(sy),int(sw),t)) for t in teams]
            if any(v is None for v in obs): continue
            if count>=48 and all(len(previous[t])>=3 for t in teams):
                expected=[]
                for t in teams:
                    h=np.asarray(previous[t]); w=.85**np.arange(len(h)-1,-1,-1)
                    reliability=len(h)/(len(h)+4.)
                    expected.append((1-reliability)*league/count+reliability*np.average(h,axis=0,weights=w))
                pairs.append({"season":int(sy),"week":int(sw),"game":str(row.game_id),
                              "residuals":(np.asarray(obs)-np.asarray(expected)).tolist()})
            updates.extend(zip(teams,obs))
        for t,v in updates:
            previous[t].append(v); league+=v; count+=1
    if len(pairs)<80: raise ValueError("Insufficient verified paired football games")
    return {"source":SOURCE,"season":year,"week":wk,"fields":list(FIELDS),"pairs":pairs}

def sample_world_residuals(profile,season,week,n_sims,rng):
    if not isinstance(profile,dict) or profile.get("source")!=SOURCE or (
        profile.get("season"),profile.get("week"))!=(int(season),int(week)):
        raise ValueError("Unverified or wrong-week game world profile")
    if profile.get("fields")!=list(FIELDS):
        raise ValueError("Wrong paired world stat schema")
    pairs=profile["pairs"]
    if len(pairs)<80 or len({r["game"] for r in pairs})!=len(pairs):
        raise ValueError("Insufficient or duplicate paired games")
    if any((int(r["season"]),int(r["week"])) >= (int(season),int(week)) for r in pairs):
        raise ValueError("Target/future game in world evidence")
    values=np.asarray([r["residuals"] for r in pairs],float)
    if values.shape!=(len(pairs),2,len(FIELDS)) or not np.isfinite(values).all():
        raise ValueError("Invalid paired football residuals")
    # Team identity is not reused across unrelated historical matchups.
    # Random orientation preserves the real within-game dependency while
    # avoiding a second, accidental home/away adjustment.
    values=values-values.mean(axis=(0,1))
    chosen=rng.integers(0,len(values),size=n_sims)
    flip=rng.integers(0,2,size=n_sims)
    return np.stack([values[chosen,flip],values[chosen,1-flip]],axis=1)

def bounded_count(rng,residual,mean,upper,lower=0):
    """Monotone integer count transport, matching the requested mean in expectation.

    Adjust count location only to compensate for truncation, never inflate a
    fantasy-score quantile. The actual sampled scenarios remain integer and
    within each world's physical capacity. Report attainable vs requested
    means in the calling ledger when capacity makes them differ.
    """
    r=np.asarray(residual,float)
    hi=np.broadcast_to(np.asarray(upper,int),r.shape)
    lo=np.broadcast_to(np.asarray(lower,int),r.shape)
    if not np.isfinite(r).all() or not np.isfinite(mean) or (lo>hi).any():
        raise ValueError("Invalid empirical count budget")
    target=float(np.clip(mean,lo.mean(),hi.mean()))
    left=float(np.min(lo-r))-1.; right=float(np.max(hi-r))+1.
    for _ in range(40):
        middle=(left+right)/2.
        if np.clip(r+middle,lo,hi).mean()<target: left=middle
        else: right=middle
    x=np.clip(r+(left+right)/2.,lo,hi)
    return np.minimum(hi,np.floor(x).astype(int)+(rng.random(len(r))<x-np.floor(x))).astype(np.int32)


def audit_game_world(away,home,season,week,observations,stat_draws,model):
    """Grade only observed box-score events AFTER a game's simulation."""
    from ai2_nfl_pbp_drives import engine_team
    rows=[]
    for team in (away,home):
        label=engine_team(team)
        g=observations[observations.recent_team.map(canonical_team).eq(team)]
        q=g[g.position.astype(str).str.upper().eq("QB")]
        def total(frame,field):
            v=pd.to_numeric(frame[field],errors="coerce")
            return float(v.sum()) if len(v) and v.notna().any() else None
        attempts=total(q,"attempts"); sacks=total(q,"sacks_suffered"); carries=total(g,"carries")
        ptd=total(q,"passing_tds"); rtd=total(g,"rushing_tds")
        p=stat_draws[f"__TEAM_PLAYS__|{label}"]; s=stat_draws[f"__TEAM_SCORING__|{label}"]
        for stat,actual,draws in (
            ("plays",attempts+sacks+carries if None not in (attempts,sacks,carries) else None,p["simulated_plays"]),
            ("dropbacks",attempts+sacks if None not in (attempts,sacks) else None,p["simulated_dropbacks"]),
            ("pass_attempts",attempts,p["simulated_pass_attempts"]),
            ("rush_attempts",carries,p["simulated_rushes"]),
            ("passing_tds",ptd,s["simulated_pass_tds"]),
            ("rushing_tds",rtd,s["simulated_rush_tds"]),
            ("offensive_tds",ptd+rtd if None not in (ptd,rtd) else None,s["simulated_offensive_tds"])):
            a=np.asarray(draws,float)
            if a.ndim!=1 or not np.isfinite(a).all(): raise ValueError("Invalid team event draws")
            rows.append(dict(season=int(season),week=int(week),game=f"{away}@{home}",
                team=team,model=model,stat=stat,actual=actual,predicted_mean=float(a.mean()),
                predicted_sd=float(a.std()),predicted_p10=float(np.percentile(a,10)),
                predicted_p90=float(np.percentile(a,90))))
    return rows
