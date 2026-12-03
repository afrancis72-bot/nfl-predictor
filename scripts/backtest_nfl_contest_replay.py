"""Frozen 2026 research portfolio replay. Two-stage CI:
build sees ONLY archived salaries and pre-week football inputs; grade loads
the real contest only after all candidate rosters have been frozen.
Not a release approval, actual pre-lock snapshot, or profitability estimate.
"""
from __future__ import annotations
import argparse, hashlib, json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from scripts.audit_nfl_historical_salary import SOURCES,CONTEST,RECENT,fetch,parse_salary,norm,team,game
SALARY_SOURCES={3:RECENT+"data/slates/DKSalaries_2026_wk03_main.csv",4:SOURCES[(2026,4)]}
CONTEST_SOURCES={3:RECENT+"data/ownership/DK-2026-03-main_playaction_standings.csv",4:CONTEST}
from scripts.backtest_nfl_player_dk_means import pregame_game_pool
from scripts.backtest_nfl_multiyear import load_sources
from props_data import included_history,make_rates,dk_classic_points,COUNT_COLS
from ai2_nfl_team_environment import predict_team_environment
from ai2_nfl_snap_roles import predict_snap_roles
from ai2_nfl_player_distributions import pregame_player_profiles
from dfs_stats_engine import simulate_stat_driven_dfs
from ai2_nfl_candidate_builder import build_classic_candidates
from ai2_nfl_lineup import check_classic_lineup
from ai2_nfl_portfolio_risk import maximum_player_appearances,MAX_SHARED_PLAYERS
from ai2_nfl_role_evidence import player_opportunity_evidence

YEAR,WEEK,SEED,COUNT,WORLDS=2026,4,42,15,2000
CAP=.28
ARMS=("history","neutral","workload","conversion","both")
BLOCKED={"O","OUT","IR","INACTIVE","D","DOUBTFUL","Q","QUESTIONABLE","PUP","NFI","SUSPENDED"}

def ident(n,t,p): return (norm(n),team(t),str(p).upper())
def num(v):
    try: return float(v) if np.isfinite(float(v)) else 0.
    except (ValueError,TypeError): return 0.

def pregame_pool(salary,rates):
    sal={}
    excluded=[]
    for r in salary.to_dict("records"):
        k=ident(r["Name"],r["team"],r["position"])
        if k in sal: raise ValueError("Ambiguous archived salary identity")
        sal[k]=r
    # Archive status is used as provided; its lock-time provenance is unknown.
    status=lambda r:str(r.get("Status","")).strip().upper()
    blocked={k for k,r in sal.items() if status(r) in BLOCKED}
    out=[{"player":r["Name"],"team":r["team"]} for k,r in sal.items()
         if k in blocked and status(r) not in {"Q","QUESTIONABLE","D","DOUBTFUL"} and r["position"]!="DST"]
    lookup={}
    for r in rates.to_dict("records"):
        k=ident(r["player"],r["team"],r["position"])
        if k in lookup: raise ValueError("Ambiguous pregame rate identity")
        lookup[k]=r
    valid_rates=rates[[ident(r["player"],r["team"],r["position"]) in sal and ident(r["player"],r["team"],r["position"]) not in blocked for r in rates.to_dict("records")]].copy()
    pool=[]; skipped=[]
    for g in sorted(salary.game.unique()):
        away,home=g.split("@")
        raw=pregame_game_pool(valid_rates,away,home,YEAR,WEEK)
        if raw.empty:
            skipped.append({"game":g,"reason":"No two-side pregame primary QB evidence"});continue
        local=[]
        for row in raw.to_dict("records"):
            pos=row["Position"]; t=team(row["TeamAbbrev"])
            if pos=="DST":
                found=[z for z in sal.values() if z["team"]==t and z["position"]=="DST"]
                if len(found)!=1: raise ValueError("Missing or ambiguous archived DST")
                s=found[0]; r={}; hist=6.5
            else:
                k=ident(row["Name"],t,pos);s=sal.get(k);r=lookup.get(k)
                if not s or not r or k in blocked: continue
                hist=dk_classic_points({src:r.get(dest) for dest,src in COUNT_COLS.items()},pos)
                if not np.isfinite(hist): continue
            if s["game"]!=g: raise ValueError("Wrong archived player game")
            targets=num(r.get("targets_pg")); carries=num(r.get("carries_pg"))
            local.append(dict(row,ID=str(s["ID"]),Name=str(s["Name"]),TeamAbbrev=t,
                Salary=int(s["salary"]),opponent=home if t==away else away,
                proj=max(.01,float(hist)),history_projection=float(hist),
                opportunity_verified=True,weekly_projection_valid=True,
                projected_targets=targets,projected_touches=targets+carries,
                recent_targets_per_game=targets,recent_touches_per_game=targets+carries,
                observed_games=int(num(r.get("games_played"))),
                observed_targets_pg=targets,observed_carries_pg=carries,
                observed_rushing_yards_pg=num(r.get("rushing_yards_pg")),
                dk_status=status(s),projection_source="prior-week historical observed role"))
        if {p["TeamAbbrev"] for p in local if p["Position"]=="QB"}!={away,home}:
            skipped.append({"game":g,"reason":"Primary QB lacking matched salary or forecast"});continue
        pool.extend(local)
    if not pool: raise ValueError("No pregame candidate pool")
    f=pd.DataFrame(pool)
    if f.ID.duplicated().any(): raise ValueError("Duplicate replay IDs")
    return f,out,{"salary_rows":len(salary),"simulated_rows":len(f),"skipped_games":skipped,
        "salary_status_exclusions":len(blocked),"simulated_games":sorted(f.game.unique().tolist()),
        "archive_games":sorted(salary.game.unique().tolist()),
        "unmodeled_salary_rows":len(salary)-len(f),"official_lock_status_verified":False}

def signature(c): return tuple(sorted(str(p["ID"]) for p in c["players"]))
def stack(c):
    q=[p for p in c["players"] if p["Position"]=="QB"]
    return len(q)==1 and any(p["Position"] in {"WR","TE"} and p["TeamAbbrev"]==q[0]["TeamAbbrev"] for p in c["players"])

def select(candidates,ids,draws,*,history=False):
    """Joint, fixed 11 balanced / 4 upside roster comparison on same candidates.
    Same salary, exposure, overlap, and stack rules for every arm.
    Baseline has no simulated ceiling; ranks both slots by historical mean.
    """
    n=len(candidates); index={str(k):i for i,k in enumerate(ids)}
    if n<COUNT: raise ValueError("Too few common legal candidates")
    roster=np.asarray([[index[k] for k in signature(c)] for c in candidates],dtype=int)
    scores=np.asarray(draws,float)[:,roster].sum(axis=2)
    means=scores.mean(axis=0);p90=np.percentile(scores,90,axis=0);p99=np.percentile(scores,99,axis=0)
    def scale(x): return (x-x.min())/max(1e-9,x.max()-x.min())
    balanced=scale(means) if history else .65*scale(means)+.25*scale(p90)+.10*scale(p99)
    upside=scale(means) if history else .15*scale(means)+.25*scale(p90)+.60*scale(p99)
    rows=[];cols=[];data=[];lo=[];hi=[]
    def add(indices,l,h):
        for i in indices: rows.append(len(lo));cols.append(i);data.append(1.)
        lo.append(l);hi.append(h)
    add(range(n),COUNT-round(COUNT*.25),COUNT-round(COUNT*.25))
    add(range(n,2*n),round(COUNT*.25),round(COUNT*.25))
    by_player=defaultdict(list);by_overlap=defaultdict(list);players={}
    from itertools import combinations
    for i,c in enumerate(candidates):
        add([i,n+i],0,1)
        for p in c["players"]:
            k=str(p["ID"]);by_player[k].extend([i,n+i]);players[k]=p
        for combo in combinations(signature(c),MAX_SHARED_PLAYERS+1):
            by_overlap[combo].append(i)
    for k,ii in by_player.items(): add(ii,0,maximum_player_appearances(players[k],COUNT,CAP))
    for ii in by_overlap.values():
        if len(ii)>1: add(ii+[n+i for i in ii],0,1)
    a=coo_matrix((data,(rows,cols)),shape=(len(lo),2*n)).tocsr()
    result=milp(c=-np.r_[balanced,upside],integrality=np.ones(2*n),bounds=Bounds(0,1),
        constraints=LinearConstraint(a,lo,hi),options={"time_limit":60.,"mip_rel_gap":.02})
    if result.x is None: raise ValueError(f"No complete portfolio: {result.message}")
    x=np.rint(result.x).astype(int)
    if not np.allclose(x,result.x,atol=1e-5) or (a@x<np.asarray(lo)-1e-6).any() or (a@x>np.asarray(hi)+1e-6).any():
        raise ValueError("Invalid portfolio solution")
    out=[]
    for j in np.flatnonzero(x):
        i=j%n;c=candidates[i]
        if check_classic_lineup(c["players"],salary_floor=49600) or not stack(c):
            raise ValueError("Invalid selected lineup")
        out.append({"role":"balanced" if j<n else "upside","salary":c["salary"],
            "ids":list(signature(c)),"mean":float(means[i]),
            "p90":None if history else float(p90[i]),"p99":None if history else float(p99[i])})
    if len(out)!=COUNT: raise ValueError("Incomplete portfolio")
    return out

def build(out):
    raw,salary_sha=fetch(SALARY_SOURCES[WEEK]);salary,date=parse_salary(raw,YEAR,WEEK)
    hist,schedule,snaps,manifest=load_sources(YEAR)
    # Physically strip target and future rows before any forecast function.
    history=included_history(hist,YEAR,WEEK)
    snaps=snaps[(snaps.season<YEAR)|((snaps.season==YEAR)&(snaps.week<WEEK))].copy()
    wk=schedule[(schedule.season==YEAR)&(schedule.week==WEEK)]
    known={game(f"{r.away_team}@{r.home_team}") for r in wk.itertuples()}
    if not set(salary.game).issubset(known): raise ValueError("Wrong historical schedule")
    rates=make_rates(history,YEAR,WEEK); env=predict_team_environment(history,YEAR,WEEK)
    snap=predict_snap_roles(history,snaps,YEAR,WEEK,team_environment=env)
    profiles=pregame_player_profiles(history,YEAR,WEEK)
    pool,outs,coverage=pregame_pool(salary,rates)
    print("PREGAME COVERAGE",json.dumps(coverage),flush=True)
    # Simulate all prior-role players, including players who later scored zero.
    # No target-week stats or contest scores are read by candidate selection.
    ids=pool.ID.astype(str).tolist()
    draws_by={"history":pool.history_projection.to_numpy(float)[None,:]}
    for arm in ARMS[1:]:
        options={} if arm=="neutral" else dict(player_distribution_mode=arm,
             player_distribution_profile=profiles,player_distribution_season=YEAR,player_distribution_week=WEEK)
        p,draws,_=simulate_stat_driven_dfs(pool,rates,n_sims=WORLDS,seed=SEED,
            allow_role_proxies=False,out_players=outs,injury_presence={},
            team_environment=env,snap_profiles=snap,**options)
        order={str(k):i for i,k in enumerate(p.ID)}
        if set(order)!=set(ids): raise ValueError("Mode changed pregame player universe")
        draws_by[arm]=draws[:,[order[k] for k in ids]]
    common={}
    # Every arm contributes candidates, then every arm ranks the same union.
    for arm,draws in draws_by.items():
        prepared=pool.assign(proj=draws.mean(axis=0)).to_dict("records")
        rows=build_classic_candidates(prepared,count=600,attempts=40000,seed=SEED,
              salary_floor=49600,salary_cap=50000,max_exposure=.60,min_wr_salary=4000,min_rb_salary=4500,require_opportunity=True)
        for c in rows:
            if stack(c) and not check_classic_lineup(c["players"],salary_floor=49600):
                common.setdefault(signature(c),c)
        print("CANDIDATES",arm,len(rows),len(common),flush=True)
    candidates=list(common.values())
    portfolios={}
    for arm,draws in draws_by.items():
        portfolios[arm]=select(candidates,ids,draws,history=arm=="history")
        print("FROZEN",arm,len(portfolios[arm]),flush=True)
    players={str(p.ID):{"name":str(p.Name),"team":str(p.TeamAbbrev),"position":str(p.Position),"salary":int(p.Salary)}
             for p in pool.itertuples()}
    report={"season":YEAR,"week":WEEK,"date":date,"salary_source":SALARY_SOURCES[WEEK],"salary_sha256":salary_sha,
        "seed":SEED,"worlds":WORLDS,"coverage":coverage,"sources":manifest,"candidate_count":len(candidates),
        "players":players,"portfolios":portfolios,"production_gate":"LOCKED",
        "limitations":["Reconstructed pregame role pool, not verified complete historical active roster.",
        "Archive injury designations lack independently verified lock timestamp.",
        "Common candidate union with research joint optimizer, not exact live one-click workflow.",
        "Historical baseline DST fixed 6.5; simulated arms use model DST.",
        "Single research slate; no optimization on contest outcomes."]}
    out.mkdir(parents=True,exist_ok=True)
    (out/"frozen.json").write_text(json.dumps(report,indent=2,allow_nan=False))

def contest_points(c):
    f=c.dropna(subset=["Player","Roster Position","FPTS"]).copy()
    f["key"]=list(zip(f.Player.map(norm),f["Roster Position"].astype(str).str.upper().replace({"D/ST":"DST","DEF":"DST"})))
    f["points"]=pd.to_numeric(f.FPTS,errors="raise")
    if f.groupby("key").points.nunique().gt(1).any(): raise ValueError("Conflicting official player points")
    return dict(zip(f.key,f.points))

def grade(frozen_path,out):
    b=frozen_path.read_bytes();f=json.loads(b);c,digest=fetch(CONTEST_SOURCES[WEEK])
    if f["season"]!=YEAR or f["week"]!=WEEK or set(f["portfolios"])!=set(ARMS): raise ValueError("Wrong frozen portfolio")
    actual=contest_points(c)
    # Explicit zero FPTS is a legitimate observed zero. Missing row is not.
    entries=c.dropna(subset=["Rank","EntryId","Points","Lineup"])
    if entries.EntryId.duplicated().any(): raise ValueError("Duplicate contest entries")
    field=np.round(pd.to_numeric(entries.Points,errors="raise").to_numpy(float),2)
    if not len(field) or not np.isfinite(field).all(): raise ValueError("Missing official contest scores")
    rows=[];summary={}
    for arm,lineups in f["portfolios"].items():
        if len(lineups)!=COUNT: raise ValueError("Incomplete frozen portfolio")
        scores=[]
        for i,l in enumerate(lineups,1):
            vals=[]; missing=[]
            for k in l["ids"]:
                p=f["players"][k]; key=(norm(p["name"]),p["position"])
                if key not in actual: missing.append(p["name"])
                else: vals.append(float(actual[key]))
            points=round(sum(vals),2) if not missing else None
            row={"arm":arm,"lineup":i,"role":l["role"],"salary":l["salary"],"projected_mean":l["mean"],"actual":points,"missing":missing}
            if points is not None:
                # Competition rank with ties, not payout rank or cash threshold.
                row.update(rank=1+int((field>points).sum()),tied_entries=int((field==points).sum()),
                           percentile=100*float((field<points).mean()))
                scores.append(points)
            rows.append(row)
        s=[r for r in rows if r["arm"]==arm and r["actual"] is not None]
        summary[arm]={"graded":len(s),"ungraded":COUNT-len(s),
          "mean":float(np.mean(scores)) if scores else None,"best":max(scores) if scores else None,
          "best_rank":min(r["rank"] for r in s) if s else None,
          "above_field_median":int(sum(r["actual"]>np.median(field) for r in s)),
          "top_10pct":sum(r["rank"]<=len(field)*.1 for r in s),
          "top_1pct":sum(r["rank"]<=len(field)*.01 for r in s),
          "zero_score_players":int(sum(actual.get((norm(f["players"][k]["name"]),f["players"][k]["position"]))==0 for l in lineups for k in l["ids"]))}
    report={"frozen_sha256":hashlib.sha256(b).hexdigest(),"contest_sha256":digest,"contest_source":CONTEST_SOURCES[WEEK],
        "field_entries":len(field),"field_median":float(np.median(field)),"field_winner":float(field.max()),
        "coverage":f["coverage"],"candidate_count":f["candidate_count"],"summary":summary,
        "lineups":rows,"production_gate":"LOCKED","payouts_available":False,
        "limitations":f["limitations"]+["No payout schedule, ROI, or verified cash line.","Missing official player scores are not imputed."]}
    out.mkdir(parents=True,exist_ok=True);(out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)

def main():
    global WEEK
    p=argparse.ArgumentParser();p.add_argument("--build",action="store_true");p.add_argument("--frozen");p.add_argument("--out",required=True);p.add_argument("--week",type=int,choices=(3,4),default=4);a=p.parse_args()
    WEEK=a.week
    if a.build==bool(a.frozen): p.error("Choose build or grade")
    if a.build: build(Path(a.out))
    else: grade(Path(a.frozen),Path(a.out))
if __name__=="__main__": main()
