"""Unified NFL Showdown research draft. Reuses the stat-driven Classic football worlds.
No calibrated contest-win probability; kickers use the shared team FG/TD ledger at
three points per made FG and one per offensive TD (distance and PAT uncertainty absent).
"""
import io
import itertools
import math
import numpy as np
import pandas as pd
from ai2_nfl_inputs import parse_csv_payload
from ai2_nfl_matchups import canonical_team, MATCHUP
from showdown_dk_export import export_showdown_ids

HARD_BLOCKED={"OUT","O","IR","INACTIVE","SUSPENDED","PUP","NFI","D","DOUBTFUL"}
QUESTIONABLE={"Q","QUESTIONABLE"}
BLOCKED=HARD_BLOCKED | QUESTIONABLE
SLOTS=["CPT","FLEX1","FLEX2","FLEX3","FLEX4","FLEX5"]

def showdown_status_allowed(status, position, *, allow_questionable_qb=False):
    status=str(status).strip().upper()
    if status in HARD_BLOCKED:
        return False
    if status in QUESTIONABLE:
        return position=="QB" and bool(allow_questionable_qb)
    return True

def showdown_role_options(flex, *, allow_questionable_qb=False):
    """Keep unavailable players out; an opted-in QB may be drafted conditional on starting."""
    mask=[showdown_status_allowed(r.Status,r.Position,allow_questionable_qb=allow_questionable_qb)
          for r in flex.itertuples(index=False)]
    return flex.loc[mask]

def parse_showdown(payload):
    rows=parse_csv_payload(payload)
    if not rows:
        raise ValueError("Empty Showdown salary file")
    s=pd.DataFrame(rows).fillna("")
    required={"Name","ID","Position","Salary","Roster Position","TeamAbbrev","Game Info"}
    if not required.issubset(s.columns):
        raise ValueError("Upload native DK Showdown salaries with CPT and FLEX rows")
    for col in ["Name","ID","Position","Roster Position","TeamAbbrev","Game Info"]:
        s[col]=s[col].astype(str).str.strip()
    s["TeamAbbrev"]=s.TeamAbbrev.map(canonical_team)
    s["Position"]=s.Position.str.upper().replace({"D/ST":"DST","DEF":"DST","D":"DST"})
    s["Roster Position"]=s["Roster Position"].str.upper()
    s["Status"]=s["Status"].astype(str).str.upper().str.strip() if "Status" in s else ""
    cost=pd.to_numeric(s.Salary,errors="coerce")
    if cost.isna().any() or (cost<=0).any() or (cost%1!=0).any():
        raise ValueError("Invalid DK salary")
    s["Salary"]=cost.astype(int)
    if not s.ID.str.fullmatch(r"\d+").all() or s.ID.duplicated().any() or s.Name.eq("").any():
        raise ValueError("Missing or duplicate native DK IDs/names")
    if set(s["Roster Position"])!={"CPT","FLEX"} or not s.Position.isin(["QB","RB","WR","TE","K","DST"]).all():
        raise ValueError("Expected separate CPT/FLEX rows and NFL Showdown positions")
    games=s["Game Info"].unique()
    match=MATCHUP.match(games[0]) if len(games)==1 else None
    teams=tuple(canonical_team(t) for t in match.groups()) if match else ()
    if len(teams)!=2 or len(set(teams))!=2 or set(s.TeamAbbrev)!=set(teams):
        raise ValueError("Showdown must contain exactly one two-team game")
    if s.groupby("Name").TeamAbbrev.nunique().gt(1).any():
        raise ValueError("Ambiguous player name across teams")
    for name,g in s.groupby("Name"):
        if len(g)!=2 or set(g["Roster Position"])!={"CPT","FLEX"} or g.Position.nunique()!=1:
            raise ValueError(f"Incomplete or ambiguous CPT/FLEX pair: {name}")
        flex=g.loc[g["Roster Position"].eq("FLEX"),"Salary"].iloc[0]
        cpt=g.loc[g["Roster Position"].eq("CPT"),"Salary"].iloc[0]
        if cpt*2!=flex*3:
            raise ValueError(f"Unexpected captain salary for {name}")
        # A hard exclusion must win over a conflicting questionable tag.
        bad=g.loc[g.Status.isin(HARD_BLOCKED),"Status"]
        if bad.empty:
            bad=g.loc[g.Status.isin(QUESTIONABLE),"Status"]
        if not bad.empty:
            s.loc[g.index,"Status"]=bad.iloc[0]
    return s,teams

def build_showdown(salary, *, starters, kickers, seed=42, count=4, exposure=.75, floor=45000, excludes=(), allow_questionable_qb=False):
    from ai2_nfl_oneclick import _slate_week
    from ai2_nfl_auto_intelligence import collect_automatic_baselines
    from ai2_nfl_model_pool import create_observed_model_pool
    from ai2_nfl_simulation_adapter import run_verified_stat_simulation
    from ai2_nfl_player_audit import summarize_simulated_players, require_reconciled_player_audit
    s,teams=parse_showdown(salary[1])
    flex=s.loc[s["Roster Position"].eq("FLEX")].copy()
    if len(set(starters))!=2 or len(set(kickers))!=2:
        raise ValueError("Confirm exactly one starting QB and kicker per team")
    available=showdown_role_options(flex,allow_questionable_qb=allow_questionable_qb)
    for chosen,pos in [(starters,"QB"),(kickers,"K")]:
        p=available.loc[available.Name.isin(chosen)&available.Position.eq(pos)]
        if len(p)!=2 or set(p.TeamAbbrev)!=set(teams):
            raise ValueError(f"Confirm one available {pos} per team")
    payload=(salary[0],flex.to_csv(index=False).encode())
    season,week=_slate_week(payload)
    r=collect_automatic_baselines(payload,season,week,draft_redzone=True)
    if not r.get("pregame_role_evidence"):
        raise ValueError("Missing pregame role evidence")
    pool,rates,outs,audit=create_observed_model_pool(r,draft_role_first=True)
    # Never manufacture an unverified new starter or silently use the backup.
    if set(pool.loc[pool.Position.eq("QB"),"Name"])!=set(starters):
        missing=set(starters)-set(pool.loc[pool.Position.eq("QB"),"Name"])
        reasons=[f"{row.get('Player')}: {row.get('Pool reason')}" for row in audit.get("player_pool_coverage",[]) if row.get("Player") in missing]
        raise ValueError("Selected starters disagree with observed QB model; no draft generated"+
                         (": "+"; ".join(reasons) if reasons else ""))
    # The official injury feed can be newer than the salary CSV. Respect both
    # sources and keep the original status visible instead of declaring Q active.
    baseline=r["players"].set_index("ID")
    conditional_qbs=[]
    for _,p in flex.loc[flex.Name.isin(starters)].iterrows():
        if p.ID not in baseline.index:
            raise ValueError("Missing starting QB availability: "+p.Name)
        statuses={str(p.Status).strip().upper(),str(baseline.loc[p.ID,"current_status"]).strip().upper()}
        if any(not showdown_status_allowed(status,"QB",allow_questionable_qb=allow_questionable_qb) for status in statuses):
            raise ValueError("Starting QB availability not cleared: "+p.Name)
        if statuses & QUESTIONABLE:
            conditional_qbs.append(p.Name)
    seen={(str(o["player"]).casefold(),str(o["team"])) for o in outs}
    for o in r.get("confirmed_off_slate_out",[]):
        key=(str(o["player"]).casefold(),str(o["team"]))
        if key not in seen:
            outs.append({"player":o["player"],"team":o["team"]});seen.add(key)
    options=dict(n_sims=10000,seed=int(seed),out_players=outs,
        team_environment=r.get("team_environment"),snap_profiles=r.get("snap_profiles"),
        injury_presence=r.get("injury_presence",{}),draft_personnel=True)
    roles=r.get("opponent_role_stat_profiles")
    assignments=r.get("opponent_role_slate")
    if isinstance(roles,pd.DataFrame) and not roles.empty and assignments is not None:
        options.update(role_defense_profiles=roles,role_defense_assignments=assignments,
            role_defense_strength=.25,role_defense_target_season=season,role_defense_target_week=week)
    rz=r.get("draft_redzone_profiles")
    if rz and rz.get("players"):
        options.update(redzone_profiles=rz,redzone_strength=.5,
                       redzone_target_season=season,redzone_target_week=week)
    players,draws,stats=run_verified_stat_simulation(pool,rates,**options)
    report=summarize_simulated_players(players,draws,stats)
    require_reconciled_player_audit(players,draws,report)
    if draws.shape!=(10000,len(players)) or not np.isfinite(draws).all():
        raise ValueError("Incomplete shared football worlds")
    eligible=[]
    columns=[]
    projections=[]
    for i,p in enumerate(players.to_dict("records")):
        name,pos=str(p["Name"]),str(p["Position"])
        why="Observed primary role / team defense"
        valid=showdown_status_allowed(p.get("dk_status",""),pos,
                                       allow_questionable_qb=allow_questionable_qb and name in starters)
        if name in conditional_qbs:
            why="Questionable expected starter; forecast conditional on playing"
        if pos in {"RB","WR","TE"}:
            t=stats[name]
            targets=float(np.mean(t["targets"][:7000]))
            carries=float(np.mean(t["carries"][:7000]))
            simulated=targets+carries if pos=="RB" else targets
            observed=float(p.get("observed_targets_pg") or 0)+(float(p.get("observed_carries_pg") or 0) if pos=="RB" else 0)
            minimum=2.5 if pos=="RB" else 1.5
            valid=valid and observed>=1 and simulated>=minimum
            why=f"Observed {observed:.2f}; simulated {simulated:.2f} opportunities/game"
        eligible.append((name,p["TeamAbbrev"],pos,draws[:,i],valid,why))
    for _,p in flex.loc[flex.Name.isin(kickers)].iterrows():
        if p.ID not in baseline.index or str(baseline.loc[p.ID,"current_status"]).upper() in BLOCKED:
            raise ValueError("Kicker availability not cleared: "+p.Name)
        ledger=stats.get("__TEAM_SCORING__|"+p.TeamAbbrev)
        if ledger is None:
            raise ValueError("Missing team scoring ledger for kicker")
        pts=3*np.asarray(ledger["simulated_field_goals"])+np.asarray(ledger["simulated_offensive_tds"])
        eligible.append((p.Name,p.TeamAbbrev,"K",pts,True,"Shared team scoring; 3-point FG and 1-point PAT proxy"))
    for name,team,pos,points,ok,why in eligible:
        if points.shape!=(10000,) or not np.isfinite(points).all():
            raise ValueError("Invalid player scoring worlds")
        ok=bool(ok and name not in excludes)
        projections.append({"Name":name,"Team":team,"Position":pos,"Mean":round(float(points[:7000].mean()),2),
                            "P90":round(float(np.quantile(points[:7000],.9)),2),"Eligible":ok,"Evidence":why})
        if ok: columns.append((name,points))
    names=[x[0] for x in columns]
    if len(set(names))!=len(names):
        raise ValueError("Ambiguous simulated player identities")
    matrix=np.column_stack([x[1] for x in columns]) if columns else np.empty((10000,0))
    try:
        lines=select_showdown(s,names,matrix,count=count,exposure=exposure,floor=floor)
    except ValueError as exc:
        raise ValueError(str(exc)+" Eligible pool ("+str(len(names))+"): "+", ".join(names)) from exc
    return {"lineups":lines,"ids":export_showdown_ids(lines,s),"projections":pd.DataFrame(projections),
            "pool_audit":pd.DataFrame(audit["player_pool_coverage"]),"season":season,"week":week,
            "role_defense_strength":options.get("role_defense_strength",0.),
            "conditional_qbs":conditional_qbs}

def _full_pool_portfolio(fs,cs,team,proxy,count,max_use,floor):
    """Exact binary roster feasibility over ALL eligible players, not a top-N list.
    Additive ceiling proxy is only a fallback objective; report actual shared worlds.
    A time limit is not evidence of infeasibility.
    """
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import coo_matrix
    n=len(fs)
    pairs=list(itertools.combinations(range(count),2))
    size=2*count*n+len(pairs)*n
    def x(l,i): return l*n+i
    def c(l,i): return count*n+l*n+i
    ri=[];ci=[];v=[];lo=[];hi=[]
    def row(items,lower,upper):
        r=len(lo)
        for j,a in items:
            ri.append(r);ci.append(j);v.append(float(a))
        lo.append(lower);hi.append(upper)
    objective=np.zeros(size)
    for l in range(count):
        row([(x(l,i),1) for i in range(n)],6,6)
        row([(c(l,i),1) for i in range(n)],1,1)
        row([(x(l,i),fs[i]) for i in range(n)]+[(c(l,i),cs[i]-fs[i]) for i in range(n)],floor,50000)
        for t in sorted(set(team)):
            row([(x(l,i),1) for i in range(n) if team[i]==t],1,5)
        for i in range(n):
            row([(c(l,i),1),(x(l,i),-1)],-np.inf,0)
            objective[x(l,i)]=-proxy[i]
            objective[c(l,i)]=-.5*proxy[i]
        if l:
            # Order by captain index to remove equivalent lineup permutations.
            row([(c(l-1,i),i) for i in range(n)]+[(c(l,i),-i) for i in range(n)],-np.inf,-1)
    for i in range(n):
        row([(x(l,i),1) for l in range(count)],0,max_use)
        row([(c(l,i),1) for l in range(count)],0,1)
    for p,(a,b) in enumerate(pairs):
        z=[2*count*n+p*n+i for i in range(n)]
        for i in range(n):
            row([(x(a,i),1),(x(b,i),1),(z[i],-1)],-np.inf,1)
        row([(j,1) for j in z],0,5)
    A=coo_matrix((v,(ri,ci)),shape=(len(lo),size)).tocsc()
    res=milp(objective,integrality=np.ones(size),bounds=Bounds(0,1),
             constraints=LinearConstraint(A,lo,hi),options={"time_limit":25.0,"mip_rel_gap":.03})
    if res.x is None:
        if res.status==2:
            raise ValueError(f"No legal portfolio exists for {count} lineups, {n} eligible players, "
                             f"max {max_use} appearances/player, salary floor ${floor:,}, and distinct captains/rosters. "
                             "Review exclusions or explicitly change settings.")
        raise ValueError("Full-pool solver did not establish feasibility within its search limit; no constraints were relaxed.")
    rounded=np.rint(res.x)
    if not np.allclose(res.x,rounded,atol=1e-5) or np.any(A@rounded<np.asarray(lo)-1e-5) or np.any(A@rounded>np.asarray(hi)+1e-5):
        raise ValueError("Full-pool solver returned no verified integer portfolio")
    result=[]
    for l in range(count):
        capt=next(i for i in range(n) if rounded[c(l,i)]==1)
        roster=[i for i in range(n) if rounded[x(l,i)]==1]
        ids=tuple(i for i in roster if i!=capt)
        result.append((0.,capt,ids,int(fs[list(ids)].sum()+cs[capt])))
    return result


def _exact_shortlist(candidates,n,count,max_use):
    """Joint optimization rather than greedy first-fit selection."""
    from scipy.optimize import milp, Bounds, LinearConstraint
    from scipy.sparse import coo_matrix
    if not candidates: return None
    rosters={}
    for j,(_,capt,ids,_) in enumerate(candidates):
        rosters.setdefault(frozenset((capt,)+ids),[]).append(j)
    rows=[];cols=[];vals=[]
    for j,(_,capt,ids,_) in enumerate(candidates):
        for r in [0]+[1+i for i in (capt,)+ids]+[1+n+capt]:
            rows.append(r);cols.append(j);vals.append(1.)
    for k,indices in enumerate(rosters.values()):
        for j in indices:
            rows.append(1+2*n+k);cols.append(j);vals.append(1.)
    upper=np.asarray([count]+[max_use]*n+[1]*(n+len(rosters)),float)
    lower=np.zeros_like(upper);lower[0]=count
    A=coo_matrix((vals,(rows,cols)),shape=(len(upper),len(candidates))).tocsc()
    res=milp(-np.asarray([q[0] for q in candidates]),integrality=np.ones(len(candidates)),
             bounds=Bounds(0,1),constraints=LinearConstraint(A,lower,upper),
             options={"time_limit":10.0,"mip_rel_gap":.01})
    if res.x is None:return None
    x=np.rint(res.x)
    if not np.allclose(res.x,x,atol=1e-5) or np.any(A@x<lower-1e-5) or np.any(A@x>upper+1e-5):return None
    return [q for q,a in zip(candidates,x) if a==1]


def select_showdown(s,names,matrix,*,count=4,exposure=.75,floor=45000):
    """Shortlist by individual ceiling; rank by actual shared-world lineup outcomes.
    First 70% of worlds select; remaining worlds report held-out simulation results.
    Never silently relax constraints. Distinct captains and at least one different athlete.
    """
    if not 1<=count<=10 or not 0<exposure<=1 or not 45000<=floor<=50000:
        raise ValueError("Invalid Showdown settings")
    if not 6<=len(names)<=32 or len(set(names))!=len(names):
        raise ValueError("Need 6–32 unique observed eligible players; review exclusions")
    matrix=np.asarray(matrix,float)
    if matrix.ndim!=2 or matrix.shape[1]!=len(names) or matrix.shape[0]<100 or not np.isfinite(matrix).all():
        raise ValueError("Incomplete scoring matrix")
    split=int(.7*len(matrix));train=matrix[:split];holdout=matrix[split:]
    f=s.loc[s["Roster Position"].eq("FLEX")].set_index("Name").loc[names]
    c=s.loc[s["Roster Position"].eq("CPT")].set_index("Name").loc[names]
    fs=f.Salary.to_numpy(int);cs=c.Salary.to_numpy(int)
    team=f.TeamAbbrev.to_numpy()
    proxy=.35*train.mean(axis=0)+.65*np.quantile(train,.9,axis=0)
    candidates=[]
    n=len(names)
    for captain in range(n):
        others=[i for i in range(n) if i!=captain]
        comb=np.asarray(list(itertools.combinations(others,5)),dtype=np.int16)
        costs=fs[comb].sum(axis=1)+cs[captain]
        keep=(costs>=floor)&(costs<=50000)&(team[comb]!=team[captain]).any(axis=1)
        comb=comb[keep]; costs=costs[keep]
        if not len(comb): continue
        ranks=proxy[comb].sum(axis=1)+1.5*proxy[captain]
        top=np.argsort(-ranks,kind="stable")[:120]
        for idx in top:
            ids=tuple(int(i) for i in comb[idx])
            world=1.5*train[:,captain]+train[:,ids].sum(axis=1)
            value=.25*world.mean()+.75*np.quantile(world,.9)
            candidates.append((float(value),captain,ids,int(costs[idx])))
    candidates.sort(key=lambda a:(-a[0],a[1],a[2]))
    max_use=math.floor(count*exposure+1e-9)
    if max_use<1 or max_use*n<count*6:
        raise ValueError("Exposure cap mathematically infeasible")
    selected=_exact_shortlist(candidates,n,count,max_use)
    method="joint ceiling shortlist"
    if selected is None:
        selected=_full_pool_portfolio(fs,cs,team,proxy,count,max_use,floor)
        method="full eligible pool feasibility / additive ceiling fallback"
    result=[]
    for _,capt,ids,cost in selected:
        world=1.5*holdout[:,capt]+holdout[:,ids].sum(axis=1)
        result.append(dict(zip(SLOTS,[names[capt]]+[names[i] for i in ids]))|
                      {"Salary":cost,"Selection method":method,"Mean":round(float(world.mean()),2),"P90":round(float(np.quantile(world,.9)),2),
                       "P99":round(float(np.quantile(world,.99)),2)})
    return pd.DataFrame(result)
