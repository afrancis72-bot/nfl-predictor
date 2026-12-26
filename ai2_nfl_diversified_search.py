"""Bounded portfolio-aware Classic candidate search on existing simulation worlds.

The per-roster MILP is a feasibility heuristic, not proof of global optimality.
No player projection, eligibility gate, or portfolio restriction is changed.
"""
from collections import Counter
from itertools import combinations
from time import monotonic
from dataclasses import replace
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

from ai2_nfl_configurable_portfolio import (
    _candidate_quality, _feasible_first, build_configurable_portfolio,
    eligible, score_candidates, verify_selected)
from ai2_nfl_correlation_guard import _opponent
from ai2_nfl_matchups import canonical_team
from ai2_nfl_lineup import check_classic_lineup
from ai2_nfl_qb_audit import qb_and_partners
from ai2_nfl_portfolio_risk import maximum_player_appearances
from ai2_nfl_role_evidence import player_opportunity_evidence


def _key(item):
    return tuple(sorted(str(p["ID"]) for p in item["candidate"]["players"]))


def search_diversified(scored, prepared, players, draws, count, settings, *,
                       seed, min_wr_salary=0, min_rb_salary=0, time_limit=12.):
    """Return a separate augmented pool, a verified full incumbent, and search facts.

    Failed attempts contribute legal candidates, but never a target-size-capped
    partial portfolio. The normal actual-size validator handles that case.
    """
    started=monotonic()
    empty=dict(attempts=0, largest_target_size_prefix=0, added_candidates=0)
    index={str(k):i for i,k in enumerate(players["ID"])}
    pos_min={"WR":min_wr_salary,"RB":min_rb_salary}
    ps=[p for p in prepared if p.get("Position") in {"QB","RB","WR","TE","DST"}
        and p.get("opportunity_verified") is True and player_opportunity_evidence(p)[0]
        and str(p["ID"]) in index and float(p["Salary"])>=pos_min.get(p["Position"],0)
        and (p["Position"]=="DST" or float(p["proj"])>=settings.min_player_points)]
    n=len(ps)
    if n<9 or len({str(p["ID"]) for p in ps})!=n:
        return scored,[],empty
    matrix=np.asarray(draws)[:,[index[str(p["ID"])] for p in ps]]
    mean=matrix.mean(axis=0,dtype=np.float64)
    p90,p99=np.percentile(matrix,[90,99],axis=0)
    weights={"Mean":(1,0,0),"Balanced":(.65,.25,.10),"Ceiling":(.15,.25,.60)}[settings.style]
    quality=weights[0]*mean+weights[1]*p90+weights[2]*p99
    cap=np.array([maximum_player_appearances(p,count,settings.max_exposure) for p in ps])
    sal=np.array([float(p["Salary"]) for p in ps])
    pos=np.array([p["Position"] for p in ps])
    team=np.array([canonical_team(p["TeamAbbrev"]) for p in ps])
    opp=np.array([_opponent(p) for p in ps])
    benchmark=max((x["simulated_mean"] for x in scored),default=0.)
    rows=[]
    def add(v,l,h): rows.append((v,l,h))
    add(np.ones(n),9,9)
    for p,l,h in (("QB",1,1),("RB",2,3),("WR",3,4),("TE",1,2),("DST",1,1)):
        add((pos==p).astype(float),l,h)
    add(sal,settings.salary_floor,50000)
    add(mean,benchmark*settings.mean_floor,np.inf)
    for t in set(team[pos=="RB"]):
        add(((team==t)&(pos=="RB")).astype(float),0,1)
    for i in np.flatnonzero(pos=="QB"):
        a=((team==team[i])&np.isin(pos,["WR","TE"])).astype(float)
        a[i]=-settings.min_receivers
        add(a,0,np.inf)
    for i in np.flatnonzero(pos!="DST"):
        if not team[i]: continue
        for j in np.flatnonzero((pos=="DST") & (team!="") & (team!=team[i])
                               & ((team==opp[i]) | (opp==team[i]))):
            a=np.zeros(n);a[[i,j]]=1;add(a,0,1)
    rng=np.random.default_rng(int(seed)+79)
    seen={_key(x) for x in scored}
    generated={}
    full_keys=[]
    largest=0
    attempts=0
    for attempt in range(6):
        if monotonic()-started>=time_limit: break
        attempts+=1
        chosen=[]; exposure=np.zeros(n,dtype=int); pairs=Counter()
        chosen_keys=[]
        for _ in range(count):
            remaining=time_limit-(monotonic()-started)
            if remaining<=.02: break
            constraints=list(rows)
            for roster in chosen:
                a=np.zeros(n);a[roster]=1
                constraints.append((a,0,settings.max_shared))
                if settings.limit_combinations:
                    a=a.copy();a[pos=="DST"]=0
                    constraints.append((a,0,2))
            if settings.limit_combinations:
                for pair,v in pairs.items():
                    if v>=2:
                        a=np.zeros(n);a[list(pair)]=1;constraints.append((a,0,1))
            mat=np.stack([r[0] for r in constraints])
            lo=np.array([r[1] for r in constraints]);hi=np.array([r[2] for r in constraints])
            objective=quality-(exposure/np.maximum(1,cap))*(12+attempt*12)+rng.normal(0,attempt*2,n)
            if settings.limit_combinations and attempt>=4:
                # Preserve scarce mean capacity for later rosters rather than
                # spending it all on the earliest high-ceiling lineups.
                objective=-mean-(exposure/np.maximum(1,cap))*20+rng.normal(0,3,n)
            allowed=(exposure<cap).astype(float)
            result=milp(-objective,integrality=np.ones(n),bounds=Bounds(0,allowed),
                constraints=LinearConstraint(coo_matrix(mat).tocsr(),lo,hi),
                options={"time_limit":min(.8,remaining),"mip_rel_gap":.03})
            if result.x is None: break
            a=np.rint(result.x).astype(int);v=mat@a
            if (not np.allclose(result.x,a,atol=1e-6,rtol=0)
                or np.any(v<lo-1e-6) or np.any(v>hi+1e-6)
                or np.any(a<0) or np.any(a>allowed)):
                break
            roster=np.flatnonzero(a).tolist()
            item={"players":[ps[i] for i in roster],"salary":int(sum(sal[i] for i in roster)),
                  "candidate_origin":"PORTFOLIO_AWARE_MIP"}
            if (check_classic_lineup(item["players"],salary_floor=settings.salary_floor)
                or len(qb_and_partners(item["players"])[1])<settings.min_receivers):
                break
            key=tuple(sorted(str(p["ID"]) for p in item["players"]))
            chosen.append(roster);chosen_keys.append(key);exposure[roster]+=1
            if settings.limit_combinations:
                pairs.update(combinations([i for i in roster if pos[i]!="DST"],2))
            if key not in seen:
                generated[key]=item;seen.add(key)
        largest=max(largest,len(chosen))
        if len(chosen)==count:
            full_keys=chosen_keys;break
    combined=list(scored)+score_candidates(list(generated.values()),players,draws)
    qualified,_,_=eligible(combined,settings)
    lookup={_key(x):x for x in qualified}
    full=[]
    if len(full_keys)==count and all(k in lookup for k in full_keys):
        full=[lookup[k] for k in full_keys]
        verify_selected(full,settings)
        order=np.argsort(-_candidate_quality(full,settings),kind="stable")
        full=[full[i] for i in order]
    return combined,full,dict(attempts=attempts,largest_target_size_prefix=largest,
               added_candidates=len(generated),elapsed_seconds=round(monotonic()-started,2))


def build_diversified_portfolio(scored, prepared, players, draws, count, settings, *,
                                seed,min_wr_salary=0,min_rb_salary=0):
    """Production configurable route; only explicitly approved settings are applied."""
    if not isinstance(count,int) or not 1<=count<=150:
        raise ValueError("Request 1–150 lineups")
    pool,_,_=eligible(scored,settings)
    incumbent=_feasible_first(pool,count,settings)
    if len(incumbent)==count:
        ranked,report=build_configurable_portfolio(scored,count,settings,full_incumbent=incumbent)
        return ranked,report,scored
    kwargs=dict(seed=seed,min_wr_salary=min_wr_salary,min_rb_salary=min_rb_salary)
    combined,full,search=search_diversified(scored,prepared,players,draws,count,settings,**kwargs)
    ranked,report=build_configurable_portfolio(combined,count,settings,
        diagnostics=False,full_incumbent=full)
    report["portfolio_aware_search"]=search
    # A separate diagnostic, never an automatically relaxed output. On rebuild
    # the unchanged worlds are reused and the user's selected controls apply.
    if len(ranked)<count and settings.limit_combinations:
        variant=replace(settings,limit_combinations=False)
        alt_pool,alt_full,alt_search=search_diversified(combined,prepared,players,draws,count,variant,**kwargs)
        if len(alt_full)==count:
            alt_eligible,_,_=eligible(alt_pool,variant)
            result=dict(adjustment="Allow repeated offensive combinations",
                generated=count,qualifying_candidates=len(alt_eligible),
                status="Complete validated portfolio-aware search (not proven optimal)",
                changes={"limit_combinations":False})
            report["tests"].append(result)
            report["suggestion"]=result
            report.pop("diagnostics_deferred",None)
        else:
            report["alternative_search"]=alt_search
    return ranked,report,combined
