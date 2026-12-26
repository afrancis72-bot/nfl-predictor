"""Opt-in Classic portfolio controls; does not modify player simulations.

All solves operate on a finite generated candidate pool. A partial solution
is validated against its ACTUAL size; a timeout is not proof of infeasibility.
"""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from math import floor
from itertools import combinations
from time import monotonic
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

from ai2_nfl_lineup import check_classic_lineup
from ai2_nfl_qb_audit import qb_and_partners
from ai2_nfl_qb_counterfactual import quarterback_counterfactuals
from ai2_nfl_role_evidence import player_opportunity_evidence
from ai2_nfl_stack_intelligence import score_stack_lift
from ai2_nfl_portfolio_risk import (maximum_player_appearances,
    uncertain_running_back_reason, overlap_groups, combination_groups)


@dataclass(frozen=True)
class PortfolioSettings:
    max_exposure: float = .35
    max_shared: int = 4
    salary_floor: int = 49600
    mean_floor: float = .88
    min_player_points: float = 0.
    min_receivers: int = 1
    limit_combinations: bool = True
    style: str = "Balanced"

    def __post_init__(self):
        if not (.10 <= self.max_exposure <= 1 and 4 <= self.max_shared <= 8
                and 47500 <= self.salary_floor <= 50000
                and .70 <= self.mean_floor <= 1 and 0 <= self.min_player_points <= 30
                and self.min_receivers in (1, 2)
                and self.style in ("Balanced", "Mean", "Ceiling")):
            raise ValueError("Invalid configurable NFL portfolio settings")


def score_candidates(candidates, players, draws):
    ids = players["ID"].astype(str).tolist()
    matrix = np.asarray(draws, dtype=float)
    if (len(ids) != len(set(ids)) or matrix.ndim != 2 or matrix.shape[0] < 100
            or matrix.shape[1] != len(ids) or not np.isfinite(matrix).all()):
        raise ValueError("Invalid shared simulation worlds")
    index = {ident: i for i, ident in enumerate(ids)}
    scored, seen = [], set()
    for candidate in candidates:
        roster = candidate["players"]
        keys = tuple(sorted(str(p["ID"]) for p in roster))
        if keys in seen:
            continue
        if (check_classic_lineup(roster, salary_floor=47500)
                or any(p.get("opportunity_verified") is not True
                       or not player_opportunity_evidence(p)[0] for p in roster)):
            raise ValueError("Illegal or unverified configurable candidate")
        if any(k not in index for k in keys):
            raise ValueError("Every candidate player requires simulation worlds")
        if int(sum(float(p["Salary"]) for p in roster)) != candidate["salary"]:
            raise ValueError("Candidate salary mismatch")
        seen.add(keys)
        scores = matrix[:, [index[k] for k in keys]].sum(axis=1)
        mean, p90, p99 = float(scores.mean()), *map(float, np.percentile(scores, [90,99]))
        scored.append(dict(candidate=candidate, simulated_mean=mean,
            simulated_p90=p90, simulated_p99=p99,
            p90_per_1000=round(p90/(candidate["salary"]/1000),4),
            stack_lift=score_stack_lift(roster,index,matrix), opposing_dst_conflicts=0))
    return scored


def eligible(scored, settings):
    benchmark = max((x["simulated_mean"] for x in scored), default=0)
    pool = []
    counts = Counter()
    for item in scored:
        roster = item["candidate"]["players"]
        reasons = []
        if item["candidate"]["salary"] < settings.salary_floor:
            reasons.append("Salary floor")
        if len(qb_and_partners(roster)[1]) < settings.min_receivers:
            reasons.append("QB stack")
        if item["simulated_mean"] < benchmark*settings.mean_floor:
            reasons.append("Lineup mean floor")
        if any(p["Position"] != "DST" and float(p["proj"]) < settings.min_player_points
               for p in roster):
            reasons.append("Minimum player projection")
        counts.update(reasons)
        if not reasons:
            pool.append(item)
    return pool, dict(counts), benchmark


def _candidate_quality(pool, settings):
    weights = {"Mean": (1, 0, 0), "Balanced": (.65, .25, .10),
               "Ceiling": (.15, .25, .60)}[settings.style]
    return np.array([sum(w*x[key] for w,key in zip(weights,
        ("simulated_mean","simulated_p90","simulated_p99"))) for x in pool])


def _feasible_first(pool, count, settings, time_limit=1.5):
    """Find and retain independently validated candidates before calling MILP.

    Fixed-size caps are identical to final verification, not relaxed caps.
    Multiple deterministic seeded quality-guided orders avoid a single greedy
    path; heuristic success is not a proof of optimality.
    """
    if not pool:
        return []
    started = monotonic()
    quality = _candidate_quality(pool, settings)
    spread = max(float(np.ptp(quality)), 1e-9)
    scaled = (quality-quality.min()) / spread
    ids, pairs, triples, records = [], [], [], {}
    for item in pool:
        roster = item["candidate"]["players"]
        keys = frozenset(str(p["ID"]) for p in roster)
        offense = sorted(str(p["ID"]) for p in roster if p["Position"] != "DST")
        ids.append(keys)
        pairs.append(tuple(combinations(offense,2)) if settings.limit_combinations else ())
        triples.append(tuple(combinations(offense,3)) if settings.limit_combinations else ())
        for p in roster:
            records.setdefault(str(p["ID"]), []).append(p)
    # Use the strictest applicable policy when a player's record varies.
    def caps_for(size):
        return {k:min(maximum_player_appearances(p,size,settings.max_exposure)
                      for p in appearances) for k,appearances in records.items()}
    target = min(count,len(pool))
    rng = np.random.default_rng(24687)
    best = []
    best_key = (0, -np.inf)
    order = np.argsort(-quality, kind="stable")
    caps = caps_for(target)
    for attempt in range(48):
        if attempt and monotonic()-started >= time_limit:
            break
        # Keep the primary quality objective; explore other feasible orders
        # without modifying scores, seeds, eligible players or restrictions.
        if attempt:
            noise = rng.random(len(pool)) * (.12 + .05*(attempt % 8))
            order = np.argsort(-(scaled+noise),kind="stable")
        exposures, pair_counts, triple_counts = Counter(), Counter(), Counter()
        selected = []
        for i in order:
            if any(exposures[k]>=caps[k] for k in ids[i]):
                continue
            if settings.limit_combinations and (any(pair_counts[k]>=2 for k in pairs[i])
                    or any(triple_counts[k]>=1 for k in triples[i])):
                continue
            if any(len(ids[i]&ids[j])>settings.max_shared for j in selected):
                continue
            selected.append(i)
            exposures.update(ids[i]); pair_counts.update(pairs[i]); triple_counts.update(triples[i])
            if len(selected)==target:
                break
        if not selected:
            continue
        # For a partial portfolio, apply caps to its ACTUAL size. Never
        # return an unverified partial even if originally valid at target.
        if len(selected)!=target:
            adjusted = caps_for(len(selected))
            if any(v>adjusted[k] for k,v in exposures.items()):
                continue
        key = (len(selected), float(quality[selected].sum()))
        if key>best_key:
            proposed = [pool[i] for i in sorted(selected,key=lambda i:quality[i],reverse=True)]
            verify_selected(proposed,settings)
            best,best_key = proposed,key
    # A single eligible roster must also pass final verification; retain it
    # rather than reporting zero solely because the solver was interrupted.
    if not best:
        best = [pool[int(np.argmax(quality))]]
        verify_selected(best,settings)
    return best


def _solve(pool, count, settings, time_limit):
    """Maximize cardinality first, then modeled score; enforce actual-size caps."""
    n = len(pool)
    if not n:
        return [], "No qualifying candidates"
    incumbent = _feasible_first(pool,count,settings, min(1.5, time_limit*.25))
    if len(incumbent)==count:
        return incumbent, "Complete validated feasible portfolio (heuristic; not proven optimal)"
    records, appearances = {}, defaultdict(list)
    for i,item in enumerate(pool):
        for p in item["candidate"]["players"]:
            k = str(p["ID"]); records[k] = p; appearances[k].append(i)
    # Reuse the established risk policy to derive each effective percentage;
    # a 100-entry probe exactly recovers its integer percentage caps.
    fractions = {k: min(settings.max_exposure,
        maximum_player_appearances(p,100,1.)/100) for k,p in records.items()}
    frac_values = sorted(set(fractions.values()) - {1.})
    indicator = {f:n+i for i,f in enumerate(frac_values)}
    width = n + len(frac_values)
    rr, cc, dd, lows, highs = [], [], [], [], []
    def add(terms, low, high):
        # Terms can contain repeated column IDs; sparse conversion sums them.
        idx = len(lows)
        for col, coef in terms:
            rr.append(idx); cc.append(col); dd.append(coef)
        lows.append(low); highs.append(high)
    all_ids = list(range(n))
    total = [(i,1) for i in all_ids]
    add(total, 0, count)
    # For actual sizes where f*size < 1, preserve legacy allowance of one
    # appearance. Otherwise enforce floor(f*size) exactly.
    for f,z in indicator.items():
        cutoff = min(count, int(np.ceil(1/f))-1)
        add(total+[(z,count)], 0, cutoff+count)
        add(total+[(z,count+1)], cutoff+1, np.inf)
    for k,indices in appearances.items():
        f = fractions[k]
        if f >= 1: continue
        z = indicator[f]
        add([(i,1) for i in indices]+[(i,-f) for i in all_ids]+[(z,-1)], -np.inf,0)
        add([(i,1) for i in indices]+[(z,count)],0,count+1)
    # With offensive triples limited to one, lineups cannot share more
    # than two offensive players plus a DST; overlap constraints are redundant.
    if not settings.limit_combinations:
        for group in overlap_groups(pool, max_shared=settings.max_shared):
            add([(i,1) for i in group],0,1)
    if settings.limit_combinations:
        for size,cap in ((2,2),(3,1)):
            for group in combination_groups(pool,size):
                if len(group)>cap: add([(i,1) for i in group],0,cap)
    weights = {"Mean":(1,0,0),"Balanced":(.65,.25,.10),"Ceiling":(.15,.25,.60)}[settings.style]
    objective = np.array([sum(w*x[key] for w,key in zip(weights,
        ("simulated_mean","simulated_p90","simulated_p99"))) for x in pool])
    scaled = (objective-objective.min()) / max(float(np.ptp(objective)),1e-9)
    matrix = coo_matrix((dd,(rr,cc)),shape=(len(lows),width)).tocsr()
    result = milp(c=-np.r_[1+scaled/(count+1),np.zeros(width-n)],
        integrality=np.ones(width),bounds=Bounds(0,1),
        constraints=LinearConstraint(matrix,lows,highs),
        options={"time_limit":time_limit,"mip_rel_gap":0.0})
    status = {0:"Optimal within generated pool",1:"Solver time limit / interrupted",
              2:"Infeasible in generated pool"}.get(result.status,"Solver did not complete")
    if result.x is None:
        return incumbent,status+"; retained validated feasible portfolio"
    x = np.rint(result.x).astype(int)
    if (not np.allclose(result.x,x,atol=1e-6,rtol=0)
            or np.any(matrix@x < np.array(lows)-1e-6)
            or np.any(matrix@x > np.array(highs)+1e-6)):
        return incumbent,"Solver returned no validated integer solution; retained validated feasible portfolio"
    selected = [pool[i] for i in sorted(np.flatnonzero(x[:n]),key=lambda i:objective[i],reverse=True)]
    if len(selected)>count:
        raise ValueError("Solver exceeded requested lineup count")
    verify_selected(selected,settings)
    if len(selected)<len(incumbent):
        return incumbent,status+"; retained larger validated feasible portfolio"
    return selected,status


def verify_selected(selected, settings):
    n=len(selected)
    exposures=Counter()
    keys=[]
    combos={2:Counter(),3:Counter()}
    for item in selected:
        roster=item["candidate"]["players"]
        if check_classic_lineup(roster,salary_floor=settings.salary_floor):
            raise ValueError("Final configurable roster failed legality")
        if len(qb_and_partners(roster)[1])<settings.min_receivers:
            raise ValueError("Final configurable roster failed stack requirement")
        ids={str(p["ID"]) for p in roster}
        if any(len(ids & prev)>settings.max_shared for prev in keys):
            raise ValueError("Final configurable portfolio failed overlap")
        keys.append(ids)
        exposures.update(ids)
        offense=sorted(str(p["ID"]) for p in roster if p["Position"]!="DST")
        for size in combos: combos[size].update(combinations(offense,size))
    for item in selected:
        for p in item["candidate"]["players"]:
            if exposures[str(p["ID"])] > maximum_player_appearances(p,n,settings.max_exposure):
                raise ValueError("Final configurable portfolio failed actual-size exposure")
    if settings.limit_combinations and any(v>cap for size,cap in ((2,2),(3,1)) for v in combos[size].values()):
        raise ValueError("Final configurable portfolio failed combination cap")


def build_configurable_portfolio(scored, count, settings, *, diagnostics=True, full_incumbent=None):
    if not isinstance(count,int) or not 1<=count<=150:
        raise ValueError("Request 1–150 lineups")
    pool, excluded, benchmark = eligible(scored, settings)
    if full_incumbent:
        if len(full_incumbent)!=count or not {id(x) for x in full_incumbent} <= {id(x) for x in pool}:
            raise ValueError("Portfolio-aware incumbent must be full and qualify against the combined benchmark")
        verify_selected(full_incumbent,settings)
        selected,status=full_incumbent,"Complete validated feasible portfolio (heuristic; not proven optimal)"
    else:
        selected,status = _solve(pool,count,settings,12.)
    report = dict(requested=count, generated=len(selected), status=status,
        generated_candidates=len(scored), qualifying_candidates=len(pool),
        candidate_rejections=excluded, best_candidate_mean=round(benchmark,2),
        settings=asdict(settings), tests=[], suggestion=None)
    interrupted = "time limit" in status or "interrupted" in status or "did not complete" in status
    if diagnostics and len(selected)<count and not interrupted:
        # Test actual alternative settings, reporting only verified feasible
        # counts. No result is automatically applied to the user's portfolio.
        variants = [
            ("Exposure +10 points",replace(settings,max_exposure=min(1.,round(settings.max_exposure+.10,2)))),
            ("Shared players +1",replace(settings,max_shared=min(8,settings.max_shared+1))),
            ("Allow repeated offensive combinations",replace(settings,limit_combinations=False)),
            ("Salary floor −$500",replace(settings,salary_floor=max(47500,settings.salary_floor-500))),
            ("Lineup mean floor −5 points",replace(settings,mean_floor=max(.70,round(settings.mean_floor-.05,2)))),
            ("Minimum player points −2",replace(settings,min_player_points=max(0.,settings.min_player_points-2))),
            ("One QB receiver",replace(settings,min_receivers=1)),
            ("Combined adjustment",replace(settings,max_exposure=min(1.,round(settings.max_exposure+.10,2)),
                max_shared=min(8,settings.max_shared+1),limit_combinations=False,
                salary_floor=max(47500,settings.salary_floor-500),
                mean_floor=max(.70,round(settings.mean_floor-.05,2)),
                min_player_points=max(0.,settings.min_player_points-2),min_receivers=1)),
        ]
        seen={settings}
        for label,variant in variants:
            if variant in seen: continue
            seen.add(variant)
            alt,_,_=eligible(scored,variant)
            proposed,termination=_solve(alt,count,variant,2.)
            changes={k:v for k,v in asdict(variant).items() if getattr(settings,k)!=v}
            report["tests"].append(dict(adjustment=label, generated=len(proposed),
                qualifying_candidates=len(alt), status=termination, changes=changes))
        full=[t for t in report["tests"] if t["generated"]==count]
        if full:
            report["suggestion"]=min(full,key=lambda t:len(t["changes"]))
    if interrupted and len(selected)<count:
        report["diagnostics_deferred"] = "Solver interrupted; no restrictions relaxed or feasibility claim made."
    ranked=[dict(item,portfolio_role=("upside" if settings.style=="Ceiling" else "balanced"),
                 contest_tier="Review",portfolio_settings=asdict(settings),selection_explanation={
                     "contest_assignment":"Custom portfolio; uniform review tier only",
                     "qb_receiving_teammates":[p["Name"] for p in qb_and_partners(item["candidate"]["players"])[1]]
                 }) for item in selected]
    return ranked,report


def configurable_audit(scored, ranked, players, holdout, settings):
    before=Counter(); after=Counter(); stacks=Counter(); best={}
    pool,_,_=eligible(scored,settings)
    for item in scored:
        qb,_=qb_and_partners(item["candidate"]["players"]); key=str(qb["ID"])
        before[key]+=1
        best[key]=max(best.get(key,-np.inf),item["simulated_p99"])
    for item in pool:
        qb,partners=qb_and_partners(item["candidate"]["players"]); key=str(qb["ID"])
        after[key]+=1; stacks[key]+=bool(partners)
    exposures=Counter(str(p["ID"]) for item in ranked for p in item["candidate"]["players"])
    records={str(p["ID"]):p for item in ranked for p in item["candidate"]["players"]}
    result=dict(scored_qbs_before_efficiency=dict(before),scored_qbs_after_efficiency=dict(after),
        stacked_qbs_after_efficiency=dict(stacks),qb_best_simulated_p99=best,
        max_shared_players=settings.max_shared,overall_max_exposure=settings.max_exposure,
        selection_method="Configurable cardinality-first MILP",
        uncertain_running_back_exposures={p["Name"]:dict(lineups=exposures[k],
          cap=maximum_player_appearances(p,len(ranked),settings.max_exposure),
          reason=uncertain_running_back_reason(p)) for k,p in records.items()
          if uncertain_running_back_reason(p)})
    if ranked:
        result["qb_counterfactuals"],result["independent_scenario_audit"]=quarterback_counterfactuals(
            pool,ranked,players["ID"].astype(str).tolist(),holdout)
    return result
