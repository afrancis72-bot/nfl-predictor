"""Retrospective Week 13 salary-slate replay; no contest entry or actual input to selection."""
from pathlib import Path
import json,os,hashlib,traceback
from collections import defaultdict,Counter
import numpy as np
import pandas as pd
import ai2_nfl_oneclick as model
import ai2_nfl_simulation_adapter as adapter
import ai2_nfl_draft_matchup as draft
from ai2_nfl_auto_intelligence import collect_automatic_baselines
from ai2_nfl_historical_target_share import historical_target_shares
from ai2_nfl_game_market import fetch_schedule_lines,market_totals_for_slate
from ai2_nfl_matchups import canonical_team
from ai2_nfl_auto_baselines import _norm_name
from ai2_nfl_snap_roles import fetch_snap_counts
from ai2_nfl_role_evidence import player_opportunity_evidence
from props_data import fetch_weekly,clean_weekly,dk_classic_points
from ai2_nfl_lineup import check_classic_lineup
from ai2_nfl_qb_audit import qb_and_partners
from ai2_nfl_portfolio_risk import portfolio_combination_violations
from ai2_nfl_review import review_tables

OUT=Path("week13_rebuilt_replay");OUT.mkdir(exist_ok=True)
SEASON,WEEK,SEED,COUNT=2026,13,30101,15
slate=Path("tests/fixtures/dec6_2026_user_sunday_main_dk.csv")
raw=slate.read_bytes()
salary=pd.read_csv(slate,keep_default_na=False)
assert len(salary)==579 and salary.ID.is_unique and salary["Game Info"].nunique()==11
assert salary["Game Info"].str.contains("12/06/2026",regex=False).all()
# File fantasy averages may be current/revised; never feed them to the scorer.
sanitized=salary.copy();sanitized["AvgPointsPerGame"]=0
saved=(slate.name,sanitized.to_csv(index=False).encode())
h=fetch_weekly([2025,2026])
season=pd.to_numeric(h.season,errors="coerce");week=pd.to_numeric(h.week,errors="coerce")
prior=h[(season<SEASON)|((season==SEASON)&(week<WEEK))].copy()
snaps=fetch_snap_counts([SEASON])
# Target week and subsequent snap counts never enter pregame feature assembly.
snaps=snaps[pd.to_numeric(snaps.week,errors="coerce")<WEEK].copy()
tp=historical_target_shares(prior,SEASON,WEEK)
cp=historical_target_shares(prior,SEASON,WEEK,channel="carries")
schedule=fetch_schedule_lines()
market=market_totals_for_slate(schedule,SEASON,WEEK)
for key,rec in list(market.items()):
    m=schedule[(schedule.season.eq(SEASON))&(schedule.week.eq(WEEK))&
       schedule.home_team.map(canonical_team).isin(key)&schedule.away_team.map(canonical_team).isin(key)]
    if len(m)!=1:market.pop(key);continue
    m=m.iloc[0];spread=float(m.spread_line);t=rec["total_points"];hp,ap=(t+spread)/2,(t-spread)/2
    if not np.isfinite(spread) or abs(spread)>28 or min(hp,ap)<5 or max(hp,ap)>50:
        market.pop(key);continue
    rec.update(team_points={canonical_team(m.home_team):hp,canonical_team(m.away_team):ap},
        source="nflverse schedules sourced pregame historical closing total_line and spread_line")
games={tuple(sorted(map(canonical_team,g.split()[0].split("@")))) for g in salary["Game Info"]}
market={k:v for k,v in market.items() if k in games}
print("REPLAY_MARKET_COVERAGE",len(market),"/",len(games),flush=True)

def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,default=str),encoding="utf-8")
report={"status":"STARTED","salary_rows":len(salary),"salary_sha256":hashlib.sha256(raw).hexdigest(),
    "seed":SEED,"count":COUNT,"source_commit":os.getenv("GITHUB_SHA"),"market_games":len(market),
    "history_cutoff":"2026 week 12 inclusive","status_source":"uploaded DK Status column; timestamp not independently verified",
    "parameters":{"target_positions":["WR","RB","TE"],"historical_target_strength":1.,"historical_carry_strength":1.,
        "market_weight":.75,"role_defense_strength":1.,"redzone_strength":0.,"exposure_limit":1/3},
    "limits":["Retrospective experimental model, not prospective validation.","No archived official late injury/news snapshot; only DK status.",
      "No target-week roster status or live injury feed, no current DK averages; closing lines used as historical market proxy.",
      "Full production candidate and selection routines, research-only injection of historical workload and market inputs.",
      "Postgame offense scored from partial nflverse DK stats; DST or absent outcomes require separate verified scores."]}

def research(salaries,season,week,**kwargs):
    assert (season,week)==(SEASON,WEEK)
    # Use DK status field only, do not reclassify future outcomes as injury news.
    result=collect_automatic_baselines(salaries,season,week,history=prior,snap_history=snaps,
         injury_fetcher=lambda: ({},{"source":"Uploaded DK status only; no timestamp","checked_utc":None,"practice_rows":[]}),
         roster_history=pd.DataFrame({"season":pd.Series(dtype=int),"week":pd.Series(dtype=int)}),
         draft_redzone=False)
    write("research_context.json",{"blockers":result.get("blockers"),"role_profiles":len(result["opponent_role_stat_profiles"]),
           "injury_meta":result.get("injury_meta")})
    return result

model.collect_automatic_baselines=research
# The underlying adapter still performs its normal verification. Add research
# options at the engine boundary, without changing live one-click behavior.
real_engine=adapter.simulate_stat_driven_dfs
def historical_engine(pool,rates,**kwargs):
    kwargs.update(historical_target_profiles=tp,historical_carry_profiles=cp,
        historical_target_strength=1.,historical_carry_strength=1.,
        historical_target_positions=("WR","RB","TE"),historical_target_season=SEASON,
        historical_target_week=WEEK,market_game_totals=market,market_weight=.75 if market else 0.)
    return real_engine(pool,rates,**kwargs)
adapter.simulate_stat_driven_dfs=historical_engine
old_limit=draft.draft_exposure_limit
draft.draft_exposure_limit=lambda n: 1/3 if n==COUNT else old_limit(n)
real_props=model.player_prop_decisions
def capture(*args,**kwargs):
    z=real_props(*args,**kwargs);pd.DataFrame(z).to_csv(OUT/"player_projections.csv",index=False)
    print("REPLAY_PROJECTIONS",len(z),flush=True);return z
model.player_prop_decisions=capture
real_candidates=model.build_classic_candidates
def capture_candidates(rows,**kwargs):
    pd.DataFrame(rows).to_csv(OUT/"prepared_pool.csv",index=False)
    eligibility=Counter((r["Position"],player_opportunity_evidence(r)[0]) for r in rows)
    print("REPLAY_POOL",str(eligibility),flush=True)
    z=real_candidates(rows,**kwargs)
    print("REPLAY_CANDIDATES",len(z),flush=True);return z
model.build_classic_candidates=capture_candidates
try:
    o=model.build_oneclick_portfolio(saved,seed=SEED,count=COUNT,
                draft_manual_review=True,draft_role_defense_strength=1.)
    ranked=o["ranked"]
    assert len(ranked)==COUNT
    ids=Counter();frozen=[]
    for i,entry in enumerate(ranked,1):
        ps=entry["candidate"]["players"]
        if check_classic_lineup(ps,salary_floor=49600,salary_cap=50000):raise ValueError("Illegal selected roster")
        if not qb_and_partners(ps)[1]:raise ValueError("Selected lineup lacks a stack")
        for p in ps:ids[str(p["ID"])]+=1
        frozen.append({"lineup":i,"salary":entry["candidate"]["salary"],
           "mean":entry["simulated_mean"],"p90":entry["simulated_p90"],
           "players":[{k:p.get(k) for k in ("ID","Name","Position","TeamAbbrev","Salary","proj","dk_status")} for p in ps]})
    write("frozen_lineups_before_grading.json",frozen)
    (OUT/"dk_lineups_HISTORICAL_ONLY.csv").write_text(o["csv"])
    ov,detail,expo=review_tables(ranked)
    ov.to_csv(OUT/"named_lineups.csv",index=False);detail.to_csv(OUT/"player_details.csv",index=False);expo.to_csv(OUT/"exposure.csv",index=False)
    # Only after the roster has been frozen, grade against target-week stats.
    actual=clean_weekly(h);actual=actual[(actual.season==SEASON)&(actual.week==WEEK)]
    lookup=defaultdict(list)
    for x in actual.to_dict("records"):
        lookup[(_norm_name(x["player_name"]),canonical_team(x["recent_team"]),str(x["position"]).upper())].append(x)
    results=[]
    for e in frozen:
        points=[];missing=[];names=[]
        for p in e["players"]:
            names.append(p["Name"])
            if p["Position"]=="DST":continue
            k=(_norm_name(p["Name"]),canonical_team(p["TeamAbbrev"]),p["Position"])
            z=lookup[k]
            a=dk_classic_points(z[0],p["Position"]) if len(z)==1 else np.nan
            if np.isfinite(a):points.append(float(a))
            else:missing.append(p["Name"])
        results.append({"lineup":e["lineup"],"salary":e["salary"],"projected_mean_all":round(e["mean"],2),
             "projected_p90_all":round(e["p90"],2),"matched_offense":len(points),
             "partial_offense_points":round(sum(points),2),"missing_offense":missing,"players":names})
    write("lineup_partial_actuals.json",results)
    report.update(status="BUILT_AND_PARTIALLY_GRADED",lineups=results,exposures=dict(ids))
except Exception as e:
    report.update(status="BLOCKED",error=str(e),traceback=traceback.format_exc()[-6000:])
    write("report.json",report);print("WEEK13_REPLAY_REPORT",json.dumps(report,default=str),flush=True)
    raise
write("report.json",report);print("WEEK13_REPLAY_REPORT",json.dumps(report,default=str),flush=True)
