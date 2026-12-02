"""Multi-season research benchmark for the unified NFL stat simulator.

All completed regular-season games (all days), weeks 4–18 in 2021–25;
2026 weeks 4–12 fixed as of Dec 2. Freeze candidate choice on 2021–23.
2024 is a reference year; 2025–26 are historical confirmation, not unseen
prospective validation. All variants run against the exact same cohort.
"""
from __future__ import annotations
import argparse, hashlib, io, json, os, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
import requests

from props_data import fetch_weekly
from props_matchup import SCHEDULE_URL
from ai2_nfl_snap_roles import fetch_snap_counts
from scripts.backtest_nfl_player_dk_means import GAMES_SOURCE,evaluate
from scripts.backtest_nfl_joint_target_share import ARMS,team_summary
from scripts.backtest_nfl_qb_ceiling import score
from scripts.audit_nfl_full_slates import metric_summary,game_cluster_lift_ci

DEVELOP=(2021,2022,2023)
REFERENCE=(2024,)
CONFIRM=(2025,2026)
YEARS=DEVELOP+REFERENCE+CONFIRM
POSITIONS=("QB","RB","WR","TE")
# Import the already specified variants; no tuning in the confirmation years.
WORLDS=400
GAME_WORLD_ARMS={"neutral":(False,.5,0.),"volume":(False,.5,0.),"scoring":(False,.5,0.),"both":(False,.5,0.),"both_team_prior":(False,1.,0.)}
GAME_WORLD_MODES={"neutral":"off","volume":"volume","scoring":"scoring","both":"both","both_team_prior":"both"}
PLAYER_ARMS={k:(False,.5,0.) for k in ("neutral","workload","conversion","both")}
PLAYER_MODES={"neutral":"off","workload":"workload","conversion":"conversion","both":"both"}

def family_modes(family):
    if family=="game-worlds": return GAME_WORLD_MODES
    if family=="player-distributions": return PLAYER_MODES
    return {}

def family_arms(family):
    if family=="original": return ARMS
    if family=="game-worlds": return GAME_WORLD_ARMS
    if family=="player-distributions": return PLAYER_ARMS
    raise ValueError("Unknown benchmark family")
KEYS=["season","week","game","player","team","position"]

def weeks_for(year):
    if year not in YEARS: raise ValueError("Year outside frozen benchmark")
    return list(range(4,13 if year==2026 else 19))

def frozen_games(schedules,year):
    cols={"season","week","game_type","game_id","home_team","away_team","home_score","away_score"}
    if not cols.issubset(schedules): raise ValueError("Incomplete schedule schema")
    rows=schedules[schedules.season.eq(year)&schedules.week.isin(weeks_for(year))&
                   schedules.game_type.astype(str).eq("REG")].copy()
    if rows.game_id.duplicated().any(): raise ValueError("Duplicate schedule games")
    completed=rows[rows.home_score.notna()&rows.away_score.notna()].copy()
    if set(completed.week.astype(int))!=set(weeks_for(year)):
        raise ValueError(f"Missing completed schedule weeks for {year}")
    # Only explicitly known canceled 2022 Buffalo-Cincinnati game may be
    # absent. Other score gaps are unverified and stop the benchmark.
    missing=rows.loc[~rows.game_id.isin(completed.game_id)]
    allowed=missing.season.eq(2022)&missing.week.eq(17)&missing.away_team.eq("BUF")&missing.home_team.eq("CIN")
    if not allowed.all(): raise ValueError(f"Unverified completed-game coverage in {year}: {missing.game_id.tolist()}")
    return completed,missing.game_id.astype(str).tolist()

def download_reader(manifest):
    def read(url):
        errors=[]
        for attempt in range(3):
            try:
                response=requests.get(url,timeout=(20,120))
                response.raise_for_status()
                blob=response.content
                data=pd.read_csv(io.BytesIO(blob),low_memory=False)
                if data.empty: raise ValueError("Empty CSV")
                manifest[url]={"sha256":hashlib.sha256(blob).hexdigest(),"bytes":len(blob),"rows":len(data)}
                return data
            except (requests.RequestException,ValueError) as exc:
                errors.append(str(exc))
                if attempt<2: time.sleep(2**(attempt+1))
        raise RuntimeError(f"Failed verified source {url}: {errors}")
    return read

def load_sources(year):
    manifest={}; reader=download_reader(manifest)
    schedules=None; errors=[]
    for url in dict.fromkeys((GAMES_SOURCE,SCHEDULE_URL)):
        try:
            candidate=reader(url); frozen_games(candidate,year)
            schedules=candidate; break
        except (RuntimeError,ValueError) as exc: errors.append(str(exc))
    if schedules is None: raise RuntimeError("Schedule evidence unavailable: "+"; ".join(errors))
    history=fetch_weekly([year-1,year],reader=reader)
    snaps=fetch_snap_counts([year-1,year],reader=reader)
    return history,schedules,snaps,manifest

def stat_summary(s):
    return [{"position":p,"stat":k,"n":len(g),"actual_mean":float(g.actual.mean()),
             "predicted_mean":float(g.predicted_mean.mean()),"mae":float(g.absolute_error.mean()),
             "bias":float((g.predicted_mean-g.actual).mean()),
             "p90_coverage":100*float(g.actual.le(g.predicted_p90).mean())}
            for (p,k),g in s.groupby(["position","stat"])]

def summarize_coverage(frame):
    fields=["modeled_players","observed_players","modeled_without_observed_row",
            "observed_not_in_pregame_pool","graded_player_games"]
    return {str(p):{k:int(g[k].sum()) for k in fields} for p,g in frame.groupby("position")}

def run_year(history,schedules,snaps,year,n_sims=WORLDS,*,family="original"):
    arms=family_arms(family)
    completed,canceled=frozen_games(schedules,year)
    results={}; details={}; artifacts={}
    for label,(context,volume,share) in arms.items():
        stats=[]; coverage=[]; team=[]; wr=[]; context_coverage=[]; game_world=[]; individual=[]
        individual_mode=PLAYER_MODES[label] if family=="player-distributions" else "off"
        world_mode=GAME_WORLD_MODES[label] if family=="game-worlds" else "off"
        rows,issues=evaluate(history,schedules,snaps,year,weeks_for(year),
            games_per_week=None,sunday_only=False,n_sims=n_sims,
            use_context_rates=context,role_defense_strength=.5 if context else 0.,
            allow_week4_context_warmup=True,context_coverage_rows=context_coverage,
            qb_style_defense=context,ceiling_experiment=context,
            joint_target_strength=share,team_pass_env_weight=volume,
            stat_audit_rows=stats,game_coverage_rows=coverage,
            team_target_rows=team,wr_role_rows=wr,audit_model_name=label,
            empirical_world_mode=world_mode,game_world_rows=game_world if family=="game-worlds" else None,
            player_distribution_mode=individual_mode,player_distribution_rows=individual if family=="player-distributions" else None)
        if rows.empty or not stats or not coverage or not team: raise ValueError(f"No {year} {label} evidence: {issues[:5]}")
        if rows.duplicated(KEYS).any(): raise ValueError("Duplicate player games")
        cov=pd.DataFrame(coverage); teams=pd.DataFrame(team); s=pd.DataFrame(stats)
        n_games=int(cov[["week","game"]].drop_duplicates().shape[0])
        if n_games+len(issues)!=len(completed):
            raise ValueError(f"Game accounting mismatch {year} {label}: {n_games}+{len(issues)} vs {len(completed)}")
        if context and ([z["week"] for z in context_coverage]!=weeks_for(year) or
            context_coverage[0]["status"]!="neutral_insufficient_current_season_games" or
            any(z["status"]!="scored_context" for z in context_coverage[1:])):
            raise ValueError(f"Invalid week-level contextual evidence {year} {label}")
        results[label]=rows
        details[label]={"vs_simple_history":metric_summary(rows),
             "history_lift_ci":game_cluster_lift_ci(rows),
             "position_vs_simple_history":{str(p):metric_summary(g) for p,g in rows.groupby("position")},
             "weeks_vs_simple_history":{str(w):metric_summary(g) for w,g in rows.groupby("week")},
             "coverage":summarize_coverage(cov),"team":team_summary(teams),
             "context_coverage_by_week":context_coverage,
             "stat_audit":stat_summary(s),"skipped_games":issues,
             "scheduled_completed_games":len(completed),"simulated_games":n_games}
        for k,f in (("scores",rows),("stats",s),("coverage",cov),("team",teams),("wr",pd.DataFrame(wr))):
            artifacts[f"{label}_{k}"]=f
        if family=="player-distributions" and label!="neutral":
            if len(individual)!=n_games*2: raise ValueError("Incomplete individual distribution audit")
            idf=pd.DataFrame(individual)
            artifacts[f"{label}_individual"]=idf
            details[label]["individual_audit"]={"team_games":len(individual),"workload_coverage":{channel:sum(z.get(channel+"_workload",{}).get("status")=="applied" for z in individual) for channel in ("receiving","rushing")},"player_conversion_counts":{channel:sum(sum(p.get("source")=="player_shrunk" for p in z.get(channel+"_conversion",[])) for z in individual) for channel in ("receiving","rushing")}}
        if family=="game-worlds":
            gf=pd.DataFrame(game_world)
            if gf.empty or len(gf)!=n_games*2*7: raise ValueError("Incomplete game-world audit")
            artifacts[f"{label}_game_world"]=gf
            details[label]["game_world_audit"]=[{"stat":str(stat),"n":len(g),"actual_mean":float(g.actual.mean()),"forecast_mean":float(g.predicted_mean.mean()),"forecast_sd_mean":float(g.predicted_sd.mean()),"mae":float((g.actual-g.predicted_mean).abs().mean()),"p90_coverage":100*float(g.actual.le(g.predicted_p90).mean())} for stat,g in gf.dropna(subset=["actual"]).groupby("stat")]
        print(f"{year} {label}: {n_games}/{len(completed)} games, {len(rows)} matched players, {len(issues)} skipped",flush=True)
    for label,rows in results.items():
        details[label]["vs_neutral"],_=score(results["neutral"],rows)
        if "previous" in results: details[label]["vs_previous"],_=score(results["previous"],rows)
        # The exact graded population must not shift across candidates.
        for field in ("coverage","scheduled_completed_games","simulated_games"):
            if details[label][field]!=details["neutral"][field]: raise ValueError(f"Different {field} for {label}")
    return {"year":year,"weeks":weeks_for(year),"n_sims":n_sims,
            "family":family,"arms":{k:list(v) for k,v in arms.items()},"world_modes":family_modes(family),"canceled_games":canceled,
            "models":details,"production_gate":"LOCKED"},artifacts

def load_year(root,year,*,family="original"):
    arms=family_arms(family)
    path=Path(root)/f"nfl-multiyear-{year}"
    report=json.loads((path/"results.json").read_text())
    if report["year"]!=year or report["weeks"]!=weeks_for(year):
        raise ValueError("Wrong historical period")
    if report.get("family","original")!=family or report["arms"]!={k:list(v) for k,v in arms.items()} or report.get("world_modes",{})!=family_modes(family):
        raise ValueError("Changed candidate configuration")
    frames={k:pd.read_csv(path/f"{k}_scores.csv") for k in arms}
    for k,frame in frames.items():
        if not frame.season.eq(year).all() or frame.duplicated(KEYS).any(): raise ValueError("Invalid year score cohort")
        if len(frame)!=report["models"][k]["vs_simple_history"]["n"]: raise ValueError("Score manifest mismatch")
    return report,frames

def pooled(frames,years,arm):
    return pd.concat([frames[y][arm] for y in years],ignore_index=True)

def select_candidate(frames,*,family="original"):
    arms=family_arms(family)
    # Selection uses development years only, not 2024–26. Avoid choosing a
    # smaller MAE at the expense of a serious positional regression.
    base=pooled(frames,DEVELOP,"neutral")
    qualified=[]
    training={}
    for arm in arms:
        result,_=score(base,pooled(frames,DEVELOP,arm))
        training[arm]=result
        o=result["overall"]; pos=result["position"]
        if arm!="neutral" and o["matchup_mae_improvement_pct"]>=1. and all(
            pos[p]["matchup_mae_improvement_pct"]>=-3. for p in POSITIONS):
            qualified.append(arm)
    chosen=min(qualified,key=lambda a:training[a]["overall"]["matchup_simulator_mae"]) if qualified else "neutral"
    return chosen,training

def aggregate(root,*,family="original"):
    reports={}; frames={}
    for year in YEARS: reports[year],frames[year]=load_year(root,year,family=family)
    signatures={(r["commit"],r["n_sims"]) for r in reports.values()}
    if len(signatures)!=1: raise ValueError("Mixed simulator commits or simulation counts")
    chosen,training=select_candidate(frames,family=family)
    ref,_=score(pooled(frames,REFERENCE,"neutral"),pooled(frames,REFERENCE,chosen))
    held,paired=score(pooled(frames,CONFIRM,"neutral"),pooled(frames,CONFIRM,chosen))
    held_raw=pooled(frames,CONFIRM,chosen)
    simple=metric_summary(held_raw); simple_ci=game_cluster_lift_ci(held_raw)
    by_year={str(y):reports[y]["models"][chosen] for y in YEARS}
    o=held["overall"]; pos=held["position"]; ci=o["paired_game_cluster_lift_ci"]
    checks={
        "nonneutral_development_selection":chosen!="neutral",
        "confirmation_2000_player_games_150_games":o["n"]>=2000 and ci["games"]>=150,
        "mean_mae_1pct_better_than_neutral":o["matchup_mae_improvement_pct"]>=1.,
        "positive_neutral_cluster_ci":ci["lift_pct_95_ci"] is not None and ci["lift_pct_95_ci"][0]>0,
        "beats_simple_history_by_5pct":simple["simulator_improvement_pct"]>=5.,
        "positive_simple_history_cluster_ci":simple_ci["lift_pct_95_ci"] is not None and simple_ci["lift_pct_95_ci"][0]>0,
        "each_confirmation_year_improves":all(by_year[str(y)]["vs_neutral"]["overall"]["matchup_mae_improvement_pct"]>0 for y in CONFIRM),
        "reference_year_no_major_regression":ref["overall"]["matchup_mae_improvement_pct"]>=-1.,
        "each_year_skips_at_most_10pct":all(len(v["skipped_games"])/v["scheduled_completed_games"]<=.1 for v in by_year.values()),
        "all_position_p90_85_to_95":all(85<=m["actual_below_p90_pct"]<=95 for m in [o]+[pos[p] for p in POSITIONS]),
        "all_position_mean_no_3pct_regression":all(pos[p]["matchup_mae_improvement_pct"]>=-3. for p in POSITIONS),
        "qb_wr_pinball_improved":all(pos[p]["p90_pinball_improvement_pct"]>0 for p in ("QB","WR")),
        "overall_p10_p90_interval_75_to_85":75<=o["actual_inside_p10_p90_pct"]<=85}
    # Secondary tail diagnostics do not bypass the mean-based selection or production gate.
    all_arm_confirmation={a:score(pooled(frames,CONFIRM,"neutral"),pooled(frames,CONFIRM,a))[0] for a in family_arms(family)}
    return {"all_arm_confirmation":all_arm_confirmation,"commit":next(iter(signatures))[0],"family":family,"development_years":list(DEVELOP),
        "reference_years":list(REFERENCE),"confirmation_years":list(CONFIRM),
        "selected_candidate":chosen,"training":training,"reference":ref,"confirmation":held,
        "confirmation_vs_simple_history":simple,"confirmation_simple_history_ci":simple_ci,
        "selected_by_year":by_year,"checks":checks,"retrospective_pass":all(checks.values()),
        "production_gate":"LOCKED","limitations":[
          "Research protocol, not untouched prospective or complete live DraftKings replay.",
          "Earlier design decisions used 2025/26 results; selection restricted to 2021–23 in this run.",
          "Weeks 1–3 excluded for minimum current-season samples; 2026 stops at W12. W4 venue/season context explicitly neutral with only three prior current-season games; other components retain their own evidence requirements.",
          "Reconstructed rosters, observed-row matching and partial DK scoring; availability, routes, rainfall, salary/ownership and contest outcomes not proven.",
          "No automatic promotion, even if all historical thresholds pass."]},paired

def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--family",choices=("original","game-worlds","player-distributions"),default="original")
    p.add_argument("--year",type=int,choices=YEARS)
    p.add_argument("--aggregate-dir")
    p.add_argument("--out-dir",required=True)
    p.add_argument("--n-sims",type=int,default=WORLDS)
    a=p.parse_args()
    if bool(a.year)==bool(a.aggregate_dir): p.error("Choose one year or aggregate-dir")
    if not 100<=a.n_sims<=10000: p.error("n-sims must be 100..10000")
    dest=Path(a.out_dir);dest.mkdir(parents=True,exist_ok=True)
    if a.year:
        h,s,sn,manifest=load_sources(a.year)
        report,files=run_year(h,s,sn,a.year,a.n_sims,family=a.family)
        report["sources"]=manifest
        report["commit"]=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        for name,frame in files.items(): frame.to_csv(dest/f"{name}.csv",index=False)
    else:
        report,pair=aggregate(a.aggregate_dir,family=a.family)
        pair.to_csv(dest/"confirmation_paired.csv",index=False)
    write_json(dest/"results.json",report)
    if a.year:
        print(json.dumps({"year":a.year,"models":{k:{"vs_neutral":v["vs_neutral"]["overall"],"vs_simple_history":v["vs_simple_history"],"coverage":v["coverage"]} for k,v in report["models"].items()}},indent=2),flush=True)
    else:
        print(json.dumps({k:v for k,v in report.items() if k not in ("training","selected_by_year")},indent=2),flush=True)
if __name__=="__main__": main()
