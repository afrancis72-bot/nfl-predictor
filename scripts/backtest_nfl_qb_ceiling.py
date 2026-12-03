"""Preselect QB/WR football-world experiment on 2025; evaluate separate 2026 weeks.

No direct fantasy-point inflation, no test-period tuning, no live deployment.
Compared with both the unchanged engine and the previous contextual candidate.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from props_data import fetch_weekly
from props_matchup import SCHEDULE_URL
from ai2_nfl_snap_roles import fetch_snap_counts
from scripts.backtest_nfl_player_dk_means import GAMES_SOURCE,evaluate
from scripts.backtest_nfl_matchup_simulator import match_results,paired_metrics

TRAIN=(10,11,12)
TEST=(5,6,7,8)  # Week 13 was not yet played on 2026-12-02.
ARMS={
    "original":(False,0.,False,False),
    "context_role":(True,.5,False,False),
    "qb_style":(True,.5,True,False),
    "ceiling":(True,.5,False,True),
    "style_ceiling":(True,.5,True,True),
}

def pinball(y,q):
    e=np.asarray(y,float)-np.asarray(q,float)
    return float(np.maximum(.9*e,-.1*e).mean())

def quality(pair):
    m=paired_metrics(pair)
    y=pair.actual_partial_dk_neutral
    q0=pinball(y,pair.simulated_p90_dk_neutral)
    q1=pinball(y,pair.simulated_p90_dk_matchup)
    m.update(baseline_p90_pinball=q0,candidate_p90_pinball=q1,
             p90_pinball_improvement_pct=100*(q0-q1)/max(q0,1e-9))
    return m

def score(base,rows):
    pair=match_results(base,rows)
    groups={str(p):quality(g) for p,g in pair.groupby("position")}
    return {"overall":quality(pair),"position":groups,
            "qb_wr":quality(pair[pair.position.isin(["QB","WR"])])},pair

def validate_completed_weeks(schedules, season, weeks):
    """Reject unavailable evaluation periods before expensive model training."""
    required={"season","week","game_type","weekday","home_score","away_score","home_team","away_team"}
    if not required.issubset(schedules.columns):
        raise ValueError(f"Missing schedule fields: {sorted(required-set(schedules.columns))}")
    for week in weeks:
        games=schedules.loc[schedules.season.eq(season)&schedules.week.eq(week)&
            schedules.game_type.eq("REG")&schedules.weekday.eq("Sunday")]
        if games.empty or games[["home_score","away_score"]].isna().any().any():
            raise ValueError(f"No complete Sunday schedule for {season} W{week}; evaluation cannot proceed")


def load_schedule():
    """Retry transient downloads; fall back only to another nflverse schedule endpoint."""
    errors=[]
    for url in (GAMES_SOURCE,SCHEDULE_URL):
        for attempt in range(3):
            try:
                schedules=pd.read_csv(url)
                validate_completed_weeks(schedules,2025,TRAIN)
                validate_completed_weeks(schedules,2026,TEST)
                print(f"Schedule source: {url}",flush=True)
                return schedules,url
            except (OSError,ValueError,pd.errors.ParserError) as exc:
                errors.append(f"{url}: {exc}")
                if attempt<2: time.sleep(2*(attempt+1))
    raise RuntimeError("No verified completed nflverse schedule: "+"; ".join(errors))


def run(history,schedules,snaps,n_sims=400):
    validate_completed_weeks(schedules,2025,TRAIN)
    validate_completed_weeks(schedules,2026,TEST)
    def period(season,weeks):
        data={}; issues={}; stats={}; ceiling={}
        for name,(context,defense,style,tail) in ARMS.items():
            s=[]; c=[]
            rows,errors=evaluate(history,schedules,snaps,season,weeks,
                games_per_week=None,n_sims=n_sims,use_context_rates=context,
                role_defense_strength=defense,qb_style_defense=style,
                ceiling_experiment=tail,stat_audit_rows=s,
                audit_model_name=name,ceiling_audit_rows=c)
            if rows.empty: raise ValueError(f"No outcomes for {season} {name}: {errors[:4]}")
            data[name]=rows; issues[name]=errors
            stats[name]=pd.DataFrame(s); ceiling[name]=pd.DataFrame(c)
            print(f"{season} {name}: {len(rows)} player-games, {len(errors)} skipped",flush=True)
        return data,issues,stats,ceiling
    train,train_issues,_,_=period(2025,TRAIN)
    training={k:score(train["original"],v)[0] for k,v in train.items()}
    # Preselect only from training. No candidate may sacrifice substantial
    # mean accuracy for wider tails. Neutral remains available.
    valid=[k for k,m in training.items()
           if m["overall"]["matchup_mae_improvement_pct"]>=-1.
           and all(m["position"].get(p,{}).get("matchup_mae_improvement_pct",-999)>=-3.
                   for p in ("QB","RB","WR","TE"))]
    chosen=min(valid,key=lambda k:(training[k]["qb_wr"]["candidate_p90_pinball"],
                                  0 if k=="original" else 1))
    print("2025 selected:",chosen,flush=True)
    held,issues,stats,ceilings=period(2026,TEST)
    testing={}; pairs={}; stat_summaries={}
    for name,rows in held.items():
        m,pair=score(held["original"],rows)
        testing[name]=m; pairs[name]=pair
        s=stats[name]
        relevant=s[(s.position.eq("QB") & s.stat.isin(["carries","rushing_yards","rushing_tds","passing_yards","passing_tds"])) |
                   (s.position.eq("WR") & s.stat.isin(["targets","receptions","receiving_yards","receiving_tds"]))]
        stat_summaries[name]=[
            {"position":p,"stat":k,"n":len(g),"actual_mean":float(g.actual.mean()),
             "predicted_mean":float(g.predicted_mean.mean()),"mae":float(g.absolute_error.mean()),
             "p90_coverage":100*float(g.actual.le(g.predicted_p90).mean())}
            for (p,k),g in relevant.groupby(["position","stat"])]
    m=testing[chosen]; o=m["overall"]; ci=o["paired_game_cluster_lift_ci"]
    checks={
        "non_neutral_training_selection":chosen!="original",
        "sample_400_players_35_games":o["n"]>=400 and ci["games"]>=35,
        "skip_rate_at_most_10pct":len(issues[chosen])/max(1,ci["games"]+len(issues[chosen]))<=.10,
        "mean_error_at_least_1pct_better":o["matchup_mae_improvement_pct"]>=1.,
        "positive_mean_error_confidence":ci["lift_pct_95_ci"] is not None and ci["lift_pct_95_ci"][0]>0,
        "qb_and_wr_pinball_better":all(m["position"][p]["p90_pinball_improvement_pct"]>0 for p in ("QB","WR")),
        "qb_and_wr_coverage_85_to_95":all(85<=m["position"][p]["actual_below_p90_pct"]<=95 for p in ("QB","WR")),
        "overall_coverage_85_to_95":85<=o["actual_below_p90_pct"]<=95,
        "no_position_mean_error_over_3pct_worse":all(m["position"][p]["matchup_mae_improvement_pct"]>=-3. for p in ("QB","RB","WR","TE")),
    }
    weather=schedules[schedules.season.eq(2026)&schedules.week.lt(max(TEST))]
    weather_audit={"columns":[str(z) for z in weather.columns],"roof_values":weather.roof.value_counts(dropna=False).astype(int).to_dict() if "roof" in weather else {},
        "numeric_wind_observations":int(pd.to_numeric(weather.wind,errors="coerce").notna().sum()) if "wind" in weather else 0,
        "wind_20_plus_observations":int(pd.to_numeric(weather.wind,errors="coerce").ge(20).sum()) if "wind" in weather else 0}
    weather_audit["roof_values"]={str(k):int(v) for k,v in weather_audit["roof_values"].items()}
    report={"training_weeks":list(TRAIN),"evaluation_weeks":list(TEST),"worlds_per_game":n_sims,
            "training_selected":chosen,"training":training,"evaluation":testing,
            "training_skips":train_issues,"evaluation_skips":issues,"stat_audit":stat_summaries,
            "weather_source_audit":weather_audit,"checks":checks,
            "retrospective_pass":all(checks.values()),"production_gate":"LOCKED",
            "limitations":["Historical reconstruction, not an untouched prospective holdout",
                "Prior-player roster and partial DK scoring; no dated salary or injury replay",
                "No live red-zone or rainfall replay; weather schema audit only",
                "Same seed but random draw sequences can differ across experimental arms"]}
    return report,pairs,stats,ceilings

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--n-sims",type=int,default=400)
    p.add_argument("--out-dir",default="nfl_qb_ceiling_ab")
    a=p.parse_args()
    if not 100<=a.n_sims<=10000: p.error("n-sims must be 100..10000")
    schedules,schedule_source=load_schedule()
    report,pairs,stats,ceilings=run(fetch_weekly([2024,2025,2026]),schedules,fetch_snap_counts([2025,2026]),a.n_sims)
    report["schedule_source"]=schedule_source
    report["evaluation_period_note"]="Removed unplayed 2026 W13; retained all four originally specified completed weeks. No replacement period or threshold tuning."
    dest=Path(a.out_dir);dest.mkdir(parents=True,exist_ok=True)
    (dest/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    for k,v in pairs.items():
        v.to_csv(dest/f"{k}_paired.csv",index=False)
        stats[k].to_csv(dest/f"{k}_stats.csv",index=False)
        if not ceilings[k].empty: ceilings[k].to_csv(dest/f"{k}_ceiling_audit.csv",index=False)
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)

if __name__=="__main__": main()
