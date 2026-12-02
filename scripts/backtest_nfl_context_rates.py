"""Fixed-parameter retrospective comparison of contextual NFL rate changes.

The 2026 weeks are not an untouched prospective holdout. Same observed
pregame rosters, actual labels, seed, simulator, and game sample in all arms.
This isolates context and experimental defensive rates; does not replay
verified injury, salary, red-zone, or optimizer inputs and cannot certify entry.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from props_data import fetch_weekly
from ai2_nfl_snap_roles import fetch_snap_counts
from scripts.backtest_nfl_player_dk_means import GAMES_SOURCE,evaluate
from scripts.backtest_nfl_matchup_simulator import match_results,paired_metrics

WEEKS=(9,10,11,12)
ARMS={"neutral":(False,0.),"context_only":(True,0.),
      "role_only":(False,.5),"context_and_role":(True,.5)}

def compare(history,schedules,snaps,*,n_sims=400,weeks=WEEKS):
    results={}; audits={}; skipped={}
    for name,(context,strength) in ARMS.items():
        ledger=[]
        rows,errors=evaluate(history,schedules,snaps,2026,weeks,
            games_per_week=None,n_sims=n_sims,
            use_context_rates=context,context_audit_rows=ledger,
            role_defense_strength=strength)
        if rows.empty:
            raise ValueError(f"No predictions for {name}: {errors[:5]}")
        results[name]=rows
        audits[name]=pd.DataFrame(ledger)
        skipped[name]=errors
        print(f"{name}: {len(rows)} player-games, {len(errors)} skipped games",flush=True)
    baseline=results["neutral"]
    all_pairs={}
    report={}
    for name,rows in results.items():
        pair=match_results(baseline,rows)
        all_pairs[name]=pair
        overall=paired_metrics(pair)
        by_pos={str(pos):paired_metrics(g) for pos,g in pair.groupby("position")}
        by_week={str(w):paired_metrics(g) for w,g in pair.groupby("week")}
        ci=overall["paired_game_cluster_lift_ci"]
        n_games=ci["games"]
        skip_pct=100*len(skipped[name])/max(1,n_games+len(skipped[name]))
        checks={
            "at_least_400_player_games":len(pair)>=400,
            "at_least_35_games":n_games>=35,
            "skipped_games_at_most_10pct":skip_pct<=10.,
            "mae_improvement_at_least_1pct":overall["matchup_mae_improvement_pct"]>=1.,
            "positive_game_cluster_ci":ci["lift_pct_95_ci"] is not None and ci["lift_pct_95_ci"][0]>0.,
            "no_position_regression_over_3pct":all(
                by_pos.get(p,{}).get("n",0)>=25 and
                by_pos[p]["matchup_mae_improvement_pct"]>=-3.
                for p in ("QB","RB","WR","TE")),
            "p90_coverage_85_to_95pct":85<=overall["actual_below_p90_pct"]<=95,
        }
        audit=audits[name]
        coverage={"context_stat_rows":len(audit),"context_changed_rows":0,
                  "venue_factor_changed_rows":0,"historical_wind_evidence_rows":0}
        if not audit.empty:
            coverage.update(
                context_changed_rows=int((~np.isclose(audit.raw_rate,audit.adjusted_rate)).sum()),
                venue_factor_changed_rows=int((~np.isclose(audit.venue_factor,1.)).sum()),
                historical_wind_evidence_rows=int(audit.severe_wind_games.gt(0).sum()))
        report[name]={"overall":overall,"by_position":by_pos,"by_week":by_week,
            "skipped_game_pct":round(skip_pct,2),"skipped_games":skipped[name],
            "context_coverage":coverage,"checks":checks,
            "retrospective_gate_pass":bool(all(checks.values()))}
    return {"season":2026,"weeks":list(weeks),"worlds_per_game":n_sims,
            "scope":"fixed-parameter retrospective Sunday games, partial DK scoring",
            "arms":report,"primary_comparison":"context_and_role",
            "production_gate":"LOCKED",
            "limitations":["Already observed historical period, not prospective holdout",
                "Synthetic pregame roster excludes some inactive and newly promoted players",
                "Actual labels omit some DK scoring events",
                "Does not replay red-zone, injuries, historical DK salary or lineup optimizer",
                "Same seeds, but changed distributions can consume random numbers differently"]},all_pairs,audits

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-sims",type=int,default=400)
    parser.add_argument("--out-dir",default="nfl_context_ab")
    a=parser.parse_args()
    if not 100<=a.n_sims<=10000: parser.error("n-sims must be 100..10000")
    h=fetch_weekly([2025,2026])
    schedules=pd.read_csv(GAMES_SOURCE)
    snaps=fetch_snap_counts([2026])
    report,pairs,audits=compare(h,schedules,snaps,n_sims=a.n_sims)
    dest=Path(a.out_dir);dest.mkdir(parents=True,exist_ok=True)
    (dest/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    for name,pair in pairs.items():
        pair.to_csv(dest/f"{name}_paired.csv",index=False)
        if not audits[name].empty:
            audits[name].to_csv(dest/f"{name}_context_audit.csv",index=False)
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)

if __name__=="__main__":
    main()
