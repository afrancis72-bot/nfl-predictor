"""Factorial historical test: team pass volume versus joint target allocation.

All arms use identical pregame pools and completed Sundays. Freeze selection
on 2025, grade 2026 retrospectively; no production promotion.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from props_data import fetch_weekly
from ai2_nfl_snap_roles import fetch_snap_counts
from scripts.backtest_nfl_player_dk_means import evaluate
from scripts.backtest_nfl_qb_ceiling import TRAIN,TEST,load_schedule,score,validate_completed_weeks
from ai2_nfl_wr_role_audit import receiver_role_report

# (context/role/ceiling candidate, team environment passing weight, joint share)
ARMS={"neutral":(False,.5,0.),"previous":(True,.5,0.),
      "team_volume":(True,1.,0.),"joint_share":(True,.5,.7),
      "both":(True,1.,.7)}

def team_summary(frame):
    valid=frame[frame.attempt_aligned_comparison_valid]
    if valid.empty: raise ValueError("No attempt-aligned team observations")
    out={"team_games":len(frame),"valid_attempt_aligned_games":len(valid),
         "allocation_status":{str(k):int(v) for k,v in frame.joint_target_status.value_counts().items()}}
    for label,act,pred in (
        ("pass_attempts","actual_team_pass_attempts","simulated_total_allocated_targets_mean"),
        ("modeled_targets","actual_targets_to_modeled_players","simulated_modeled_targets_mean"),
        ("other_attempts","actual_other_attempts_aligned","simulated_other_targets_mean")):
        y=valid[act].to_numpy(float); p=valid[pred].to_numpy(float)
        out[label]={"actual_mean":float(y.mean()),"predicted_mean":float(p.mean()),
                    "bias":float((p-y).mean()),"mae":float(np.abs(p-y).mean())}
    return out

def run(history,schedules,snaps,n_sims=400):
    artifacts={}
    def period(season,weeks):
        validate_completed_weeks(schedules,season,weeks)
        results={}; reports={}; issues={}
        for label,(context,volume,share) in ARMS.items():
            wr=[]; team=[]; stats=[]
            rows,errors=evaluate(history,schedules,snaps,season,weeks,
                games_per_week=None,n_sims=n_sims,use_context_rates=context,
                role_defense_strength=.5 if context else 0.,
                qb_style_defense=context,ceiling_experiment=context,
                joint_target_strength=share,team_pass_env_weight=volume,
                wr_role_rows=wr,team_target_rows=team,stat_audit_rows=stats,
                audit_model_name=label)
            if rows.empty or not wr or not team: raise ValueError(f"No valid {season} {label} replay: {errors[:5]}")
            results[label]=rows; issues[label]=errors
            w=pd.DataFrame(wr); t=pd.DataFrame(team); s=pd.DataFrame(stats)
            audit=receiver_role_report(wr,team)
            reports[label]={"wr":audit["all_matched_wr"],"roles":audit["roles"],
                            "team":team_summary(t),
                            "missing_top3_team_games":audit["rank3_omitted_team_games"],
                            "stat_audit":[{"position":pos,"stat":stat,"n":len(g),
                                "actual_mean":float(g.actual.mean()),
                                "predicted_mean":float(g.predicted_mean.mean()),
                                "mae":float(g.absolute_error.mean()),
                                "p90_coverage":100*float(g.actual.le(g.predicted_p90).mean())}
                                for (pos,stat),g in s.groupby(["position","stat"])]}
            for kind,f in (("wr",w),("team",t),("stats",s)):
                artifacts[f"{season}_{label}_{kind}"]=f
            print(f"{season} {label}: {len(rows)} player-games; {len(team)} team-games; {len(errors)} skipped",flush=True)
        for label,rows in results.items():
            reports[label]["vs_previous"],pair=score(results["previous"],rows)
            reports[label]["vs_neutral"],_=score(results["neutral"],rows)
            artifacts[f"{season}_{label}_paired_vs_previous"]=pair
        return reports,issues
    training,train_issues=period(2025,TRAIN)
    # Select by WR target MAE, not a blanket uplift. Prevent material sacrifice
    # of DK mean accuracy or any position. Previous candidate can remain best.
    allowed=[k for k in ARMS if k!="neutral"
        and training[k]["vs_previous"]["overall"]["matchup_mae_improvement_pct"]>=-1.
        and all(training[k]["vs_previous"]["position"][p]["matchup_mae_improvement_pct"]>=-3.
            for p in ("QB","RB","WR","TE"))]
    chosen=min(allowed,key=lambda k:(training[k]["wr"]["sim_mae_targets"],0 if k=="previous" else 1))
    print("2025 receiver model selected:",chosen,flush=True)
    evaluation,eval_issues=period(2026,TEST)
    picked=evaluation[chosen]; base=evaluation["previous"]
    o=picked["vs_neutral"]["overall"]; pos=picked["vs_neutral"]["position"]
    inc=picked["vs_previous"]["overall"]; ci=o["paired_game_cluster_lift_ci"]
    checks={
        "new_training_choice":chosen!="previous",
        "400_player_games_35_games":o["n"]>=400 and ci["games"]>=35,
        "no_excess_skips":len(eval_issues[chosen])/max(1,ci["games"]+len(eval_issues[chosen]))<=.10,
        "wr_target_mae_better":picked["wr"]["sim_mae_targets"]<base["wr"]["sim_mae_targets"],
        "wr_target_bias_smaller":abs(picked["wr"]["sim_bias_targets"])<abs(base["wr"]["sim_bias_targets"]),
        "incremental_mean_error_improves":inc["matchup_mae_improvement_pct"]>0,
        "overall_mean_improves_1pct_vs_neutral":o["matchup_mae_improvement_pct"]>=1.,
        "positive_cluster_ci":ci["lift_pct_95_ci"] is not None and ci["lift_pct_95_ci"][0]>0,
        "qb_wr_pinball_improved":all(pos[p]["p90_pinball_improvement_pct"]>0 for p in ("QB","WR")),
        "qb_wr_overall_p90_85_to_95":all(85<=m["actual_below_p90_pct"]<=95 for m in (o,pos["QB"],pos["WR"])),
        "no_position_mae_regression_over_3pct":all(pos[p]["matchup_mae_improvement_pct"]>=-3. for p in ("QB","RB","WR","TE"))
    }
    report={"training_weeks":list(TRAIN),"evaluation_weeks":list(TEST),"n_sims":n_sims,
            "selected_on_2025_only":chosen,"training":training,"evaluation":evaluation,
            "training_skips":train_issues,"evaluation_skips":eval_issues,
            "checks":checks,"retrospective_pass":all(checks.values()),"production_gate":"LOCKED",
            "limitations":["Retrospective previously examined periods, not prospective validation",
             "Reconstructed prior-usage player pool, no frozen injury data or salaries",
             "Matched appearing players may bias player-level errors; team audit includes all modeled target allocations",
             "OTHER is an aggregate residual, not identified individual players or a separate throwaway scoring model",
             "Identical seeds, not identical random-number sequences across variants; partial DK scoring"]}
    return report,artifacts

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--n-sims",type=int,default=400)
    p.add_argument("--out-dir",default="nfl_joint_target_ab")
    a=p.parse_args()
    if not 100<=a.n_sims<=10000: p.error("n-sims must be 100..10000")
    schedules,source=load_schedule()
    report,artifacts=run(fetch_weekly([2024,2025,2026]),schedules,fetch_snap_counts([2025,2026]),a.n_sims)
    report["schedule_source"]=source
    dest=Path(a.out_dir);dest.mkdir(parents=True,exist_ok=True)
    (dest/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    for k,v in artifacts.items(): v.to_csv(dest/f"{k}.csv",index=False)
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)

if __name__=="__main__": main()
