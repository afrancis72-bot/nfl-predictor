"""Learn which pregame feature families add predictive value.
Choose feature families per position using ONLY 2024 validation;
2025 and 2026 are previously viewed retrospective diagnostic seasons.
No deployment or DFS profitability claims.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from ai2_nfl_learning_engine import feature_columns,POS

def run(panel,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    allfields=feature_columns(panel)
    market={"spread","game_total","implied_points","home","indoor"}
    groups={
        "player_history":[c for c in allfields if c not in market and not c.startswith(("defense_allowed_","team_prior_"))],
        "player_plus_matchup":[c for c in allfields if c not in market],
        "player_plus_market":[c for c in allfields if not c.startswith(("defense_allowed_","team_prior_"))],
        "all":allfields,
        "all_without_snap":[c for c in allfields if "offense_snap" not in c and "offense_pct" not in c],
        "season_only":[c for c in allfields if not c.startswith(("last3_","last5_","last8_"))],
    }
    opts=dict(max_iter=70,max_depth=3,min_samples_leaf=35,l2_regularization=2.,early_stopping=False,random_state=17)
    def fit(t,p,cols,target):
        t=t[t[target].notna()]
        if target=="actual_td_game":
            m=HistGradientBoostingClassifier(**opts).fit(t[cols],t[target].astype(int))
            return m.predict_proba(p[cols])[:,1]
        m=HistGradientBoostingRegressor(loss="quantile",quantile=.5,**opts).fit(t[cols],t[target])
        return m.predict(p[cols])
    targets={"total":"actual_dk","non_td":"actual_non_td_dk","td_probability":"actual_td_game"}
    baselines={"total":"history_dk_median","non_td":"season_non_td_dk","td_probability":"season_td_game"}
    def loss(p,y,target):
        return float(np.mean((p-y)**2 if target=="actual_td_game" else np.abs(p-y)))
    diagnostics=[];predictions=[];chosen={}
    for pos in POS:
        data=panel[panel.position.eq(pos)].copy()
        train=data[data.season<=2023];val=data[data.season.eq(2024)]
        for name,target in targets.items():
            v=val[val[target].notna()].copy()
            scores={}
            for family,cols in groups.items():
                yhat=fit(train,v,cols,target)
                scores[family]=loss(yhat,v[target].to_numpy(),target)
                diagnostics.append(dict(position=pos,target=name,family=family,validation_loss=scores[family],n=len(v)))
            best=min(scores,key=scores.get)
            chosen[pos+"_"+name]=best
            print("FEATURE_SELECTION",pos,name,best,scores,flush=True)
            # Always keep historical baseline and original full-feature model
            # as explicit controls; never select using these later results.
            for year in (2025,2026):
                t=data[data.season.lt(year)]
                p=data[data.season.eq(year)].copy()
                p["prediction"]=fit(t,p,groups[best],target)
                p["full_feature_control"]=fit(t,p,groups["all"],target)
                p["historical_control"]=p[baselines[name]]
                p["outcome"]=p[target]
                p["target"]=name;p["family"]=best
                predictions.append(p[["season","week","name","team","position","target","family","prediction","full_feature_control","historical_control","outcome","season_dk","season_td_game","season_targets","role_volume"]])
    pred=pd.concat(predictions,ignore_index=True)
    pred.to_csv(out/"feature_family_predictions.csv",index=False)
    pd.DataFrame(diagnostics).to_csv(out/"feature_family_validation.csv",index=False)
    metrics=[]
    for (year,pos,target),g in pred.groupby(["season","position","target"]):
        q=g.dropna(subset=["outcome","prediction","historical_control","full_feature_control"])
        for cohort,a in [("all",q),("history_10plus",q[q.season_dk>=10]),("low_volume_no_td",q[(q.role_volume<=4)&(q.season_td_game==0)])]:
            if len(a)<10:continue
            y=a.outcome.to_numpy()
            metrics.append(dict(season=int(year),position=pos,target=target,cohort=cohort,n=len(a),selected=loss(a.prediction,y,targets[target]),full=loss(a.full_feature_control,y,targets[target]),historical=loss(a.historical_control,y,targets[target])))
    pd.DataFrame(metrics).to_csv(out/"feature_family_metrics.csv",index=False)
    (out/"feature_family_report.json").write_text(json.dumps({"selection":chosen,"metrics":metrics,"limitations":["Retrospective diagnostic; 2025 and 2026 have already been reviewed.","No causal claim from feature-family comparison.","Missing participation and emerging players remain unresolved.","No promotion or lineup testing."]},indent=2))
    print("FEATURE_DIAGNOSTICS_COMPLETE",flush=True)

if __name__=="__main__":
    from props_data import fetch_weekly
    from ai2_nfl_snap_roles import fetch_snap_counts
    from ai2_nfl_game_market import fetch_schedule_lines
    from ai2_nfl_learning_engine import assemble
    years=list(range(2021,2027))
    panel=assemble(fetch_weekly(years),fetch_snap_counts(years),fetch_schedule_lines(),years)
    run(panel,"historical_learning_diagnostics")
