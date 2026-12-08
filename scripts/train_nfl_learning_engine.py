"""Train historical learning model; test frozen and weekly retraining.
No legacy engine, no forecast deployment, no contest ROI.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from props_data import fetch_weekly
from ai2_nfl_snap_roles import fetch_snap_counts
from ai2_nfl_game_market import fetch_schedule_lines
from ai2_nfl_learning_engine import assemble,fit_and_predict,grade,feature_columns

OUT=Path("historical_learning_results");OUT.mkdir(exist_ok=True)
years=list(range(2021,2027))
data=assemble(fetch_weekly(years),fetch_snap_counts(years),fetch_schedule_lines(),years)
data.to_csv(OUT/"feature_outcome_panel.csv",index=False)
print("LEARNING_PANEL",data.groupby("season").actual_dk.agg(["size","count"]).to_json(),flush=True)
train=data[data.season<=2023];valid=data[data.season==2024]
test=data[data.season==2025];forward=data[data.season==2026]
candidates=[dict(max_iter=70,depth=3),dict(max_iter=110,depth=5)]
report={"scope":"Offensive player-game partial DK, conditional on recorded participation; no DST or contest ROI.",
        "limitations":["Predicted universe uses players observed in previous three weeks, so first appearances and long absences are not covered.",
          "Weeks 1–3 excluded because current-season role history is sparse.",
          "Pregame closing market proxy; historical injury/news, routes, redzone and salaries are not yet connected.",
          "2025 is not used for model selection in this run, but is historical and not a prospective guarantee.",
          "Individual stat models are marginal estimates, not yet a jointly reconciled game distribution.",
          "Retraining is evaluated chronologically; nothing is automatically promoted to production."],
        "feature_fields":feature_columns(train),"validation":[]}
for config in candidates:
    p=fit_and_predict(train,valid,stat_models=False,**config)
    g=grade(p)
    report["validation"].append({"config":config,"metrics":g})
    print("VALIDATION",json.dumps({"config":config,"all":g["ALL"]},default=str),flush=True)
# Choose on validation only; 2025 stays untouched by this choice.
best=min(report["validation"],key=lambda v:v["metrics"]["ALL"]["learned_p50"]["mae"])["config"]
report["selected_config"]=best
frozen=fit_and_predict(data[data.season<=2024],test,**best)
frozen.to_csv(OUT/"2025_independent_predictions.csv",index=False)
report["2025_test"]=grade(frozen)
print("LEARNING_2025",json.dumps(report["2025_test"],default=str),flush=True)
fixed=fit_and_predict(data[data.season<=2025],forward,stat_models=False,**best)
fixed.to_csv(OUT/"2026_fixed_predictions.csv",index=False)
rolling=[]
for week in sorted(forward.week.unique()):
    prev=data[(data.season<2026)|((data.season==2026)&(data.week<week))]
    p=fit_and_predict(prev,forward[forward.week==week],stat_models=False,**best)
    rolling.append(p)
    print("WALK_FORWARD_WEEK",int(week),len(p),flush=True)
roll=pd.concat(rolling,ignore_index=True)
roll.to_csv(OUT/"2026_weekly_predictions.csv",index=False)
report["2026_fixed"]=grade(fixed);report["2026_weekly"]=grade(roll)
# Explicit residual analysis of pregame identifiable segments; no current-week
# outcomes enter segment membership. This flags systematic associations,
# not causal proof. Use only earlier weeks to estimate potential corrections.
def segment(x):
    z=x.copy()
    z["volume_band"]=pd.cut(z.role_volume,[-np.inf,2,4,8,16,np.inf],labels=["0-2","2-4","4-8","8-16","16+"],include_lowest=True).astype(str)
    z["history_td_band"]=pd.cut(z.season_td_game,[-np.inf,0,.15,.4,np.inf],labels=["none","low","medium","high"],include_lowest=True).astype(str)
    z["residual"]=z.actual_dk-z.learned_p50
    return z
hist=segment(frozen)
roll=segment(roll)
# Residual correction model is learned on prior out-of-sample forecasts, not
# in-sample fit residuals. Compare against uncorrected weekly predictions.
from sklearn.ensemble import HistGradientBoostingRegressor
corrected=[]
for week in sorted(roll.week.unique()):
    past=pd.concat([hist,roll[roll.week<week]],ignore_index=True)
    past=past[past.actual_dk.notna()&past.residual.notna()]
    cur=roll[roll.week==week].copy()
    fields=feature_columns(data)+["learned_p50","td_probability"]
    cur["residual_correction"]=0.
    for pos in ("QB","RB","WR","TE"):
        t=past[past.position==pos];mask=cur.position==pos
        if len(t)<200 or not mask.any():continue
        m=HistGradientBoostingRegressor(loss="absolute_error",max_depth=2,max_iter=50,min_samples_leaf=70,l2_regularization=5.,early_stopping=False,random_state=17)
        m.fit(t[fields],t.residual)
        cur.loc[mask,"residual_correction"]=m.predict(cur.loc[mask,fields])
    cur["original_learned_p50"]=cur.learned_p50
    cur["learned_p50"]=cur.learned_p50+cur.residual_correction
    # This correction is median-only; do not claim tail improvements.
    corrected.append(cur)
corr=pd.concat(corrected,ignore_index=True)
corr.to_csv(OUT/"2026_residual_learning_predictions.csv",index=False)
report["2026_residual_median"]={k:v["learned_p50"] for k,v in grade(corr).items()}
segments=roll[roll.actual_dk.notna()].groupby(["position","volume_band","history_td_band"],observed=True).residual.agg(["size","mean","median"]).reset_index()
segments=segments[segments["size"]>=30].sort_values("mean")
segments.to_csv(OUT/"systematic_error_segments.csv",index=False)
report["systematic_errors"]=segments.to_dict("records")
(OUT/"report.json").write_text(json.dumps(report,indent=2,default=str))
print("LEARNING_FINAL_REPORT_BEGIN",flush=True)
print(json.dumps(report,default=str),flush=True)
print("LEARNING_FINAL_REPORT_END",flush=True)
