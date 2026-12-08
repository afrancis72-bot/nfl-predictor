"""Paired historical PBP context ablation, no deployment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier
from ai2_nfl_learning_engine import assemble,feature_columns,POS
from ai2_nfl_learning_context import read_pbp_weekly,add_context
from props_data import fetch_weekly
from ai2_nfl_snap_roles import fetch_snap_counts
from ai2_nfl_game_market import fetch_schedule_lines

def run():
    years=list(range(2021,2027))
    h=fetch_weekly(years)
    panel=assemble(h,fetch_snap_counts(years),fetch_schedule_lines(),years)
    players,teams=read_pbp_weekly(years)
    x=add_context(panel,h,players,teams)
    out=Path("historical_context_results");out.mkdir(exist_ok=True)
    base=feature_columns(panel);ctx=[c for c in x if c.startswith("context_pbp")]
    opts=dict(max_iter=70,max_depth=3,min_samples_leaf=35,l2_regularization=2.,early_stopping=False,random_state=17)
    metrics=[];preds=[]
    for year in (2024,2025,2026):
        for pos in POS:
            train=x[x.position.eq(pos)&x.season.lt(year)]
            test=x[x.position.eq(pos)&x.season.eq(year)].copy()
            for target in ("actual_dk","actual_non_td_dk","actual_td_game","actual_targets","actual_carries","actual_receiving_yards","actual_receiving_tds","actual_rushing_tds"):
                if pos=="QB" and target in ("actual_targets","actual_receiving_yards","actual_receiving_tds"):continue
                if pos=="TE" and target in ("actual_carries","actual_rushing_tds"):continue
                t=train[train[target].notna()]
                if len(t)<200:continue
                if target=="actual_td_game" and t[target].nunique()<2:continue
                p=test[["season","week","name","team","position","season_dk","season_td_game","role_volume","context_pbp_covered",target]+[c for c in ctx if c!="context_pbp_covered"]].copy()
                p=p.rename(columns={target:"actual"});p["target"]=target
                for label,cols in [("control",base),("context",base+ctx)]:
                    if target=="actual_td_game":
                        m=HistGradientBoostingClassifier(**opts).fit(t[cols],t[target].astype(int))
                        p[label]=m.predict_proba(test[cols])[:,1]
                    else:
                        m=HistGradientBoostingRegressor(loss="quantile",quantile=.5,**opts).fit(t[cols],t[target])
                        p[label]=m.predict(test[cols])
                preds.append(p)
                q=p.dropna(subset=["actual","control","context"])
                for cohort,a in [("all",q),("covered",q[q.context_pbp_covered==1]),("history_10plus",q[q.season_dk>=10]),("low_volume_no_td",q[(q.role_volume<=4)&q.season_td_game.eq(0)])]:
                    if len(a)<10:continue
                    def score(v):
                        e=a[v]-a.actual
                        return float((e**2).mean() if target=="actual_td_game" else e.abs().mean())
                    metrics.append(dict(year=year,position=pos,target=target,cohort=cohort,n=len(a),control=score("control"),context=score("context")))
            print("CONTEXT_DONE",year,pos,flush=True)
    pd.concat(preds,ignore_index=True).to_csv(out/"context_predictions.csv",index=False)
    pd.DataFrame(metrics).to_csv(out/"context_metrics.csv",index=False)
    report={"coverage":x.groupby("season").context_pbp_covered.agg(["size","sum"]).to_dict("index"),"metrics":metrics,
        "limitations":["PBP team-game denominator is based on completed past games; missing player identities remain unknown.",
          "End-zone target is a proxy inferred from air yards and distance to goal.",
          "Historical injury, late news and current-week availability are not included.",
          "2024–2026 retrospective diagnostic seasons already examined; no untouched prospective test or promotion.",
          "Scores are partial offensive DK; individual statistical medians are not joint game simulations."]}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("CONTEXT_BENCHMARK_COMPLETE",flush=True)
if __name__=="__main__":run()
