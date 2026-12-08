"""Outcome-first chronological memory benchmark; independent of legacy simulator.
Test whether preserving the order of past games improves predictive relationships.
All 2025/26 results are retrospective diagnostics, not untouched holdouts.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from ai2_nfl_learning_engine import assemble,observed_games,feature_columns,POS
from props_data import fetch_weekly
from ai2_nfl_snap_roles import fetch_snap_counts
from ai2_nfl_game_market import fetch_schedule_lines

MEMORY_STATS=["dk","non_td_dk","td_game","targets","receptions","receiving_yards",
              "carries","rushing_yards","attempts","passing_yards","offense_pct"]
def memory_features(panel,history):
    frames=[]
    for (season,week),x in panel.groupby(["season","week"],sort=True):
        # Never look at current or later results, even if the raw ledger contains them.
        h=history[(history.season<season)|((history.season==season)&(history.week<week))]
        h=h[h.season>=season-1].sort_values(["season","week"]).copy()
        h=h[h.season.eq(season)]
        z=x.copy()
        z["memory_week"]=int(week)
        # Explicit elapsed week slots preserve byes/missing participation as unknown.
        # A recorded zero remains zero. No current-week results enter any slot.
        for lag in range(1,18):
            t=h[h.week.eq(week-lag)][["name","team","position"]+MEMORY_STATS].copy()
            t=t.drop_duplicates(["name","team","position"],keep=False)
            t["observed"]=1.
            t=t.rename(columns={k:f"memory_lag{lag}_{k}" for k in MEMORY_STATS+["observed"]})
            z=z.merge(t,on=["name","team","position"],how="left",validate="many_to_one")
        # Explicit pregame target season, kept for audit; numeric calendar year is
        # NOT extrapolated as a performance predictor (unseen future years).
        z["memory_observed_weeks"]=z[[f"memory_lag{i}_observed" for i in range(1,18)]].sum(axis=1,min_count=1)
        frames.append(z)
    return pd.concat(frames,ignore_index=True)

def fit(train,test,cols,weight_recent=False):
    if train[["season","week"]].apply(tuple,axis=1).max()>=test[["season","week"]].apply(tuple,axis=1).min():
        raise ValueError("Training contains current/future games")
    out=[]
    for pos in POS:
        t=train[train.position.eq(pos)&train.actual_dk.notna()]
        p=test[test.position.eq(pos)].copy()
        if p.empty:continue
        if len(t)<200:raise ValueError("Insufficient training")
        w=None
        if weight_recent:
            # Candidate weighting, tested rather than assumed beneficial.
            age=18*(int(p.season.min())-t.season)+int(p.week.min())-t.week
            w=np.power(.5,np.maximum(age,0)/18.)
        for label,target in [("median","actual_dk"),("non_td","actual_non_td_dk")]:
            mask=t[target].notna()
            m=HistGradientBoostingRegressor(loss="quantile",quantile=.5,max_iter=70,max_depth=3,
                min_samples_leaf=35,l2_regularization=2.,early_stopping=False,random_state=17)
            m.fit(t.loc[mask,cols],t.loc[mask,target],sample_weight=None if w is None else w[mask])
            p[label]=m.predict(p[cols])
        out.append(p[["season","week","name","team","position","actual_dk","actual_non_td_dk","season_dk","median","non_td"]])
    return pd.concat(out,ignore_index=True)

def metrics(p):
    q=p[p.actual_dk.notna()].copy()
    e=q["median"]-q.actual_dk
    return {"n":len(q),"mae":float(e.abs().mean()),"bias":float(e.mean()),
        "within5":float((e.abs()<=5).mean()),
        "non_td_mae":float((q.non_td-q.actual_non_td_dk).abs().mean()),
        "rank":float(q.groupby(["week","position"]).apply(lambda a:a["median"].corr(a.actual_dk,method="spearman"),include_groups=False).mean())}
def run():
    years=list(range(2021,2027))
    h=fetch_weekly(years);s=fetch_snap_counts(years)
    panel=assemble(h,s,fetch_schedule_lines(),years)
    x=memory_features(panel,observed_games(h,s))
    base=feature_columns(panel)
    mem=[c for c in x if c.startswith("memory_")]
    configs={"summary":(base,False),"sequence":(base+mem,False),"sequence_recency":(base+mem,True)}
    out=Path("nfl_memory_results");out.mkdir(exist_ok=True)
    report={"validation":{},"weeks":[],"limits":["Incomplete roster coverage, weeks 1-3 excluded, partial offensive DK, missing injury/news inputs.","Season explicitly controls historical cutoff; week number is a feature; season year is an audit key.","Prior game sequence is preserved by elapsed week, missing slots remain unknown.","2025/26 already viewed; no production deployment."]}
    val=x[x.season==2024];train=x[x.season<=2023]
    for name,(cols,w) in configs.items():
        p=fit(train,val,cols,w);report["validation"][name]=metrics(p)
    print("MEMORY_VALIDATION",json.dumps(report["validation"]),flush=True)
    # Choose a candidate exclusively on 2024 outcomes, no later model selection.
    chosen=min(report["validation"],key=lambda k:report["validation"][k]["mae"])
    report["selected"]=chosen;cols,w=configs[chosen]
    predictions=[]
    for season in (2025,2026):
        target=x[x.season.eq(season)]
        control=fit(x[x.season.lt(season)],target,base)
        fixed=fit(x[x.season.lt(season)],target,cols,w)
        for week in sorted(target.week.unique()):
            test=target[target.week.eq(week)]
            train=x[(x.season<season)|((x.season==season)&x.week.lt(week))]
            rolling=fit(train,test,cols,w)
            versions={"summary_fixed":control[control.week.eq(week)],"selected_fixed":fixed[fixed.week.eq(week)],"selected_weekly":rolling}
            for name,p in versions.items():
                p=p.copy();p["model"]=name;predictions.append(p)
                report["weeks"].append({"season":season,"week":int(week),"model":name,"all":metrics(p),"core10plus":metrics(p[p.season_dk>=10])})
            print("MEMORY_WEEK",season,int(week),flush=True)
    p=pd.concat(predictions,ignore_index=True);p.to_csv(out/"predictions.csv",index=False)
    report["aggregate"]=[{"season":int(y),"model":m,"all":metrics(g),"core10plus":metrics(g[g.season_dk>=10])} for (y,m),g in p.groupby(["season","model"])]
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("MEMORY_REPORT",json.dumps(report["aggregate"]),flush=True)
if __name__=="__main__":run()
