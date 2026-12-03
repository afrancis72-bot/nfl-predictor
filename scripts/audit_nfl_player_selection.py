"""Audit player selection using frozen six-season replay artifacts, without resimulation.

Research only: all completed game days grouped by season/week/position;
matched player-game rows, not a historical DraftKings slate or full player pool.
No salary, ownership, injury, contest-return or profitability claims.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd

YEARS=(2021,2022,2023,2024,2025,2026)
ARMS=("neutral","workload","conversion","both")
KEYS=["season","week","game","player","team","position"]
GROUP=["season","week","position"]
ACT="actual_partial_dk"
HIST="history_mean_partial_dk"
MEAN="simulated_mean_dk"
P90="simulated_p90_dk"
# Exact checkout of the successful pull-request replay, not branch head.
SOURCE_COMMIT="79153fddfaa68dcefdc78fc50592f2930652232e"
SOURCE_RUN=47029569624

def load(root):
    frames={a:[] for a in ARMS}; provenance=[]
    for year in YEARS:
        path=Path(root)/f"nfl-multiyear-{year}"
        report=json.loads((path/"results.json").read_text())
        weeks=list(range(4,13 if year==2026 else 19))
        if (report["year"]!=year or report["weeks"]!=weeks or
            report["family"]!="player-distributions" or report["commit"]!=SOURCE_COMMIT
            or report["n_sims"]!=400 or set(report["models"])!=set(ARMS)):
            raise ValueError(f"Unexpected replay provenance {year}: {report.get('commit')}, {report.get('family')}, {report.get('n_sims')}, {report.get('weeks')}")
        provenance.append({"year":year,"commit":report["commit"],
            "scheduled_games":report["models"]["neutral"]["scheduled_completed_games"],
            "simulated_games":report["models"]["neutral"]["simulated_games"]})
        base=None
        for arm in ARMS:
            f=pd.read_csv(path/f"{arm}_scores.csv")
            if not set(KEYS+[ACT,HIST,MEAN,P90]).issubset(f):
                raise ValueError("Missing score columns")
            if (f[KEYS].isna().any().any() or f.duplicated(KEYS).any() or
                not f.season.eq(year).all() or set(f.week)!=set(weeks) or
                not np.isfinite(f[[ACT,HIST,MEAN,P90]].to_numpy(float)).all() or
                len(f)!=report["models"][arm]["vs_simple_history"]["n"]):
                raise ValueError(f"Invalid scored cohort: {year} {arm}")
            f=f.sort_values(KEYS).reset_index(drop=True)
            if base is None: base=f[KEYS+[ACT,HIST]].copy()
            else: pd.testing.assert_frame_equal(base,f[KEYS+[ACT,HIST]],check_exact=False,rtol=1e-10,atol=1e-10)
            frames[arm].append(f)
    return {a:pd.concat(parts,ignore_index=True) for a,parts in frames.items()},provenance

def top(f,score,k):
    return f.sort_values([score,"player","team","game"],ascending=[False,True,True,True]).head(k)

def spearman(a,b):
    x=a.rank(method="average").to_numpy(float); y=b.rank(method="average").to_numpy(float)
    return float(np.corrcoef(x,y)[0,1]) if np.std(x)>0 and np.std(y)>0 else np.nan

def selection_groups(f,arm,score,*,breakout=False):
    """Top quartile and mean rank metrics, equal group weight in summaries."""
    out=[]
    for (year,week,pos),g in f.groupby(GROUP,sort=True):
        if len(g)<4: continue
        g=g.copy()
        target=ACT
        if breakout:
            g["_actual_delta"]=g[ACT]-g[HIST]
            g["_forecast_delta"]=g[score]-g[HIST]
            target="_actual_delta"; score_col="_forecast_delta"
        else: score_col=score
        k=max(1,math.ceil(len(g)/4))
        picked=top(g,score_col,k); best=top(g,target,k)
        actual_ids=set(zip(best.player,best.team,best.game))
        hits=sum(x in actual_ids for x in zip(picked.player,picked.team,picked.game))
        out.append(dict(season=int(year),week=int(week),position=str(pos),model=arm,
            ranking="breakout" if breakout else "production",n=len(g),k=k,
            precision=hits/k,spearman=spearman(g[score_col],g[target]),
            selected_actual_mean=float(picked[ACT].mean()),
            selected_actual_delta=float((picked[ACT]-picked[HIST]).mean()),
            regret=float(best[target].mean()-picked[target].mean())))
    return out

def summarize(g):
    return {"groups":len(g),"player_games":int(g.n.sum()),
        "top_quartile_hit_pct":100*float(g.precision.mean()),
        "rank_spearman":float(g.spearman.mean()) if g.spearman.notna().any() else None,
        "selected_actual_dk":float(g.selected_actual_mean.mean()),
        "selected_actual_above_history":float(g.selected_actual_delta.mean()),
        "top_quartile_regret":float(g.regret.mean())}

def paired_week_ci(g,ref,field):
    keys=GROUP
    p=g.merge(ref,on=keys,validate="one_to_one",suffixes=("_candidate","_baseline"))
    if len(p)!=len(g) or len(p)!=len(ref): raise ValueError("Ranking cohort mismatch")
    p["delta"]=p[field+"_candidate"]-p[field+"_baseline"]
    p=p.dropna(subset=["delta"])
    by=p.groupby(["season","week"]).delta.agg(["sum","count"]).to_numpy(float)
    if len(by)<2: return None
    rng=np.random.default_rng(47029569624)
    ix=rng.integers(0,len(by),size=(2000,len(by)))
    boot=by[ix].sum(axis=1)
    vals=boot[:,0]/boot[:,1]
    factor=100 if field=="precision" else 1
    return {"difference":factor*float(p.delta.mean()),
        "95_ci":[factor*float(z) for z in np.percentile(vals,[2.5,97.5])],
        "week_clusters":len(by)}

def directional(f):
    actual=f[ACT]-f[HIST]; predicted=f[MEAN]-f[HIST]
    # Fixed two-point deadband; no tuning on confirmation seasons.
    up=actual>2; down=actual<-2; call_up=predicted>2; call_down=predicted<-2
    calls=call_up|call_down
    def frac(a,b):
        return float(a.sum()/b.sum()) if b.sum() else None
    return {"n":len(f),"actual_up_pct":100*float(up.mean()),"actual_down_pct":100*float(down.mean()),
        "call_coverage_pct":100*float(calls.mean()),
        "up_precision":frac(up&call_up,call_up),"down_precision":frac(down&call_down,call_down),
        "up_recall":frac(up&call_up,up),"down_recall":frac(down&call_down,down),
        "correct_call_fraction":frac((up&call_up)|(down&call_down),calls),
        "delta_rank_correlation":spearman(predicted,actual) if predicted.nunique()>1 and actual.nunique()>1 else None}

def audit(frames):
    rows=[]
    rows+=selection_groups(frames["neutral"],"history_mean",HIST)
    for arm,f in frames.items():
        rows+=selection_groups(f,arm+"_mean",MEAN)
        rows+=selection_groups(f,arm+"_p90",P90)
        # P90-minus-history ranks potential upside, not a calibrated breakout probability.
        rows+=selection_groups(f,arm+"_mean",MEAN,breakout=True)
        rows+=selection_groups(f,arm+"_p90",P90,breakout=True)
    detail=pd.DataFrame(rows)
    sections={}
    for label,years in (("development",(2021,2022,2023)),("reference",(2024,)),("confirmation",(2025,2026))):
        subset=detail[detail.season.isin(years)]
        summary={}
        for (kind,model),g in subset.groupby(["ranking","model"]):
            reference="history_mean" if kind=="production" and model.endswith("_mean") else (
                "neutral_p90" if model.endswith("_p90") else "neutral_mean")
            ref=subset[(subset.ranking==kind)&(subset.model==reference)]
            s=summarize(g)
            if model!=reference and not ref.empty:
                s["comparison_reference"]=reference
                s["top_hit_difference_pp"]=paired_week_ci(g,ref,"precision")
                s["spearman_difference"]=paired_week_ci(g,ref,"spearman")
            s["by_position"]={str(p):summarize(x) for p,x in g.groupby("position")}
            summary[f"{kind}/{model}"]=s
        sections[label]={"ranking":summary,
            "directional":{a:directional(f[f.season.isin(years)]) for a,f in frames.items()}}
    return sections,detail

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--artifact-dir",required=True)
    p.add_argument("--out-dir",required=True)
    a=p.parse_args()
    frames,provenance=load(a.artifact_dir)
    sections,detail=audit(frames)
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    report={"source_run":SOURCE_RUN,"source_commit":SOURCE_COMMIT,
        "matched_player_games":len(frames["neutral"]),"provenance":provenance,
        "sections":sections,"production_gate":"LOCKED",
        "limitations":["Matched appearances only, not all eligible players.",
            "All completed game days, not actual DraftKings contest slates.",
            "Partial offensive DK points; no DST, historical salaries, ownership or standings.",
            "Equal week-position group weight; deterministic alphabetical tie break; groups with fewer than four excluded.",
            "Breakout means rank of actual above prior historical mean; P90-minus-history is an upside ranking, not a probability.",
            "Historical confirmation is not prospective validation; no candidate promotion from this audit."]}
    (out/"selection_report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    detail.to_csv(out/"selection_groups.csv",index=False)
    # Compact log gives directly readable confirmation and development results.
    for period,s in sections.items():
        print(period,flush=True)
        for model,v in s["ranking"].items():
            print(json.dumps({"model":model,**{k:x for k,x in v.items() if k!="by_position"}},allow_nan=False),flush=True)
        print(json.dumps({"directional":s["directional"]},allow_nan=False),flush=True)
    print("RESEARCH ONLY: production gate remains LOCKED",flush=True)

if __name__=="__main__": main()
