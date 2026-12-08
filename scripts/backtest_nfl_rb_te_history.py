"""Expanded receiver diagnostics and one-change-at-a-time ablations.

Research only. Weeks 6-9 and 10-13 were already accessible when designed,
so neither is an untouched holdout. No model selection is deployed here.
"""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from props_data import fetch_weekly
from ai2_nfl_snap_roles import fetch_snap_counts
from scripts.backtest_nfl_player_dk_means import GAMES_SOURCE,evaluate
from scripts.backtest_nfl_rebuild_comparison import KEYS,metrics

MODES={
    "market_defense":dict(other_yard_strength=.7,role_defense_strength=1.,historical_target_strength=1.),
    "rb_history":dict(other_yard_strength=.7,role_defense_strength=1.,historical_target_strength=1.,historical_target_positions=("WR","RB"),historical_carry_strength=1.),
    "te_history":dict(other_yard_strength=.7,role_defense_strength=1.,historical_target_strength=1.,historical_target_positions=("WR","TE")),
    "rb_te_half_carries":dict(other_yard_strength=.7,role_defense_strength=1.,historical_target_strength=1.,historical_target_positions=("WR","RB","TE"),historical_carry_strength=.5),
    "rb_te_full":dict(other_yard_strength=.7,role_defense_strength=1.,historical_target_strength=1.,historical_target_positions=("WR","RB","TE"),historical_carry_strength=1.),
}
STATS=("targets","receptions","receiving_yards","receiving_tds")

def run_variant(label,weeks,out):
    h=fetch_weekly([2025,2026]);s=pd.read_csv(GAMES_SOURCE);snap=fetch_snap_counts([2026])
    cov=[]
    rows,errors=evaluate(h,s,snap,2026,weeks,games_per_week=None,n_sims=320,
        rebuild=True,market_weight=.75,historical_spreads=True,draft_personnel=True,
        receiver_diagnostics=True,coverage_rows=cov,**MODES[label])
    if rows.empty: raise ValueError(f"No results: {label} {errors[:5]}")
    if rows.duplicated(KEYS).any(): raise ValueError("Duplicate player forecasts")
    out.mkdir(parents=True,exist_ok=True)
    rows.to_csv(out/"predictions.csv",index=False)
    (out/"coverage.json").write_text(json.dumps(dict(mode=label,weeks=weeks,errors=errors,games=cov),allow_nan=False))
    print("VARIANT",label,weeks,"matched",len(rows),"games",len(cov),"errors",errors,flush=True)

def stat_summary(g,stat):
    x=g[["actual_"+stat,"sim_"+stat,"prior_"+stat]].dropna()
    if x.empty:return {"n":0}
    a=x["actual_"+stat];p=x["sim_"+stat];h=x["prior_"+stat]
    return {"n":len(x),"actual":round(float(a.mean()),3),"forecast":round(float(p.mean()),3),
            "historical":round(float(h.mean()),3),"bias":round(float((p-a).mean()),3),
            "mae":round(float((p-a).abs().mean()),3),"historical_mae":round(float((h-a).abs().mean()),3)}

def aggregate(root,out):
    datasets={};coverage={}
    for label in MODES:
        dirs=sorted(root.glob(label+"-*"))
        if len(dirs)!=2: raise ValueError(f"Expected both four-week windows for {label}; found {len(dirs)}")
        frames=[pd.read_csv(d/"predictions.csv") for d in dirs]
        x=pd.concat(frames,ignore_index=True)
        if x.duplicated(KEYS).any():raise ValueError("Duplicate player-game")
        datasets[label]=x
        coverage[label]=[json.loads((d/"coverage.json").read_text()) for d in dirs]
    common=datasets["market_defense"][KEYS].copy()
    for x in datasets.values(): common=common.merge(x[KEYS],on=KEYS,validate="one_to_one")
    if common.empty:raise ValueError("No matched common sample")
    reference=common.merge(datasets["market_defense"],on=KEYS,validate="one_to_one")
    baseline=reference.rename(columns={"history_mean_partial_dk":"historical_rates"})
    def slices(x):
        return {"all":x,"wr":x[x.position=="WR"],"qb":x[x.position=="QB"],
                "rb":x[x.position=="RB"],"te":x[x.position=="TE"],
                "wr1":x[x.wr_role=="WR1"],"wr2":x[x.wr_role=="WR2"],"wr3":x[x.wr_role=="WR3"]}
    def grade(x,col):
        return {k:metrics(g,col) for k,g in slices(x).items() if len(g)}
    report={"weeks":list(range(6,14)),"matched_common":len(common),
            "common_games":len(common[["week","game"]].drop_duplicates()),
            "historical_baseline":grade(baseline,"historical_rates"),"variants":{},
            "coverage":coverage,"limitations":["Retrospective prior-week pools, partial offensive DK scoring only; no official salary/injury snapshots.",
                "Closing lines are pregame proxies, not frozen original quotes. Variants are fixed research hypotheses, not independent proof.",
                "Actual omitted high scorers are listed in coverage. The comparison uses only common matched player-games."]}
    for label,x in datasets.items():
        x=common.merge(x,on=KEYS,validate="one_to_one")
        if not np.allclose(x.actual_partial_dk,reference.actual_partial_dk):
            raise ValueError("Actual scoring mismatch")
        x=x.rename(columns={"simulated_mean_dk":"forecast","simulated_p90_dk":"forecast_p90"})
        wr=x[x.position=="WR"]
        report["variants"][label]={"all_period":grade(x,"forecast"),
            "weeks_6_9":grade(x[x.week<=9],"forecast"),"weeks_10_13":grade(x[x.week>=10],"forecast"),
            "receiving_stats":{role:{s:stat_summary(g,s) for s in (STATS+("carries","rushing_yards","rushing_tds") if role=="all_rb" else STATS)}
                for role,g in {"all_wr":wr,"all_rb":x[x.position=="RB"],"all_te":x[x.position=="TE"],**{z:wr[wr.wr_role==z] for z in ("WR1","WR2","WR3")}}.items() if len(g)}}
    out.mkdir(parents=True,exist_ok=True)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={k:v for k,v in report.items() if k!="coverage"}
    print("RECEIVER_REBUILD_REPORT_BEGIN",flush=True)
    print(json.dumps(compact,allow_nan=False),flush=True)
    print("RECEIVER_REBUILD_REPORT_END",flush=True)
    for label,parts in coverage.items():
        print("COVERAGE",label,json.dumps({"games":sum(len(p["games"]) for p in parts),
            "projected":sum(g["projected"] for p in parts for g in p["games"]),
            "matched":len(datasets[label]),"omitted_15plus":sum(len(g["omitted_actual_high_scorers"]) for p in parts for g in p["games"]),
            "skipped":sum(len(p["errors"]) for p in parts)}),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=MODES);p.add_argument("--start",type=int);p.add_argument("--root",default="receiver_inputs");p.add_argument("--out",required=True)
    a=p.parse_args()
    if a.mode: run_variant(a.mode,list(range(a.start,a.start+4)),Path(a.out))
    else: aggregate(Path(a.root),Path(a.out))
