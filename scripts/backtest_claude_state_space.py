"""Real-data diagnostic for Claude's state-space engine.
Historical universe is constructed from earlier appearances ONLY, not current outcomes.
No claim of complete pregame rosters, injury probabilities, full DK or market edge.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from props_data import fetch_weekly,clean_weekly
from ai2_nfl_snap_roles import fetch_snap_counts
from ai2_nfl_game_market import fetch_schedule_lines
from ai2_nfl_learning_engine import observed_games,schedule_context
from ai2_nfl_auto_baselines import _norm_name
from ai2_nfl_matchups import canonical_team
from research import claude_nfl_engine_conserved as eng

def make_panel(raw,snaps,schedule):
    h=clean_weekly(raw)
    h["name"]=h.player_name.map(_norm_name)
    h["team"]=h.recent_team.map(canonical_team)
    h["position"]=h.position.str.upper()
    key=["season","week","team","name","position"]
    h=h.drop_duplicates(key,keep=False)
    if "player_id" not in h:raise ValueError("Stable GSIS identity required")
    # Team totals from all actual weekly stats (including QB carries), never from
    # the limited forecast universe. Used for historical labels, not predictors.
    totals=h.groupby(["season","week","team"])[["targets","carries"]].sum(min_count=1).rename(columns={"targets":"team_targets","carries":"team_carries"}).reset_index()
    obs=observed_games(raw,snaps)
    ids=h[key+["player_id"]].dropna(subset=["player_id"])
    obs=obs.merge(ids,on=key,how="left",validate="one_to_one")
    ctx=schedule_context(schedule)
    fields={"receiving_yards":"rec_yards","receiving_tds":"rec_td","rushing_yards":"rush_yards","rushing_tds":"rush_td"}
    label_cols=["targets","receptions","receiving_yards","receiving_tds","carries","rushing_yards","rushing_tds"]
    frames=[]
    for (year,week),g in ctx.groupby(["season","week"],sort=True):
        if year<2021:continue
        prior=obs[(obs.season<year)|((obs.season==year)&(obs.week<week))]
        current=prior[prior.season.eq(year)&prior.week.ge(week-3)]
        current=current[current.position.isin(eng.POSITIONS)&current.player_id.notna()]
        if current.empty:continue
        current=current.sort_values("week").drop_duplicates("player_id",keep="last")
        # Estimate depth from prior observed role, not final depth chart.
        # Include all observed recent players; absence is unresolved, not an OUT label.
        recent=prior[prior.season.eq(year)&prior.week.ge(week-3)&prior.position.isin(eng.POSITIONS)]
        av=recent.groupby(["name","team","position"])[["targets","carries"]].mean().reset_index()
        p=current[["name","team","position","player_id"]].merge(av,on=["name","team","position"],how="left")
        p["role"]=np.where(p.position.eq("RB"),p.targets.fillna(0)+p.carries.fillna(0),p.targets.fillna(0))
        p=p.sort_values(["team","position","role","name"],ascending=[True,True,False,True])
        p["depth_rank"]=p.groupby(["team","position"]).cumcount()+1
        p=p.drop(columns=["targets","carries","role"])
        p=p.merge(g[["team","opponent","game","spread","implied_points"]],on="team",how="inner",validate="many_to_one")
        p["season"]=year;p["week"]=week
        p=p.rename(columns={"opponent":"opp","game":"game_id","implied_points":"implied_total"})
        p=p[p.implied_total.gt(0)&p.spread.notna()]
        # No historical timestamped availability source; neutral conditional forecast.
        p["active_prob"]=1.
        actual=obs[(obs.season==year)&(obs.week==week)][["name","team","position"]+label_cols].copy()
        actual=actual.drop_duplicates(["name","team","position"],keep=False)
        actual["played"]=1.
        p=p.merge(actual,on=["name","team","position"],how="left",validate="many_to_one")
        p=p.merge(totals,on=["season","week","team"],how="left",validate="many_to_one")
        p=p.rename(columns=fields)
        p=p.dropna(subset=["team_targets","team_carries"])
        # Unknown participation remains unknown. A confirmed snap-only zero is kept.
        invalid=p[["targets","receptions","rec_yards","rec_td","carries","rush_yards","rush_td"]].isna().any(axis=1)|(p.receptions>p.targets)|(p.rec_td>p.receptions)|(p.rush_td>p.carries)|(p.targets>p.team_targets)|(p.carries>p.team_carries)
        p.loc[invalid,"played"]=np.nan
        p.loc[invalid,["targets","receptions","rec_yards","rec_td","carries","rush_yards","rush_td"]]=np.nan
        frames.append(p)
    if not frames:raise ValueError("No eligible historical player games")
    df=pd.concat(frames,ignore_index=True)
    if df.duplicated(["season","week","player_id"]).any():raise ValueError("Duplicate player-week")
    return df

def main():
    years=range(2021,2027)
    out=Path("claude_real_history");out.mkdir(exist_ok=True)
    panel=make_panel(fetch_weekly(years),fetch_snap_counts(years),fetch_schedule_lines())
    panel.to_csv(out/"historical_panel.csv",index=False)
    coverage=panel.groupby("season").played.agg(["size","count"])
    print("CLAUDE_COVERAGE",coverage.to_json(),flush=True)
    # Test 2024, 2025, 2026 as already-reviewed diagnostic seasons.
    preds,fit=eng.walk_forward(panel,[2024,2025,2026],n_sims=1000,maxiter=500)
    preds.to_csv(out/"predictions.csv",index=False)
    scored=preds[preds.actual.notna()].copy()
    report={"scope":"RB/WR/TE only; partial DK; recent prior-observed universe, no verified historical roster or availability; closing odds proxy; retrospective diagnostics; unresolved outcomes excluded.","coverage":coverage.to_dict("index"),"seasons":{}}
    for year,g in scored.groupby("season"):
        ranks=eng.rank_skill(g)
        cal=eng.calibration(g)
        attr=eng.component_attribution(g)
        attr.to_csv(out/f"attribution_{year}.csv",index=False)
        report["seasons"][int(year)]={"n":len(g),"live_mae":float(g.ae_model.mean()),"frozen_mae":float(g.ae_frozen.mean()),"baseline_mae":float(g.ae_baseline.mean()),"live_crps":float(g.crps.mean()),"frozen_crps":float(g.crps_frozen.mean()),"learning_ci":eng.block_bootstrap_diff(g,"crps","crps_frozen"),"baseline_ci":eng.block_bootstrap_diff(g,"ae_model","ae_baseline"),"calibration":{"coverage_80":cal["coverage_80"],"pit_deciles":cal["pit_deciles"].tolist()},"rank":ranks[["r_model","r_comp"]].mean().to_dict(),"attribution":attr[[f"attr_{x}" for x in eng.GROUPS]].mean().to_dict(),"residual":eng.residual_signal_test(g),"params":vars(fit[year]["params"])}
    # Poison future labels while keeping pregame information fixed.
    last=fit[2026]
    testweek=int(panel.loc[panel.season.eq(2026),"week"].median())
    report["future_poison_test"]=eng.future_poison_test(panel,2026,testweek,last["priors"],last["params"])
    (out/"report.json").write_text(json.dumps(report,indent=2,default=str))
    print("CLAUDE_REAL_REPORT",json.dumps(report,default=str),flush=True)
if __name__=="__main__":main()
