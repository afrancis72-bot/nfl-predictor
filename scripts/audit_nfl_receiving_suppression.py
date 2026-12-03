"""Component-level receiver suppression audit; no model changes or outcome tuning."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import backtest_nfl_contest_replay as r
from ai2_nfl_auto_baselines import _norm_name
from ai2_nfl_matchups import canonical_team

def safe(v):
    try:
        n=float(v)
        return n if np.isfinite(n) else None
    except (TypeError,ValueError): return None

def mean(v):
    return float(np.asarray(v,dtype=float).mean())

def audit(week,hist,schedule,snaps,mode='neutral'):
    r.WEEK=week
    raw,digest=r.fetch(r.SALARY_SOURCES[week]);salary,date=r.parse_salary(raw,r.YEAR,week)
    history=r.included_history(hist,r.YEAR,week)
    rates=r.make_rates(history,r.YEAR,week);env=r.predict_team_environment(history,r.YEAR,week)
    prior_snaps=snaps[(snaps.season<r.YEAR)|((snaps.season==r.YEAR)&(snaps.week<week))]
    snap=r.predict_snap_roles(history,prior_snaps,r.YEAR,week,team_environment=env)
    pool,outs,coverage=r.pregame_pool(salary,rates)
    from ai2_nfl_joint_target_share import pregame_target_profiles
    options={}
    if mode in ("team_volume","both"): options["team_pass_env_weight"]=1.
    if mode in ("other_share","both"): options.update(other_share_profiles=pregame_target_profiles(history,r.YEAR,week,min_games=2),other_share_season=r.YEAR,other_share_week=week)
    players,draws,stats=r.simulate_stat_driven_dfs(pool,rates,n_sims=2000,seed=42,allow_role_proxies=False,
        out_players=outs,injury_presence={},team_environment=env,snap_profiles=snap,**options)
    lookup={(r.norm(z.player),canonical_team(z.team),z.position):z for z in rates.itertuples()}
    rows=[];team_rows=[]
    for t in sorted(pool.TeamAbbrev.unique()):
        opp=stats["__OPPORTUNITY__|"+t]
        pass_base=stats["__TEAM_PASS_BASELINE__|"+t]
        plays=stats["__TEAM_PLAYS__|"+t]
        other=stats["__UNMODELED_TEAMMATES__|"+t]
        ts={"team":t,"historical_selected_qb_attempts":pass_base["selected_qb_attempts_per_game"],
            "historical_team_qb_weighted_attempts":safe(pass_base["historical_qb_attempts_per_game"]),
            "expected_team_attempts":pass_base["pregame_pass_attempt_forecast"],
            "simulated_team_attempts":mean(plays["simulated_pass_attempts"]),
            "historical_omitted_targets":other["unmodeled_recent_historical_targets_pg"],
            "omitted_teammates":other["historical_teammates"],
            "allocated_other_targets":opp["other_target_allocation_budget_pg"],
            "total_target_rate_budget":opp["target_budget_after"],
            "historical_out_targets_removed":opp["removed_targets_pg"],"measured_other_share":stats.get("__MEASURED_OTHER_SHARE__|"+t)}
        team_rows.append(ts)
    tm={z["team"]:z for z in team_rows}
    hist_current=history[history.season.eq(r.YEAR)].copy()
    hist_current["_name"]=hist_current.player_name.map(_norm_name)
    hist_current["_team"]=hist_current.recent_team.map(canonical_team)
    for j,z in enumerate(players.itertuples()):
        if z.Position not in ("WR","TE","RB"):continue
        rr=lookup.get((r.norm(z.Name),z.TeamAbbrev,z.Position)); d=stats.get(z.Name)
        if rr is None or not isinstance(d,dict):continue
        fields={"targets":"targets_pg","receptions":"receptions_pg","receiving_yards":"receiving_yards_pg","receiving_tds":"receiving_tds_pg"}
        comp={}
        for field,key in fields.items():
            a=safe(getattr(rr,key,None));b=mean(d[field]) if field in d else None
            comp[field]={"history":a,"simulated":b,"delta":b-a if a is not None and b is not None else None}
        hc=hist_current[(hist_current["_name"]==_norm_name(z.Name)) & (hist_current["_team"]==z.TeamAbbrev)]
        current={k:safe(pd.to_numeric(hc[k],errors="coerce").mean()) for k in fields if k in hc}
        op=stats["__OPPORTUNITY__|"+z.TeamAbbrev]
        sr=stats["__SNAP_OPPORTUNITY__|"+z.TeamAbbrev]["observed_role_adjustments"]
        snap_detail=[v for v in sr if str(v.get("player",v.get("name","")))==z.Name]
        hist_dk=float(pool.loc[pool.ID.astype(str).eq(str(z.ID)),"history_projection"].iloc[0])
        receiving_delta=sum((comp[k]["delta"] or 0)*w for k,w in (("receptions",1),("receiving_yards",.1),("receiving_tds",6)))
        rows.append({"name":z.Name,"team":z.TeamAbbrev,"position":z.Position,"salary":int(z.Salary),"historical_dk":hist_dk,
            "simulated_dk":mean(draws[:,j]),"p90":float(np.quantile(draws[:,j],.9)),"components":comp,
            "current_season_observations":len(hc),"current_season_means":current,
            "receiving_component_dk_delta":receiving_delta,
            "after_snap_and_redistribution_target_rate":op["active_target_rates_pg"].get(z.Name),
            "snap_detail":snap_detail,"team_context":tm[z.TeamAbbrev]})
    # No actual week data used in diagnostics or forecasts.
    return {"week":week,"mode":mode,"coverage":coverage,"players":rows,"teams":team_rows}

def main():
    hist,schedule,snaps,manifest=r.load_sources(r.YEAR)
    reports=[audit(w,hist,schedule,snaps,m) for w in (3,4) for m in ("neutral","team_volume","other_share","both")]
    # Grade only after all pregame forecasts are built. Match identical
    # observed player rows, never impute missing player appearances.
    actual=r.included_history(hist,r.YEAR,5)
    actual=actual[actual.season.eq(r.YEAR)&actual.week.isin([3,4])].copy()
    actual["_name"]=actual.player_name.map(_norm_name);actual["_team"]=actual.recent_team.map(canonical_team)
    lookup={}
    for z in actual.to_dict("records"):
        k=(int(z["week"]),z["_name"],z["_team"],str(z["position"]).upper())
        lookup.setdefault(k,[]).append(z)
    for a in reports:
        for z in a["players"]:
            m=lookup.get((a["week"],_norm_name(z["name"]),z["team"],z["position"]),[])
            if len(m)!=1:continue
            z["actual_components"]={k:safe(m[0].get(k)) for k in z["components"]}
        cohort=[z for z in a["players"] if z["position"] in ("WR","TE") and z.get("actual_components") and all(v is not None for v in z["actual_components"].values())]
        metrics={}
        for k in ("targets","receptions","receiving_yards","receiving_tds"):
            obs=np.asarray([z["actual_components"][k] for z in cohort]);pred=np.asarray([z["components"][k]["simulated"] for z in cohort])
            metrics[k]={"n":len(obs),"actual_mean":float(obs.mean()),"predicted_mean":float(pred.mean()),"mae":float(abs(obs-pred).mean())}
        print("PAIRED",json.dumps({"week":a["week"],"mode":a["mode"],"metrics":metrics},allow_nan=False))
    out=Path("report");out.mkdir(exist_ok=True)
    (out/"receiver.json").write_text(json.dumps({"reports":reports,"sources":manifest},allow_nan=False,default=lambda v:v.item(),indent=2))
    for a in reports:
        print("WEEK",a["week"],"RECEIVERS",len(a["players"]))
        for z in a["players"]:
            if z["name"] in ("Garrett Wilson","Kenyon Sadiq","CeeDee Lamb","T.J. Hockenson","Emanuel Wilson"):
                print("TRACE",json.dumps(dict(week=a["week"],mode=a["mode"],**z),allow_nan=False,default=lambda v:v.item()))
        print("SUMMARY",json.dumps({"week":a["week"],"mean_history_targets":float(np.mean([z["components"]["targets"]["history"] for z in a["players"] if z["position"] in ("WR","TE")])),
          "mean_sim_targets":float(np.mean([z["components"]["targets"]["simulated"] for z in a["players"] if z["position"] in ("WR","TE")]))}))
if __name__=="__main__":main()
