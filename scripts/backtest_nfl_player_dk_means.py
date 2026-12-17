"""Frozen pregame NFL player-DK mean / tail validation (not a live-score patch).

Build player pools from PRIOR player-stat games and published matchups only.
Select completed games *after* forecasts, for outcome comparison only.
No current-week box-score data, postgame odds, or outcomes enter predictions.
This benchmark deliberately does not infer missing-player OUT statuses from
their future absence. It is a scoring accuracy test, not a full contest ROI.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd

from ai2_nfl_matchups import canonical_team
from ai2_nfl_auto_baselines import _norm_name
from ai2_nfl_team_environment import predict_team_environment
from ai2_nfl_snap_roles import predict_snap_roles, fetch_snap_counts
from ai2_nfl_game_market import market_totals_for_slate
from ai2_nfl_matchup_diagnostics import defensive_allowance
from ai2_nfl_defensive_efficiency import build_defense_profiles
from ai2_nfl_defense_components import defense_component_profiles
from ai2_nfl_role_matchups import slate_role_report
from ai2_nfl_role_defense_engine import role_channel_profiles, apply_role_defense_to_rates
from ai2_nfl_game_matchup import team_defense_game_profiles
from ai2_nfl_pbp_drives import pregame_possession_profiles
from ai2_nfl_redzone_usage import pregame_redzone_profiles
from dfs_stats_engine import simulate_stat_driven_dfs, _team as engine_team
from ai2_nfl_opportunity_audit import extract_player_stats
from ai2_nfl_wr_role_audit import (pregame_receiver_ranks,receiver_row,team_other_row)
from props_data import fetch_weekly, clean_weekly, make_rates, dk_classic_points

GAMES_SOURCE = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.csv"


def pregame_game_pool(rates, away, home, season, week):
    """Every roster member comes from BEFORE week, never from future box scores."""
    away,home=canonical_team(away),canonical_team(home)
    sides=(away,home)
    selections=[]
    for team in sides:
        candidates=[]
        for r in rates.to_dict("records"):
            if canonical_team(r["team"])!=team:
                continue
            pos=str(r["position"]).upper()
            if pos not in {"QB","RB","WR","TE"}:
                continue
            if (int(r.get("games_played") or 0)<2
                or int(r.get("latest_observed_season") or 0)!=season
                or int(r.get("latest_observed_week") or 0)>=week
                or week-int(r.get("latest_observed_week") or 0)>3):
                continue
            def value(field):
                try:
                    v=float(r.get(field,0))
                    return v if np.isfinite(v) else 0.
                except (TypeError,ValueError):
                    return 0.
            p=value("pass_attempts_pg")
            touches=value("carries_pg")+value("targets_pg")
            if pos=="QB" and p<18:
                continue
            if pos=="RB" and touches<6:
                continue
            if pos=="WR" and value("targets_pg")<3.5:
                continue
            if pos=="TE" and value("targets_pg")<2.3:
                continue
            candidates.append(r)
        qbs=sorted((r for r in candidates if str(r["position"])=="QB"),
                   key=lambda r:-float(r.get("pass_attempts_pg") or 0))
        if not qbs:
            return pd.DataFrame()
        candidates=[qbs[0]]+[r for r in candidates if str(r["position"])!="QB"]
        for r in candidates:
            pos=str(r["position"]).upper()
            name=str(r["player"])
            selections.append({
                "ID":f"{team}-{pos}-{_norm_name(name)}","Name":name,
                "TeamAbbrev":team,"Position":pos,"Salary":5000,
                "game":f"{away}@{home}","proj":10.,"optimizer_eligible":True
            })
        selections.append({"ID":f"{team}-DST","Name":f"{team} DST",
                           "TeamAbbrev":team,"Position":"DST",
                           "Salary":3000,"game":f"{away}@{home}",
                           "proj":6.5,"optimizer_eligible":True})
    return pd.DataFrame(selections)


def actual_partial(row,position):
    return dk_classic_points(row,position)


def workload_ledger(stat_draws, team):
    """The schedule uses WAS; the simulator stores its ledger under WSH."""
    return stat_draws.get(f'__LEARNED_WORKLOAD__|{engine_team(team)}',{})


def select_workload_channels(factors, channels):
    """Disable unselected channels exactly; do not refit or change other inputs."""
    channels=tuple(channels)
    if not channels or len(set(channels))!=len(channels) or not set(channels)<= {'carries','targets'}:
        raise ValueError('Invalid learned workload channels')
    return {key:{channel:float(values[channel]) for channel in channels if channel in values}
            for key,values in factors.items() if any(channel in values for channel in channels)}


def evaluate(weekly,schedules,snaps,season,weeks,*,games_per_week=2,n_sims=320,
             role_share_concentration=None,market_weight=0.,receiving_td_weight=0.,
             defense_weight=0.,other_yard_strength=0.,component_strength=0.,
             game_matchup_strength=0.,possession_drives=None,
             possession_strength=0.,redzone_pbp=None,
             redzone_strength=0.,stat_audit_rows=None,
             audit_model_name="neutral",wr_role_rows=None,
             team_target_rows=None,role_defense_strength=0., rebuild=False,
             historical_spreads=False, draft_personnel=False, coverage_rows=None,
             receiver_diagnostics=False, wr_role_strength=0., wr_recent_blend=0.,
             role_defense_positions=None,historical_target_strength=0.,
             historical_target_positions=('WR',),historical_carry_strength=0.,
             learned_workload_models=None, learned_workload_audit=None,
             learned_workload_channels=('carries','targets'),
             learned_efficiency_models=None, learned_efficiency_audit=None,
             receiver_volatility_enabled=False, volatility_audit=None, ceiling_audit_rows=None,
             explosive_pbp=None, explosive_audit=None):
    if not 0<=wr_recent_blend<=1:
        raise ValueError('Invalid recent WR blend')
    h=clean_weekly(weekly)
    results=[]
    failures=[]
    for week in weeks:
        rates=(make_rates(weekly,season,week,prior_seasons=0,current_team_only=True)
               if rebuild else make_rates(weekly,season,week))
        explosive_profiles=None
        if explosive_pbp is not None:
            from ai2_nfl_explosive_plays import profiles as explosive_profile_builder
            explosive_profiles=explosive_profile_builder(explosive_pbp,h,season,week)
        volatility_profiles=None
        if receiver_volatility_enabled:
            from ai2_nfl_receiver_volatility import profiles
            volatility_profiles=profiles(h,season,week)
        workload_factors=None
        if learned_workload_models is not None:
            from ai2_nfl_workload_training import before_week
            from ai2_nfl_workload_features import forecast_factors
            prior=before_week(h,season,week)
            feature_rates=make_rates(prior,season,week,current_team_only=True)
            workload_factors=forecast_factors(learned_workload_models,prior,feature_rates,season,week)
            workload_factors=select_workload_channels(workload_factors,learned_workload_channels)
            if not workload_factors:
                raise ValueError(f'No learned workload factors for {season} W{week}')
        historical_targets=None
        if historical_target_strength:
            from ai2_nfl_historical_target_share import historical_target_shares
            historical_targets=historical_target_shares(weekly,season,week)
        historical_carries=None
        if historical_carry_strength:
            from ai2_nfl_historical_target_share import historical_target_shares
            historical_carries=historical_target_shares(weekly,season,week,channel='carries')
        recent_wr={}
        if wr_recent_blend:
            short=make_rates(weekly,season,week,window=3,prior_seasons=0,current_team_only=True)
            recent_wr={(_norm_name(z["player"]),canonical_team(z["team"])):z for z in short.to_dict("records")
                       if z["position"]=="WR" and z["games_played"]>=3}
        environment=predict_team_environment(weekly,season,week)
        snap=predict_snap_roles(weekly,snaps,season,week,team_environment=environment)
        market_totals=market_totals_for_slate(schedules,season,week) if market_weight else {}
        if market_weight and historical_spreads:
            # Published closing lines are a retrospective market benchmark,
            # NOT an archived quote from the original lineup build.
            for key, rec in list(market_totals.items()):
                match=schedules[(schedules.season.eq(season)) & (schedules.week.eq(week)) &
                    schedules.home_team.map(canonical_team).isin(key) &
                    schedules.away_team.map(canonical_team).isin(key)]
                if len(match)!=1 or "spread_line" not in match:
                    market_totals.pop(key)
                    continue
                m=match.iloc[0]
                spread=pd.to_numeric(m["spread_line"],errors="coerce")
                total=rec["total_points"]
                hp,ap=(total+spread)/2,(total-spread)/2
                if not np.isfinite(spread) or abs(spread)>28 or min(hp,ap)<5 or max(hp,ap)>50:
                    market_totals.pop(key)
                    continue
                rec.update(team_points={canonical_team(m["home_team"]):float(hp),
                                        canonical_team(m["away_team"]):float(ap)},
                           source="nflverse schedules sourced pregame historical closing total_line and spread_line")
        defensive=build_defense_profiles(
            defensive_allowance(weekly,season,week),season,week) if defense_weight else {}
        components=(defense_component_profiles(weekly,season,week)
                    if component_strength else None)
        defensive_roles=(role_channel_profiles(weekly,season,week,**(
                         dict(current_season_only=True,single_reliability=True,shrink_games=5.,shrink_opportunities=45.) if rebuild else {}))[0]
                         if role_defense_strength else None)
        game_matchups=(team_defense_game_profiles(weekly,season,week)
                       if game_matchup_strength else None)
        possession_prior=(pregame_possession_profiles(
            possession_drives,season,week)
            if possession_strength else None)
        redzone_prior=(pregame_redzone_profiles(
            redzone_pbp,weekly,season,week)
            if redzone_strength else None)
        week_games=schedules[
            (schedules["season"].eq(season))&
            (schedules["week"].eq(week))&
            schedules["game_type"].astype(str).eq("REG")&
            schedules["home_score"].notna()&schedules["away_score"].notna()
        ].copy()
        if "weekday" in week_games:
            week_games=week_games[week_games["weekday"].eq("Sunday")].copy()
        week_games=week_games.sort_values("game_id")
        if games_per_week is not None:
            week_games=week_games.head(games_per_week)
        for _,match in week_games.iterrows():
            away,home=canonical_team(match["away_team"]),canonical_team(match["home_team"])
            efficiency_factors=None
            if learned_efficiency_models is not None:
                from ai2_nfl_learned_game_efficiency import factors_for_game
                efficiency_factors=factors_for_game(learned_efficiency_models,match)
            pool=pregame_game_pool(rates,away,home,season,week)
            if pool.empty:
                failures.append(f"{season} W{week} {away}@{home}: no eligible prior-week QB")
                continue
            # The defensive role intervention uses only published PRE-kickoff
            # player stat history and PREgame teammate rank. The target week's
            # actual result enters grading only after forecast simulation.
            scoring_rates=rates
            final_ledger=None
            if role_defense_strength:
                rank_rows=[]
                for item in pool.to_dict("records"):
                    if item["Position"] not in ("QB","RB","WR","TE"):
                        continue
                    rank_rows.append({
                        "ID":item["ID"],"Name":item["Name"],
                        "TeamAbbrev":item["TeamAbbrev"],
                        "Position":item["Position"],"Salary":item["Salary"],
                        "Game Info":f"{away}@{home}","Status":""})
                rank_report=slate_role_report(
                    rank_rows,weekly,season,week,pd.DataFrame())
                scoring_rates,_role_ledger=apply_role_defense_to_rates(
                    rates,rank_report,defensive_roles,
                    season=season,week=week,
                    strength=role_defense_strength)
                if rebuild:
                    scoring_rates=rates
                    final_ledger=[z for z in _role_ledger if role_defense_positions is None
                                  or z["position"] in role_defense_positions]
            if recent_wr:
                scoring_rates=scoring_rates.copy(deep=True)
                # Hold the pregame candidate pool and role evidence fixed; only
                # change the WR scoring inputs, not the population being graded.
                for idx,z in scoring_rates.iterrows():
                    if z["position"]!="WR": continue
                    recent=recent_wr.get((_norm_name(z["player"]),canonical_team(z["team"])))
                    if recent is None: continue
                    for col in ("targets_pg","receptions_pg","receiving_yards_pg","receiving_tds_pg"):
                        old,new=float(z[col]),float(recent[col])
                        if np.isfinite(old) and np.isfinite(new):
                            scoring_rates.at[idx,col]=(1-wr_recent_blend)*old+wr_recent_blend*new
            role_ranks=role_groups=None
            if receiver_diagnostics or wr_role_rows is not None or team_target_rows is not None:
                # Rank WR1/2/3 exclusively from prior-week rate observations
                # BEFORE looking at the target-game box score.
                role_ranks,role_groups=pregame_receiver_ranks(
                    rates,pool,season,week,(away,home))
            try:
                players,draws,stat_draws=simulate_stat_driven_dfs(
                    pool,scoring_rates,n_sims=n_sims,seed=season*100+week,
                    allow_role_proxies=False,team_environment=environment,
                    snap_profiles=snap,injury_presence={},
                    role_share_concentration=role_share_concentration,
                    market_game_totals=market_totals,market_weight=market_weight,
                    receiving_td_weight=receiving_td_weight,
                    defense_profiles=defensive,defense_weight=defense_weight,
                    other_yard_strength=other_yard_strength,
                    component_profiles=components,
                    component_strength=component_strength,
                    component_target_season=season,
                    component_target_week=week,
                    game_matchup_profiles=game_matchups,
                    game_matchup_strength=game_matchup_strength,
                    game_matchup_target_season=season,
                    game_matchup_target_week=week,
                    possession_profiles=possession_prior,
                    possession_strength=possession_strength,
                    possession_target_season=season,
                    possession_target_week=week,
                    redzone_profiles=redzone_prior,
                    redzone_strength=redzone_strength,
                    redzone_target_season=season,
                    redzone_target_week=week, draft_personnel=draft_personnel,
                    role_channel_ledger=final_ledger, wr_role_strength=wr_role_strength,
                    wr_role_target_season=season, wr_role_target_week=week,
                    historical_target_profiles=historical_targets,
                    historical_target_strength=historical_target_strength,
                    historical_target_season=season,historical_target_week=week,
                    historical_target_positions=historical_target_positions,
                    historical_carry_profiles=historical_carries,historical_carry_strength=historical_carry_strength,
                    **({'learned_workload_factors':workload_factors} if workload_factors is not None else {}),
                    **({'learned_game_efficiency':efficiency_factors} if efficiency_factors is not None else {}),
                    **(dict(receiver_volatility=volatility_profiles,volatility_target_season=season,
                            volatility_target_week=week) if receiver_volatility_enabled else {}),
                    **(dict(explosive_profiles=explosive_profiles,explosive_target_season=season,
                            explosive_target_week=week) if explosive_pbp is not None else {}))
            except (KeyError,ValueError,TypeError,IndexError) as e:
                failures.append(f"{season} W{week} {away}@{home}: {str(e)[:150]}")
                continue
            if explosive_audit is not None:
                for team in (away,home):
                    explosive_audit.extend(dict(season=season,week=week,game=f'{away}@{home}',team=team,**z)
                        for z in stat_draws.get(f'__EXPLOSIVE_PLAYS__|{engine_team(team)}',[]))
            if volatility_audit is not None:
                for team in (away,home):
                    ledger=stat_draws.get(f'__RECEIVER_VOLATILITY__|{engine_team(team)}')
                    if ledger is None:
                        raise ValueError(f'Missing receiver volatility ledger: {season} W{week} {team}')
                    volatility_audit.append(dict(season=season,week=week,game=f'{away}@{home}',team=team,sigmas=ledger))
            if learned_efficiency_audit is not None:
                for team in (away,home):
                    ledger=stat_draws.get(f'__LEARNED_GAME_EFFICIENCY__|{engine_team(team)}')
                    if ledger is None or ledger!=efficiency_factors[team]:
                        raise ValueError(f'Missing or mismatched efficiency ledger: {season} W{week} {team}')
                    learned_efficiency_audit.append(dict(season=season,week=week,game=f'{away}@{home}',team=team,factors=ledger))
            if learned_workload_audit is not None:
                for team in (away,home):
                    ledger=workload_ledger(stat_draws,team)
                    nonneutral={channel:sum(abs(float(v)-1.)>1e-9
                        for v in ledger.get(field,{}).values())
                        for channel,field in [('targets','target_factors'),('carries','carry_factors')]}
                    learned_workload_audit.append(dict(season=season,week=week,game=f'{away}@{home}',
                        team=team,engine_team=engine_team(team),ledger_present=bool(ledger),nonneutral_channels=sum(nonneutral.values()),
                        nonneutral_by_channel=nonneutral))
            observations=h[(h["season"].eq(season))&
                           (h["week"].eq(week))&
                           h["recent_team"].map(canonical_team).isin((away,home))].copy()
            lookup={}
            for a in observations.to_dict("records"):
                k=(_norm_name(a["player_name"]),canonical_team(a["recent_team"]),
                   str(a["position"]).upper())
                lookup.setdefault(k,[]).append(a)
            if team_target_rows is not None:
                for team in (away,home):
                    team_target_rows.append(team_other_row(
                        team=team,opponent=(home if team==away else away),
                        season=season,week=week,game=f"{away}@{home}",
                        pool=pool,observations=observations,stat_draws=stat_draws,
                        history_ranked=role_groups.get(team,[])))
            if coverage_rows is not None:
                predicted={( _norm_name(p['Name']),canonical_team(p['TeamAbbrev']),p['Position']) for _,p in players.iterrows() if p['Position']!='DST'}
                coverage_rows.append(dict(week=week,game=f'{away}@{home}',projected=len(predicted),
                    actual_offense=len(lookup),matched=sum(len(lookup.get(k,[]))==1 for k in predicted),
                    market_available=tuple(sorted((away,home))) in market_totals,
                    role_adjusted_players=len(final_ledger or []),
                    omitted_actual_high_scorers=sorted([
                        {"player":str(v[0]["player_name"]),"team":k[1],"position":k[2],
                         "actual_partial_dk":float(actual_partial(v[0],k[2]))}
                        for k,v in lookup.items() if k not in predicted and len(v)==1
                        and k[2] in {"QB","RB","WR","TE"}
                        and np.isfinite(actual_partial(v[0],k[2]))
                        and actual_partial(v[0],k[2])>=15
                    ],key=lambda z:-z["actual_partial_dk"])))
            rate_lookup={
                (_norm_name(r["player"]),canonical_team(r["team"]),
                 str(r["position"]).upper()):r
                for r in rates.to_dict("records")
            }
            for i,p in players.iterrows():
                if p["Position"]=="DST":
                    continue
                k=(_norm_name(p["Name"]),canonical_team(p["TeamAbbrev"]),p["Position"])
                observed=lookup.get(k,[])
                if len(observed)!=1:
                    continue
                actual=actual_partial(observed[0],p["Position"])
                if not np.isfinite(actual):
                    continue
                pre=rate_lookup.get(k)
                if not pre:
                    continue
                hist=dk_classic_points({
                    "passing_yards":pre.get("pass_yards_pg"),
                    "passing_tds":pre.get("passing_tds_pg"),
                    "interceptions":pre.get("interceptions_pg"),
                    "rushing_yards":pre.get("rushing_yards_pg"),
                    "rushing_tds":pre.get("rushing_tds_pg"),
                    "receiving_yards":pre.get("receiving_yards_pg"),
                    "receptions":pre.get("receptions_pg"),
                    "receiving_tds":pre.get("receiving_tds_pg")
                },p["Position"])
                if not np.isfinite(hist):
                    continue
                scores=draws[:,i]
                if ceiling_audit_rows is not None:
                    ss=stat_draws.get(str(p['Name']),{})
                    events={f'dk_{t}':(float(actual),scores,t) for t in (20,25,30)}
                    if p['Position'] in ('RB','WR','TE'):
                        y=float(pd.to_numeric(observed[0].get('receiving_yards'),errors='coerce'))
                        if np.isfinite(y):
                            events['receiving_100']=(y,ss['receiving_yards'],100)
                    if p['Position'] in ('RB','WR','TE'):
                        for event,fields,threshold in (
                            ('multi_td',('receiving_tds','rushing_tds'),2),
                            ('rushing_100',('rushing_yards',),100)):
                            truth=[float(pd.to_numeric(observed[0].get(k),errors='coerce')) for k in fields]
                            if np.isfinite(truth).all():
                                events[event]=(sum(truth),sum(ss[k] for k in fields),threshold)
                    elif p['Position']=='QB':
                        y=float(pd.to_numeric(observed[0].get('passing_tds'),errors='coerce'))
                        if np.isfinite(y):
                            events['passing_3td']=(y,ss['passing_tds'],3)
                    for event,(truth,worlds,threshold) in events.items():
                        ceiling_audit_rows.append(dict(season=season,week=week,game=f'{away}@{home}',
                            team=canonical_team(p['TeamAbbrev']),player=str(p['Name']),position=p['Position'],
                            event=event,actual_event=int(truth>=threshold),probability=float(np.mean(worlds>=threshold))))
                if wr_role_rows is not None and p["Position"]=="WR":
                    key_role=(canonical_team(p["TeamAbbrev"]),_norm_name(p["Name"]))
                    rr=receiver_row(
                        player=p["Name"],team=canonical_team(p["TeamAbbrev"]),
                        opponent=(home if canonical_team(p["TeamAbbrev"])==away else away),
                        season=season,week=week,game=f"{away}@{home}",
                        observed=observed[0],prior=pre,
                        simulated_stats=stat_draws.get(str(p["Name"])),
                        role_info=role_ranks.get(key_role),
                        n_sims=n_sims,model=audit_model_name)
                    if rr is not None:
                        wr_role_rows.append(rr)
                if stat_audit_rows is not None:
                    player_name=str(p["Name"])
                    stat_audit_rows.extend(extract_player_stats(
                        player=player_name,team=canonical_team(p["TeamAbbrev"]),
                        position=p["Position"],game=f"{away}@{home}",
                        season=season,week=week,observed=observed[0],
                        prior=pre,simulated_stats=stat_draws.get(player_name),
                        n_sims=n_sims,model=audit_model_name))
                receiver_detail={}
                if receiver_diagnostics:
                    receiver_detail["observed_history_dk_mean"]=float(pre.get("current_team_mean_dk",np.nan))
                    if p["Position"] in ("WR","RB","TE"):
                        ss=stat_draws.get(str(p["Name"]),{})
                        for field in ("targets","receptions","receiving_yards","receiving_tds","carries","rushing_yards","rushing_tds"):
                            if field in ss:
                                receiver_detail["sim_"+field]=float(np.mean(ss[field]))
                                receiver_detail["actual_"+field]=float(pd.to_numeric(observed[0].get(field),errors="coerce"))
                                receiver_detail["prior_"+field]=float(pd.to_numeric(pre.get(field+"_pg"),errors="coerce"))
                        if p["Position"]=="WR":
                            ri=role_ranks.get((canonical_team(p["TeamAbbrev"]),_norm_name(p["Name"])),{})
                            receiver_detail["wr_role"]=ri.get("role","UNRESOLVED")
                results.append({
                    **receiver_detail,
                    "season":season,"week":week,"player":p["Name"],
                    "team":canonical_team(p["TeamAbbrev"]),"position":p["Position"],
                    "game":f"{away}@{home}","opponent":(home if canonical_team(p["TeamAbbrev"])==away else away),
                    "actual_partial_dk":float(actual),
                    "history_mean_partial_dk":float(hist),
                    "simulated_mean_dk":float(np.mean(scores)),
                    "simulated_p10_dk":float(np.percentile(scores,10)),
                    "simulated_p90_dk":float(np.percentile(scores,90))
                })
    return pd.DataFrame(results),failures


def summary(rows):
    if rows.empty:
        return {"n":0}
    y=rows["actual_partial_dk"].to_numpy(float)
    base=rows["history_mean_partial_dk"].to_numpy(float)
    sim=rows["simulated_mean_dk"].to_numpy(float)
    p90=rows["simulated_p90_dk"].to_numpy(float)
    return {"n":len(rows),
            "history_mean_mae":round(float(np.abs(base-y).mean()),3),
            "sim_mean_mae":round(float(np.abs(sim-y).mean()),3),
            "sim_mean_signed_bias":round(float((sim-y).mean()),3),
            "simulated_p90_actual_coverage_pct":round(float(100*np.mean(y<=p90)),1),
            "sim_mean_30plus_count":int((sim>=30).sum()),
            "sim_mean_30plus_actual_mean":round(float(y[sim>=30].mean()),2)
               if (sim>=30).any() else None}


def run():
    historical=fetch_weekly([2024,2025,2026])
    schedule=pd.read_csv(GAMES_SOURCE)
    snaps=fetch_snap_counts([2025,2026])
    output={}
    for season,weeks in [(2025,[10,11,12]),(2026,[4,5,6,7,8])]:
        records,issues=evaluate(historical,schedule,snaps,season,weeks)
        if records.empty:
            raise ValueError(f"No matched actual-vs-pregame scoring observations for {season}: {issues[:3]}")
        output[str(season)]={
            "period":f"{season} weeks {min(weeks)}-{max(weeks)}; two Sunday games per week, when completed",
            "summary":summary(records),
            "by_position":{pos:summary(group) for pos,group in records.groupby("position")},
            "Puka_or_Bijan":[rec for rec in records.to_dict("records")
                              if _norm_name(rec["player"]) in {"puka nacua","bijan robinson"}],
            "skipped_games":len(issues),"skip_examples":issues[:4]}
    output["limitations"]=(
        "Partial DraftKings scoring lacks fumbles/returns; pregame pool based on"
        " prior-week usage, evaluated only when player played; historical injured"
        " absences not modeled because actual Sunday injury evidence was not frozen."
        " This is a scoring distribution benchmark, not lineup ROI.")
    return output


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
