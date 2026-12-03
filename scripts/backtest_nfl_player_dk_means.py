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
from dfs_stats_engine import simulate_stat_driven_dfs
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


def checked_context_coverage(ledger, schedules, context_rows, season, week, *,
                             allow_week4_warmup=False):
    """Explicit early-season neutral context, never fabricate observations.

    Four current-season games are required by contextual_rates. For a
    legitimate W4 replay, no player can yet meet that threshold. Other
    empty ledgers remain errors; missing schedule/source is not warmup.
    """
    if ledger:
        return {"season":int(season),"week":int(week),"status":"scored_context",
                "stat_rows":len(ledger)}
    if not allow_week4_warmup or int(week)!=4 or not context_rows:
        raise ValueError(f"Missing pregame contextual evidence for {season} W{week}")
    from ai2_nfl_context_rates import schedule_context
    lookup=schedule_context(schedules)
    historical_weeks={w for (y,w,t) in lookup if y==int(season) and 1<=w<4}
    target_teams={canonical_team(r["TeamAbbrev"]) for r in context_rows}
    if historical_weeks!={1,2,3} or not target_teams or any(
        (int(season),4,t) not in lookup for t in target_teams):
        raise ValueError(f"Missing schedule evidence for {season} W4 context warmup")
    return {"season":int(season),"week":4,"status":"neutral_insufficient_current_season_games",
            "stat_rows":0,"minimum_games":4,"maximum_prior_games":3}


def evaluate(weekly,schedules,snaps,season,weeks,*,games_per_week=2,n_sims=320,
             role_share_concentration=None,market_weight=0.,receiving_td_weight=0.,
             defense_weight=0.,other_yard_strength=0.,component_strength=0.,
             game_matchup_strength=0.,possession_drives=None,
             possession_strength=0.,redzone_pbp=None,
             redzone_strength=0.,stat_audit_rows=None,
             audit_model_name="neutral",wr_role_rows=None,
             team_target_rows=None,role_defense_strength=0.,
             use_context_rates=False,context_audit_rows=None,
             qb_style_defense=False,ceiling_experiment=False,ceiling_audit_rows=None,
             joint_target_strength=0.,team_pass_env_weight=.5,
             sunday_only=True,game_coverage_rows=None,
             allow_week4_context_warmup=False,context_coverage_rows=None,
             empirical_world_mode='off',game_world_rows=None,
             player_distribution_mode='off',player_distribution_rows=None):
    h=clean_weekly(weekly)
    results=[]
    failures=[]
    for week in weeks:
        rates=make_rates(weekly,season,week)
        environment=predict_team_environment(weekly,season,week)
        snap=predict_snap_roles(weekly,snaps,season,week,team_environment=environment)
        market_totals=market_totals_for_slate(schedules,season,week) if market_weight else {}
        defensive=build_defense_profiles(
            defensive_allowance(weekly,season,week),season,week) if defense_weight else {}
        components=(defense_component_profiles(weekly,season,week)
                    if component_strength else None)
        defensive_roles=(role_channel_profiles(weekly,season,week,qb_style=True)[0] if qb_style_defense and role_defense_strength else
                         role_channel_profiles(weekly,season,week)[0]
                         if role_defense_strength else None)
        target_options={}
        if joint_target_strength:
            from ai2_nfl_joint_target_share import pregame_target_profiles
            target_options=dict(joint_target_strength=joint_target_strength,joint_target_profiles=pregame_target_profiles(weekly,season,week),joint_target_season=season,joint_target_week=week)
        individual_options={}
        if player_distribution_mode!='off':
            from ai2_nfl_player_distributions import pregame_player_profiles
            individual_options=dict(player_distribution_mode=player_distribution_mode,
                player_distribution_profile=pregame_player_profiles(weekly,season,week),
                player_distribution_season=season,player_distribution_week=week)
        world_options={}
        if empirical_world_mode!='off':
            from ai2_nfl_empirical_worlds import pregame_world_profile
            world_options=dict(empirical_world_mode=empirical_world_mode,
                empirical_world_profile=pregame_world_profile(weekly,schedules,season,week),
                empirical_world_season=season,empirical_world_week=week)
        ceiling_options={}
        if ceiling_experiment:
            from ai2_nfl_qb_style import qb_td_priors
            ceiling_options=dict(ceiling_experiment=True,qb_td_style_priors=qb_td_priors(weekly,season,week))
            if not ceiling_options["qb_td_style_priors"]:
                raise ValueError(f"No adequately sampled QB rushing TD priors for {season} W{week}")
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
        if sunday_only and "weekday" in week_games:
            week_games=week_games[week_games["weekday"].eq("Sunday")].copy()
        week_games=week_games.sort_values("game_id")
        if games_per_week is not None:
            week_games=week_games.head(games_per_week)
        contextual=rates
        if use_context_rates:
            from ai2_nfl_context_rates import contextual_rates
            games_by_team={}
            for match in week_games.to_dict("records"):
                away,home=canonical_team(match["away_team"]),canonical_team(match["home_team"])
                for team in (away,home):
                    games_by_team[team]=f"{away}@{home}"
            # Use the entire pregame observed player-rate universe for context,
            # not the subset that will eventually have an actual box score.
            context_rows=[{"Name":z["player"],"TeamAbbrev":canonical_team(z["team"]),
                           "Position":z["position"],
                           "Game Info":games_by_team[canonical_team(z["team"])]}
                          for z in rates.to_dict("records")
                          if canonical_team(z["team"]) in games_by_team]
            eligible_schedule=schedules.loc[(schedules["season"].eq(season)) &
                                             schedules["week"].le(week)].copy()
            contextual,context_ledger=contextual_rates(
                rates,weekly,eligible_schedule,context_rows,season,week)
            context_status=checked_context_coverage(
                context_ledger,eligible_schedule,context_rows,season,week,
                allow_week4_warmup=allow_week4_context_warmup)
            if context_coverage_rows is not None:
                context_coverage_rows.append(context_status)
            if context_audit_rows is not None:
                context_audit_rows.extend(dict(z,season=season,week=week) for z in context_ledger)
        for _,match in week_games.iterrows():
            away,home=canonical_team(match["away_team"]),canonical_team(match["home_team"])
            pool=pregame_game_pool(rates,away,home,season,week)
            if pool.empty:
                failures.append(f"{season} W{week} {away}@{home}: no eligible prior-week QB")
                continue
            # The defensive role intervention uses only published PRE-kickoff
            # player stat history and PREgame teammate rank. The target week's
            # actual result enters grading only after forecast simulation.
            scoring_rates=contextual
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
                    scoring_rates,rank_report,defensive_roles,
                    season=season,week=week,
                    strength=role_defense_strength,**({'qb_style':True} if qb_style_defense else {}))
            role_ranks=role_groups=None
            if wr_role_rows is not None or team_target_rows is not None:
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
                    redzone_target_week=week,team_pass_env_weight=team_pass_env_weight,**ceiling_options,**target_options,**world_options,**individual_options)
            except (KeyError,ValueError,TypeError,IndexError) as e:
                failures.append(f"{season} W{week} {away}@{home}: {str(e)[:150]}")
                continue
            if player_distribution_rows is not None:
                for label,entry in stat_draws.items():
                    if label.startswith('__PLAYER_DISTRIBUTION__|'):
                        player_distribution_rows.append(dict(season=season,week=week,game=f'{away}@{home}',team=label.split('|',1)[1],model=audit_model_name,**entry))
            if ceiling_audit_rows is not None:
                for row in stat_draws.get("__CEILING_EXPERIMENT__",{}).get("teams",[]):
                    ceiling_audit_rows.append(dict(row,season=season,week=week,game=f"{away}@{home}"))
            observations=h[(h["season"].eq(season))&
                           (h["week"].eq(week))&
                           h["recent_team"].map(canonical_team).isin((away,home))].copy()
            if game_world_rows is not None:
                from ai2_nfl_empirical_worlds import audit_game_world
                game_world_rows.extend(audit_game_world(away,home,season,week,
                    observations,stat_draws,audit_model_name))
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
                    team_target_rows[-1]['model']=audit_model_name
            result_start=len(results)
            rate_lookup={
                (_norm_name(r["player"]),canonical_team(r["team"]),
                 str(r["position"]).upper()):r
                for r in rates.to_dict("records")
            }
            for i,p in players.iterrows():
                if p["Position"]=="DST":
                    continue
                k=(_norm_name(p["Name"]),p["TeamAbbrev"],p["Position"])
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
                if wr_role_rows is not None and p["Position"]=="WR":
                    key_role=(p["TeamAbbrev"],_norm_name(p["Name"]))
                    rr=receiver_row(
                        player=p["Name"],team=p["TeamAbbrev"],
                        opponent=(home if p["TeamAbbrev"]==away else away),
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
                        player=player_name,team=p["TeamAbbrev"],
                        position=p["Position"],game=f"{away}@{home}",
                        season=season,week=week,observed=observed[0],
                        prior=pre,simulated_stats=stat_draws.get(player_name),
                        n_sims=n_sims,model=audit_model_name))
                results.append({
                    "season":season,"week":week,"player":p["Name"],
                    "team":p["TeamAbbrev"],"position":p["Position"],
                    "game":f"{away}@{home}","opponent":(home if p["TeamAbbrev"]==away else away),
                    "actual_partial_dk":float(actual),
                    "history_mean_partial_dk":float(hist),
                    "simulated_mean_dk":float(np.mean(scores)),
                    "simulated_p10_dk":float(np.percentile(scores,10)),
                    "simulated_p90_dk":float(np.percentile(scores,90))
                })
            if game_coverage_rows is not None:
                for pos in ("QB","RB","WR","TE"):
                    modeled=pool[pool.Position.eq(pos)]
                    observed=observations[observations.position.astype(str).str.upper().eq(pos)]
                    modeled_keys={(_norm_name(z["Name"]),canonical_team(z["TeamAbbrev"])) for z in modeled.to_dict("records")}
                    observed_keys={(_norm_name(z["player_name"]),canonical_team(z["recent_team"])) for z in observed.to_dict("records")}
                    game_coverage_rows.append({"season":int(season),"week":int(week),"game":f"{away}@{home}","position":pos,
                        "modeled_players":len(modeled_keys),"observed_players":len(observed_keys),
                        "modeled_without_observed_row":len(modeled_keys-observed_keys),
                        "observed_not_in_pregame_pool":len(observed_keys-modeled_keys),
                        "graded_player_games":sum(z["position"]==pos for z in results[result_start:])})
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
