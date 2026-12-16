"""Automatic, research-only pregame inputs for the actual one-click scorer.

Match the successful historical comparison: freeze workload model training at
the beginning of the forecast season, recompute features and gain profiles
using completed earlier weeks. No extra uploads, no silent neutral fallback,
no change to release gates. A newly trained in-season model is a distinct
research candidate and is not substituted for the evaluated policy.
"""
from datetime import datetime,timezone
import hashlib
import io
import json
import pandas as pd
import requests
from props_data import fetch_weekly,clean_weekly,make_rates
from ai2_nfl_workload_training import before_week,fit_pregame
from ai2_nfl_workload_features import forecast_factors
from ai2_nfl_explosive_plays import FIELDS,profiles,validate
from ai2_nfl_pbp_drives import PBP_RELEASE
from dfs_stats_engine import _team

MODE='COMBINED_WORKLOAD_EXPLOSIVE_DRAFT_V1'


def fetch_pbp(season):
    url=PBP_RELEASE.format(season=int(season))
    with requests.get(url,timeout=(10,45),stream=True) as response:
        response.raise_for_status()
        buf=io.BytesIO()
        for chunk in response.iter_content(1024*1024):
            buf.write(chunk)
            if buf.tell()>150*1024*1024:
                raise ValueError('Combined draft PBP exceeds 150 MB source limit')
        buf.seek(0)
        return pd.read_parquet(buf,columns=sorted(FIELDS))


def prepare_inputs(history,pbp,season,week):
    if not 2025<=int(season) or not 5<=int(week)<=18:
        raise ValueError('Combined draft requires supported season and at least four prior weeks')
    season,week=int(season),int(week)
    prior=before_week(clean_weekly(history),season,week)
    if not FIELDS.issubset(pbp.columns):
        raise ValueError('Combined draft PBP schema incomplete')
    past=pbp[(pbp.season==season)&(pbp.week<week)&(pbp.season_type=='REG')].copy()
    if (prior.empty or past.empty or
        prior.loc[prior.season.eq(season),'week'].max()!=week-1 or
        past.week.max()!=week-1):
        raise ValueError('Combined draft source stale: previous regular-season week must be available in both feeds')
    models,training=fit_pregame(prior,season,1)
    rates=make_rates(prior,season,week,current_team_only=True)
    factors=forecast_factors(models,prior,rates,season,week)
    gains=profiles(past,prior,season,week)
    validate(gains,season,week)
    if not factors or not gains:
        raise ValueError('Combined draft source did not produce workload and gain evidence')
    factor_rows=[dict(team=t,player=n,**v) for (t,n),v in sorted(factors.items())]
    gain_rows=[dict(team=t,player=n,channel=c,**v) for (t,n,c),v in sorted(gains.items())]
    def digest(rows):
        return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    manifest=dict(mode=MODE,target_season=season,target_week=week,
        prepared_utc=datetime.now(timezone.utc).isoformat(),
        training=training,training_policy='frozen season-start fit; weekly feature refresh',
        latest_weekly_week=week-1,latest_pbp_week=week-1,
        pbp_source=PBP_RELEASE.format(season=season),
        weekly_source='nflverse weekly player statistics',
        workload_sha256=digest(factor_rows),gain_sha256=digest(gain_rows),
        workload_count=len(factors),gain_count=len(gains),
        production_approved=False,review_only=True)
    return dict(history=prior,factors=factors,gains=gains,manifest=manifest)


def load_combined_inputs(season,week):
    return prepare_inputs(fetch_weekly(range(2023,season+1)),fetch_pbp(season),season,week)


def simulation_options(bundle,season,week):
    m=bundle['manifest']
    if (m.get('mode')!=MODE or m.get('target_season')!=season or m.get('target_week')!=week
        or m.get('production_approved') is not False or m.get('review_only') is not True):
        raise ValueError('Combined draft source target or mode does not match slate')
    validate(bundle['gains'],season,week)
    if not bundle['factors'] or not bundle['gains']:
        raise ValueError('Missing combined draft evidence')
    return dict(learned_workload_factors=bundle['factors'],explosive_profiles=bundle['gains'],
                explosive_target_season=season,explosive_target_week=week)


def application_report(players,stat_draws,bundle):
    teams=sorted(set(players['TeamAbbrev'].map(_team)))
    workload=[]; gains=[]
    for team in teams:
        ledger=stat_draws.get(f'__LEARNED_WORKLOAD__|{team}')
        if not ledger:
            raise ValueError(f'Combined draft workload ledger missing for {team}')
        workload.append(dict(team=team,**ledger))
        gains.extend(dict(team=team,**z) for z in stat_draws.get(f'__EXPLOSIVE_PLAYS__|{team}',[]))
    counts={channel:sum(abs(float(v)-1.)>1e-9 for row in workload
                        for v in row[field].values())
            for channel,field in (('targets','target_factors'),('carries','carry_factors'))}
    if min(counts.values())==0 or {z['channel'] for z in gains}!={'receiving','rushing'}:
        raise ValueError('Both combined draft enhancements must actually reach the simulated slate')
    return dict(bundle['manifest'],applied_workload_non_neutral=counts,
                applied_workload=workload,applied_gains=gains,
                simulated_teams=teams,applied_gain_count=len(gains))
