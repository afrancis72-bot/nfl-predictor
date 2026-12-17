"""Paired validation of the selected workload + explosive-play research engine.

Three predeclared arms: existing rebuilt control, learned workload only,
and learned workload plus empirical gain distributions. Fit workload models
before the evaluation season; each gain profile sees only earlier weeks.
Freeze source frames once per season. Never change production release gates.
"""
import argparse
import json
from pathlib import Path
import pandas as pd
from ai2_nfl_pbp_drives import PBP_RELEASE
from ai2_nfl_explosive_plays import FIELDS
from scripts.backtest_nfl_workload_ablation import (
    load_season_inputs, assert_application, report_for, DK_FIELDS, STAT_FIELDS)
from scripts.backtest_nfl_player_dk_means import evaluate
from scripts.backtest_nfl_learned_workload_simulator import OPTIONS, KEYS, STATS, pair_rows
from scripts.backtest_nfl_receiver_volatility import event_grade

MODES=('control','workload','combined')
COMPARISONS=(('control','workload'),('control','combined'),('workload','combined'))
CHANNELS=('carries','targets')
WEEKS=tuple(range(5,15))


def mode_options(mode,models,pbp,workload_audit,explosive_audit):
    if mode not in MODES:
        raise ValueError('Unknown combined engine mode')
    if mode=='control':
        return {}
    opts=dict(learned_workload_models=models,learned_workload_channels=CHANNELS,
              learned_workload_audit=workload_audit)
    if mode=='combined':
        opts.update(explosive_pbp=pbp,explosive_audit=explosive_audit)
    return opts


def verify_application(mode,coverage,workload,explosive):
    if mode=='control':
        if workload or explosive:
            raise ValueError('Control received research adjustment')
        return
    assert_application(workload,CHANNELS)
    expected={(z['week'],z['game']) for z in coverage}
    applied={(z['week'],z['game'],z['team']) for z in workload}
    if ({(w,g) for w,g,_ in applied}!=expected or
        len(applied)!=2*len(expected) or len(workload)!=len(applied)):
        raise ValueError('Workload application does not cover both teams of every game')
    if mode=='workload':
        if explosive:
            raise ValueError('Workload-only arm received gain adjustment')
        return
    if not explosive or {z['channel'] for z in explosive}!={'receiving','rushing'}:
        raise ValueError('Combined engine missing actual receiving or rushing gain evidence')
    if any((z['week'],z['game'],z['team']) not in applied for z in explosive):
        raise ValueError('Gain application has no corresponding workload game/team')


def run(season,out):
    history,schedule,snaps,models,manifest=load_season_inputs(season)
    pbp=pd.read_parquet(PBP_RELEASE.format(season=season),columns=sorted(FIELDS))
    opts=dict(n_sims=1000,games_per_week=6,**OPTIONS)
    out.mkdir(parents=True,exist_ok=True)
    runs={}
    for mode in MODES:
        stats,coverage,events,workload,explosive=[],[],[],[],[]
        dk,errors=evaluate(history,schedule,snaps,season,WEEKS,stat_audit_rows=stats,
            coverage_rows=coverage,ceiling_audit_rows=events,audit_model_name=mode,
            **opts,**mode_options(mode,models,pbp,workload,explosive))
        if dk.empty or not stats or not events:
            raise ValueError(f'{mode}: no valid matched forecasts: {errors[:8]}')
        if mode!='control' and (coverage!=runs['control']['coverage'] or errors!=runs['control']['errors']):
            raise ValueError(f'{mode}: historical cohort changed: control={runs["control"]["errors"][:8]}, candidate={errors[:8]}')
        verify_application(mode,coverage,workload,explosive)
        runs[mode]=dict(dk=dk,stats=pd.DataFrame(stats),events=pd.DataFrame(events),
                        coverage=coverage,errors=errors,workload=workload,explosive=explosive)
        if workload:
            pd.DataFrame(workload).to_json(out/f'{mode}_workload_application.json',orient='records',indent=2)
        if explosive:
            pd.DataFrame(explosive).to_csv(out/f'{mode}_gain_application.csv',index=False)
        print('COMBINED_ARM',season,mode,len(dk),len(coverage),len(workload),len(explosive),flush=True)
    reports={}
    for left,right in COMPARISONS:
        a,b=runs[left],runs[right]
        name=f'{left}_vs_{right}'
        dk=pair_rows(a['dk'],b['dk'],KEYS,'actual_partial_dk',DK_FIELDS)
        stats=pair_rows(a['stats'],b['stats'],STATS,'actual',STAT_FIELDS)
        events=pair_rows(a['events'],b['events'],KEYS+['event'],'actual_event',['probability'])
        report=dict(report_for(dk,stats),season=season,comparison=name,
            events={str(k):event_grade(g) for k,g in events.groupby('event')},
            events_by_position={f'{p}.{e}':event_grade(g) for (p,e),g in events.groupby(['position','event'])})
        reports[name]=report
        dk.to_csv(out/f'{name}_dk.csv',index=False)
        stats.to_csv(out/f'{name}_stats.csv',index=False)
        events.to_csv(out/f'{name}_events.csv',index=False)
        print('COMBINED_REPORT',json.dumps(report,allow_nan=False),flush=True)
    result=dict(season=season,weeks=list(WEEKS),training=manifest,options=opts,
        skipped_games=runs['control']['errors'],coverage=runs['control']['coverage'],
        application_counts={k:dict(workload=len(v['workload']),explosive=len(v['explosive'])) for k,v in runs.items()},
        comparisons=reports,research_only=True,production_approved=False,
        limitations=['Retrospective seasons already inspected; not new independent prospective confirmation.',
            'Reconstructed historical pools, not actual DK salary or inactive snapshots; partial offensive DK scoring.',
            'No additional efficiency, volatility, red-zone or receiving TD research interventions.',
            'Closing market proxy and role defense settings fixed in all arms.',
            'Same seeds do not ensure identical downstream random draws when workload changes.',
            'Player prediction validation does not establish actual contest or lineup profitability.',
            'No release criteria changed; historical results require review before any live activation.'])
    (out/'report.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--season',type=int,choices=[2025,2026],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.season,a.output)
