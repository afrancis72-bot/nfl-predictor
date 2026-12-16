"""Expanded, paired learned-workload ablation; research only.

Fixed training cutoff: start of evaluation season. Fixed chronological test
windows, six Sunday games per week sorted by game ID, and 1,000 worlds per
game and variant. The control and all three interventions share the same
pregame inputs and random seed. No variant selection or release occurs here.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from props_data import fetch_weekly
from ai2_nfl_snap_roles import fetch_snap_counts
from ai2_nfl_workload_training import fit_pregame
from scripts.backtest_nfl_player_dk_means import GAMES_SOURCE, evaluate
from scripts.backtest_nfl_learned_workload_simulator import OPTIONS, KEYS, STATS, pair_rows, grade

MODES={'carries_only':('carries',),'targets_only':('targets',),
       'full_workload':('carries','targets')}
WINDOWS={'early':list(range(5,10)), 'late':list(range(10,15))}
DK_FIELDS=['simulated_mean_dk','simulated_p90_dk']
STAT_FIELDS=['predicted_mean','predicted_p90']


def assert_application(audit, channels):
    if not audit or not all(x['ledger_present'] for x in audit):
        raise ValueError('Missing engine workload ledger')
    for channel in ('carries','targets'):
        count=sum(x['nonneutral_by_channel'][channel] for x in audit)
        if (channel in channels and count==0) or (channel not in channels and count!=0):
            raise ValueError(f'Unexpected application for {channel}: {count}')


def score(g, actual, mean, p90):
    report=grade(g,actual,mean,p90)
    y=g[actual].to_numpy(float)
    def pin(q):
        d=y-q
        return np.maximum(.9*d,-.1*d)
    delta=pin(g[p90+'_base'].to_numpy(float))-pin(g[p90+'_learned'].to_numpy(float))
    grouped=g.assign(delta=delta).groupby(['season','week','game']).delta.agg(['sum','count']).to_numpy(float)
    if len(grouped)>=5:
        idx=np.random.default_rng(42).integers(0,len(grouped),size=(2000,len(grouped)))
        totals=grouped[idx].sum(axis=1)
        report['p90_pinball_improvement_game_cluster_ci95']=np.percentile(
            totals[:,0]/totals[:,1],[2.5,97.5]).tolist()
    return report


def report_for(dk, stats):
    def dg(g): return score(g,'actual_partial_dk',*DK_FIELDS)
    def sg(g): return score(g,'actual',*STAT_FIELDS)
    return dict(matched_games=int(dk[['season','week','game']].drop_duplicates().shape[0]),
        dk_overall=dg(dk),dk_by_position={str(p):dg(g) for p,g in dk.groupby('position')},
        dk_by_week={str(w):dg(g) for w,g in dk.groupby('week')},
        stats_by_stat={str(s):sg(g) for s,g in stats.groupby('stat')},
        stats_by_position={f'{p}.{s}':sg(g) for (p,s),g in stats.groupby(['position','stat'])})


def load_season_inputs(season):
    history=fetch_weekly(range(2023,season+1))
    schedule=pd.read_csv(GAMES_SOURCE)
    snaps=fetch_snap_counts([season])
    models,manifest=fit_pregame(history,season,1)
    return history,schedule,snaps,models,manifest


def run_season(season,out):
    # Both windows must consume the exact same in-memory feed snapshot and
    # fitted model, not independent downloads of mutable historical releases.
    inputs=load_season_inputs(season)
    print('FROZEN_SEASON_TRAINING',season,json.dumps(inputs[-1],allow_nan=False),flush=True)
    for window in WINDOWS:
        run_window(season,window,out/f'workload-ablation-{season}-{window}',inputs)


def run_window(season,window,out,inputs):
    history,schedule,snaps,models,manifest=inputs
    weeks=WINDOWS[window]
    options=dict(n_sims=1000,games_per_week=6,**OPTIONS)
    base_stats,base_cov=[],[]
    base,base_errors=evaluate(history,schedule,snaps,season,weeks,
        stat_audit_rows=base_stats,coverage_rows=base_cov,audit_model_name='base',**options)
    out.mkdir(parents=True,exist_ok=True)
    report=dict(season=season,window=window,weeks=weeks,options=options,
                training=manifest,skipped_games=base_errors,coverage=base_cov,modes={})
    for mode,channels in MODES.items():
        stats,cov,audit=[],[],[]
        new,errors=evaluate(history,schedule,snaps,season,weeks,stat_audit_rows=stats,
            coverage_rows=cov,audit_model_name=mode,learned_workload_models=models,
            learned_workload_channels=channels,learned_workload_audit=audit,**options)
        if errors!=base_errors or cov!=base_cov:
            raise ValueError(f'{mode}: coverage mismatch')
        assert_application(audit,channels)
        paired=pair_rows(base,new,KEYS,'actual_partial_dk',DK_FIELDS)
        paired_stats=pair_rows(pd.DataFrame(base_stats),pd.DataFrame(stats),STATS,'actual',STAT_FIELDS)
        paired.to_csv(out/f'{mode}_dk.csv',index=False)
        paired_stats.to_csv(out/f'{mode}_stats.csv',index=False)
        report['modes'][mode]=dict(report_for(paired,paired_stats),application=audit)
        print('ABLATION_WINDOW',season,window,mode,json.dumps(
            report['modes'][mode]['dk_overall'],allow_nan=False),flush=True)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))


def aggregate(root,out):
    report={'research_only':True,'production_approved':False,'seasons':{},
            'limitations':['Reconstructed prior-week player pools, not archived salary or injury snapshots.',
                'Partial offensive DK scoring; observed-player cohort only, no DST or contest ROI.',
                'Closing lines are retrospective pregame proxies.',
                'Historical periods already available to researchers, not independent prospective confirmation.',
                'Same seeds do not guarantee identical downstream RNG draws after allocation changes.',
                'Six Sunday games per week selected by game ID; identical rule in both variants and seasons.']}
    for season in (2025,2026):
        parts=[root/f'workload-ablation-{season}-{w}' for w in WINDOWS]
        manifests=[json.loads((p/'report.json').read_text()) for p in parts]
        if len({m['training']['training_sha256'] for m in manifests})!=1:
            raise ValueError(f'Training inputs differ across {season} windows: '+
                str([(m['window'],m['training']['training_sha256']) for m in manifests]))
        entry=dict(windows={m['window']:dict(weeks=m['weeks'],skipped_games=m['skipped_games'])
                            for m in manifests},modes={})
        for mode in MODES:
            dk=pd.concat([pd.read_csv(p/f'{mode}_dk.csv') for p in parts],ignore_index=True)
            stats=pd.concat([pd.read_csv(p/f'{mode}_stats.csv') for p in parts],ignore_index=True)
            if dk.duplicated(KEYS).any() or stats.duplicated(STATS).any():
                raise ValueError('Overlapping evaluation cohorts')
            entry['modes'][mode]=report_for(dk,stats)
            print('ABLATION_SEASON',season,mode,json.dumps({
                'games':entry['modes'][mode]['matched_games'],
                'dk':entry['modes'][mode]['dk_overall'],
                'positions':entry['modes'][mode]['dk_by_position'],
                'stats':entry['modes'][mode]['stats_by_stat']},allow_nan=False),flush=True)
        report['seasons'][str(season)]=entry
    out.mkdir(parents=True,exist_ok=True)
    (out/'ablation_report.json').write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--season',type=int,choices=[2025,2026])
    parser.add_argument('--window',choices=WINDOWS)
    parser.add_argument('--aggregate',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.aggregate:
        aggregate(args.aggregate,args.output)
    elif args.season:
        if args.window:
            run_window(args.season,args.window,args.output,load_season_inputs(args.season))
        else:
            run_season(args.season,args.output)
    else:
        parser.error('Supply season (optionally window), or aggregate')
