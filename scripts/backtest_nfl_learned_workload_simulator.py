"""Paired historical simulator workload experiment (research only).

Same reconstructed pregame player pool, observed history, environment, market
proxy, defensive settings, game IDs and RNG seeds. Only the learned-workload
intervention changes. Models are fitted before the entire test-season block,
not to the games being graded. This is not an archived contest replay.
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
from scripts.backtest_nfl_rebuild_comparison import KEYS

WEEKS = list(range(10, 15))
STATS = KEYS + ['stat']
# Fixed prior rebuild benchmark settings, NOT a verified live app snapshot.
OPTIONS = dict(rebuild=True, market_weight=.75, historical_spreads=True,
               draft_personnel=True, other_yard_strength=.7,
               role_defense_strength=1.)


def pair_rows(base, enhanced, keys, actual, fields):
    if base.empty or enhanced.empty:
        raise ValueError('Empty simulator comparison')
    if base.duplicated(keys).any() or enhanced.duplicated(keys).any():
        raise ValueError('Duplicate comparison identity')
    joined = base[keys+[actual]+fields].merge(
        enhanced[keys+[actual]+fields], on=keys, how='outer',
        suffixes=('_base','_learned'), indicator=True, validate='one_to_one')
    if not joined['_merge'].eq('both').all():
        raise ValueError('Simulator variants have different matched cohorts')
    if not np.array_equal(joined[actual+'_base'], joined[actual+'_learned']):
        raise ValueError('Actual outcomes disagree')
    joined[actual] = joined.pop(actual+'_base')
    return joined.drop(columns=['_merge',actual+'_learned'])


def grade(g, actual, mean, p90):
    y = g[actual].to_numpy(float)
    report = {'n': len(g)}
    for label in ('base','learned'):
        p = g[mean+'_'+label].to_numpy(float)
        q = g[p90+'_'+label].to_numpy(float)
        if not all(np.isfinite(x).all() for x in (y,p,q)):
            raise ValueError('Nonfinite forecast or actual')
        e = p-y
        report[label] = dict(mae=float(np.abs(e).mean()),
                             rmse=float(np.sqrt(np.mean(e**2))),
                             bias=float(e.mean()),
                             p90_coverage=float(np.mean(y<=q)),
                             p90_pinball=float(np.maximum(.9*(y-q),-.1*(y-q)).mean()))
    # Paired difference, positive = improvement. Resample games, not players.
    clustered = g.assign(
        delta=np.abs(g[mean+'_base']-g[actual])-np.abs(g[mean+'_learned']-g[actual])
    ).groupby(['season','week','game']).delta.agg(['sum','count']).to_numpy(float)
    report['mae_improvement'] = report['base']['mae']-report['learned']['mae']
    report['p90_pinball_improvement'] = report['base']['p90_pinball']-report['learned']['p90_pinball']
    if len(clustered)>=5:
        idx=np.random.default_rng(42).integers(0,len(clustered),size=(2000,len(clustered)))
        totals=clustered[idx].sum(axis=1)
        report['mae_improvement_game_cluster_ci95'] = np.percentile(
            totals[:,0]/totals[:,1],[2.5,97.5]).tolist()
    return report


def run(season, output, *, n_sims=1000, games_per_week=3):
    history=fetch_weekly(range(2023,season+1))
    schedule=pd.read_csv(GAMES_SOURCE)
    snaps=fetch_snap_counts([season])
    models, manifest=fit_pregame(history,season,1)
    base_stats, learned_stats, base_cov, learned_cov, application = [],[],[],[],[]
    common=dict(n_sims=n_sims,games_per_week=games_per_week,**OPTIONS)
    base, base_errors=evaluate(history,schedule,snaps,season,WEEKS,
        stat_audit_rows=base_stats,coverage_rows=base_cov,audit_model_name='base',**common)
    learned, learned_errors=evaluate(history,schedule,snaps,season,WEEKS,
        stat_audit_rows=learned_stats,coverage_rows=learned_cov,audit_model_name='learned',
        learned_workload_models=models,learned_workload_audit=application,**common)
    if base_errors != learned_errors or base_cov != learned_cov:
        raise ValueError(f'Variant coverage mismatch: {base_errors} vs {learned_errors}')
    if not application or not all(a['ledger_present'] for a in application):
        raise ValueError('Missing learned workload engine ledger')
    if not any(a['nonneutral_channels'] for a in application):
        raise ValueError('No non-neutral workload factors applied')
    dk=pair_rows(base,learned,KEYS,'actual_partial_dk',
                 ['simulated_mean_dk','simulated_p90_dk'])
    stats=pair_rows(pd.DataFrame(base_stats),pd.DataFrame(learned_stats),STATS,
                    'actual',['predicted_mean','predicted_p90'])
    def dk_grade(g): return grade(g,'actual_partial_dk','simulated_mean_dk','simulated_p90_dk')
    def stat_grade(g): return grade(g,'actual','predicted_mean','predicted_p90')
    report=dict(season=season,weeks=WEEKS,n_sims=n_sims,games_per_week=games_per_week,
        options=OPTIONS,training=manifest,skipped_games=base_errors,
        matched_games=int(dk[['season','week','game']].drop_duplicates().shape[0]),
        dk_overall=dk_grade(dk),
        dk_by_position={str(p):dk_grade(g) for p,g in dk.groupby('position')},
        dk_by_week={str(w):dk_grade(g) for w,g in dk.groupby('week')},
        stats_by_position={f'{p}.{s}':stat_grade(g) for (p,s),g in stats.groupby(['position','stat'])},
        stats_by_stat={str(s):stat_grade(g) for s,g in stats.groupby('stat')},
        engine_application=application,coverage=base_cov,
        limitations=['Reconstructed historical player pool; no archived salaries or injury snapshots.',
                     'Partial offensive DK scoring, no DST; missing actual player rows are not assumed zero.',
                     'Closing lines are retrospective pregame proxies.',
                     'Historical seasons previously examined; not an untouched prospective holdout.',
                     'Fixed rebuilt benchmark options, not a verified production config or ROI test.'])
    output.mkdir(parents=True,exist_ok=True)
    dk.to_csv(output/'paired_dk.csv',index=False)
    stats.to_csv(output/'paired_stats.csv',index=False)
    (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('WORKLOAD_SIMULATOR_REPORT',json.dumps({k:v for k,v in report.items()
        if k not in ('engine_application','coverage','training')},allow_nan=False),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--season',type=int,choices=[2025,2026],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.season,args.output)
