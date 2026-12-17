"""One-change historical comparison for learned game-efficiency residuals.

Fit 2025 W5-14, select channels on 2025 W15-18, evaluate 2026 W5-14.
Use fixed reconstructed player pools and fixed workload-free rebuilt settings
in both arms so efficiency lift is isolated. No production activation.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from props_data import fetch_weekly
from ai2_nfl_snap_roles import fetch_snap_counts
from ai2_nfl_learned_game_efficiency import conditional_rows,train_drivers,conditional_mae,CHANNELS,FEATURES
from scripts.backtest_nfl_player_dk_means import GAMES_SOURCE,evaluate
from scripts.backtest_nfl_learned_workload_simulator import OPTIONS,KEYS,STATS,pair_rows
from scripts.backtest_nfl_workload_ablation import report_for,DK_FIELDS,STAT_FIELDS


def run(out):
    history=fetch_weekly([2024,2025,2026])
    schedule=pd.read_csv(GAMES_SOURCE)
    snaps=fetch_snap_counts([2025,2026])
    opts=dict(n_sims=1000,games_per_week=6,**OPTIONS)
    train_stats=[]
    train,train_errors=evaluate(history,schedule,snaps,2025,range(5,19),
        stat_audit_rows=train_stats,audit_model_name='driver_training',**opts)
    if train.empty:
        raise ValueError(f'Missing driver training simulations: {train_errors}')
    models,training=train_drivers(conditional_rows(train_stats,schedule))
    print('LEARNED_EFFICIENCY_TRAINING',json.dumps(training,allow_nan=False),flush=True)
    base_stats,new_stats,base_cov,new_cov,audit=[],[],[],[],[]
    weeks=list(range(5,15))
    base,base_errors=evaluate(history,schedule,snaps,2026,weeks,
        stat_audit_rows=base_stats,coverage_rows=base_cov,audit_model_name='base',**opts)
    new,new_errors=evaluate(history,schedule,snaps,2026,weeks,
        stat_audit_rows=new_stats,coverage_rows=new_cov,audit_model_name='learned',
        learned_efficiency_models=models,learned_efficiency_audit=audit,**opts)
    if base_errors!=new_errors or base_cov!=new_cov:
        raise ValueError('Efficiency experiment changed the matched population')
    if not audit:
        raise ValueError('Missing engine application audit')
    for channel in CHANNELS:
        nonneutral=sum(abs(z['factors'][channel]-1.)>1e-9 for z in audit)
        if not training[channel]['enabled'] and nonneutral:
            raise ValueError('Disabled efficiency channel was applied')
        if training[channel]['enabled'] and not nonneutral:
            raise ValueError('Selected efficiency channel never affected engine')
        training[channel]['applied_team_games']=nonneutral
    dk=pair_rows(base,new,KEYS,'actual_partial_dk',DK_FIELDS)
    stats=pair_rows(pd.DataFrame(base_stats),pd.DataFrame(new_stats),STATS,'actual',STAT_FIELDS)
    conditional=conditional_rows(base_stats,schedule)
    conditional_test={}
    for channel in CHANNELS:
        subset=[r for r in conditional if r['channel']==channel]
        conditional_test[channel]=dict(n=len(subset),
            baseline_mae=conditional_mae(subset,[0.]*len(FEATURES)),
            candidate_mae=conditional_mae(subset,models[channel]))
    report=dict(report_for(dk,stats),training=training,conditional_2026=conditional_test,
        evaluation_weeks=weeks,training_skips=train_errors,evaluation_skips=base_errors,
        engine_application=audit,coverage=base_cov,research_only=True,production_approved=False,
        limitations=['Retrospective 2025/2026 seasons previously studied; not independent prospective confirmation.',
        'Closing lines are pregame proxies, fixed dome classification only; no archived forecast weather.',
        'Reconstructed player pools; observed-player partial offensive scoring, no exact salaries/injuries, no contest ROI.',
        'Existing market and role defense effects are held fixed; learned residuals are trained against them.',
        'Same seed does not guarantee unchanged downstream RNG draws after catch probabilities change.',
        'No new touchdown-allocation model; touchdowns are graded for downstream effects.',
        'Workload enhancement is not stacked in this experiment.'])
    out.mkdir(parents=True,exist_ok=True)
    dk.to_csv(out/'paired_dk.csv',index=False)
    stats.to_csv(out/'paired_stats.csv',index=False)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('LEARNED_EFFICIENCY_REPORT',json.dumps({k:v for k,v in report.items()
        if k not in ('coverage','engine_application')},allow_nan=False),flush=True)


if __name__=='__main__':
    run(Path('learned-efficiency-results'))
