"""Paired research of player-specific receiving efficiency dispersion."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from props_data import fetch_weekly
from ai2_nfl_snap_roles import fetch_snap_counts
from scripts.backtest_nfl_player_dk_means import GAMES_SOURCE,evaluate
from scripts.backtest_nfl_learned_workload_simulator import OPTIONS,KEYS,STATS,pair_rows
from scripts.backtest_nfl_workload_ablation import report_for,DK_FIELDS,STAT_FIELDS


def event_grade(g):
    y=g.actual_event.to_numpy(float)
    a=g.probability_base.to_numpy(float)
    b=g.probability_learned.to_numpy(float)
    if not np.isin(y,[0,1]).all() or not all(np.isfinite(p).all() and ((p>=0)&(p<=1)).all() for p in (a,b)):
        raise ValueError('Invalid probability comparison')
    d=(a-y)**2-(b-y)**2
    result=dict(n=len(g),actual_rate=float(y.mean()),base_rate=float(a.mean()),
        candidate_rate=float(b.mean()),base_brier=float(np.mean((a-y)**2)),
        candidate_brier=float(np.mean((b-y)**2)),brier_improvement=float(d.mean()))
    grouped=g.assign(delta=d).groupby(['season','week','game']).delta.agg(['sum','count']).to_numpy(float)
    if len(grouped)>=5:
        idx=np.random.default_rng(42).integers(0,len(grouped),size=(2000,len(grouped)))
        totals=grouped[idx].sum(axis=1)
        result['brier_improvement_ci95']=np.percentile(totals[:,0]/totals[:,1],[2.5,97.5]).tolist()
    return result


def run(season,out):
    history=fetch_weekly([season-1,season])
    schedule=pd.read_csv(GAMES_SOURCE)
    snaps=fetch_snap_counts([season])
    options=dict(n_sims=1000,games_per_week=6,**OPTIONS)
    weeks=list(range(5,15))
    bs,ns,bc,nc,be,ne,audit=[],[],[],[],[],[],[]
    base,err=evaluate(history,schedule,snaps,season,weeks,stat_audit_rows=bs,
        coverage_rows=bc,ceiling_audit_rows=be,**options)
    new,err2=evaluate(history,schedule,snaps,season,weeks,stat_audit_rows=ns,
        coverage_rows=nc,ceiling_audit_rows=ne,receiver_volatility_enabled=True,
        volatility_audit=audit,**options)
    if err!=err2 or bc!=nc:
        raise ValueError('Ceiling comparison changed cohort or errors')
    sigmas=[v for row in audit for v in row['sigmas'].values()]
    if not sigmas or not any(abs(v-.14)>1e-9 for v in sigmas):
        raise ValueError('No measured receiver volatility reached the engine')
    dk=pair_rows(base,new,KEYS,'actual_partial_dk',DK_FIELDS)
    stats=pair_rows(pd.DataFrame(bs),pd.DataFrame(ns),STATS,'actual',STAT_FIELDS)
    events=pair_rows(pd.DataFrame(be),pd.DataFrame(ne),KEYS+['event'],'actual_event',['probability'])
    report=dict(report_for(dk,stats),season=season,weeks=weeks,skipped_games=err,
        event_metrics={k:event_grade(g) for k,g in events.groupby('event')},
        events_by_position={f'{p}.{e}':event_grade(g) for (p,e),g in events.groupby(['position','event'])},
        sigma_summary=dict(n=len(sigmas),changed=sum(abs(v-.14)>1e-9 for v in sigmas),
                           min=min(sigmas),max=max(sigmas),mean=float(np.mean(sigmas))),
        application=audit,coverage=bc,research_only=True,production_approved=False,
        limitations=['Reconstructed historical pools, observed players only, partial DK scoring.',
        'Same prior-week rules and seeds in both arms; no workload or efficiency candidate stacked.',
        'Fixed shrinkage and bounds, no tuning on either evaluation block.',
        'Game-level receiving efficiency variation, not measured explosive plays or a new TD model.',
        'Same seeds are not a guarantee of independent random-number streams.',
        'No prospective contest or lineup ROI evidence.'])
    out.mkdir(parents=True,exist_ok=True)
    dk.to_csv(out/'paired_dk.csv',index=False)
    stats.to_csv(out/'paired_stats.csv',index=False)
    events.to_csv(out/'paired_ceiling_events.csv',index=False)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('CEILING_REPORT',json.dumps({k:v for k,v in report.items() if k not in ('coverage','application')},allow_nan=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--season',type=int,choices=[2025,2026],required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(args.season,args.output)
