"""Isolated paired tests: empirical per-play gains and existing TD allocation."""
import argparse
import json
from pathlib import Path
import pandas as pd
from props_data import fetch_weekly
from ai2_nfl_snap_roles import fetch_snap_counts
from ai2_nfl_pbp_drives import PBP_RELEASE
from ai2_nfl_explosive_plays import FIELDS
from ai2_nfl_redzone_usage import FIELDS as RZ_FIELDS
from scripts.backtest_nfl_player_dk_means import GAMES_SOURCE,evaluate
from scripts.backtest_nfl_learned_workload_simulator import OPTIONS,KEYS,STATS,pair_rows
from scripts.backtest_nfl_workload_ablation import report_for,DK_FIELDS,STAT_FIELDS
from scripts.backtest_nfl_receiver_volatility import event_grade

MODES=('explosive','redzone_only','catch_td_only')


def mode_options(mode,pbp,audit):
    # The existing engine deliberately rejects simultaneous red-zone and
    # historical TD weights. Test each separately; do not bypass that guard.
    if mode=='explosive':
        return dict(explosive_pbp=pbp,explosive_audit=audit)
    if mode=='redzone_only':
        return dict(redzone_pbp=pbp,redzone_strength=.5)
    if mode=='catch_td_only':
        return dict(receiving_td_weight=.5)
    raise ValueError('Unknown research mode')


def run(season,out):
    history=fetch_weekly([season-1,season])
    schedule=pd.read_csv(GAMES_SOURCE)
    snaps=fetch_snap_counts([season])
    pbp=pd.read_parquet(PBP_RELEASE.format(season=season),columns=sorted(FIELDS|RZ_FIELDS))
    options=dict(n_sims=1000,games_per_week=6,**OPTIONS)
    weeks=list(range(5,15))
    def sample(**kw):
        s,c,e=[],[],[]
        dk,err=evaluate(history,schedule,snaps,season,weeks,stat_audit_rows=s,
            coverage_rows=c,ceiling_audit_rows=e,**options,**kw)
        return dk,s,c,e,err
    base,bs,bc,be,err=sample()
    out.mkdir(parents=True,exist_ok=True)
    reports={}
    for mode in MODES:
        audit=[]
        kw=mode_options(mode,pbp,audit)
        new,ns,nc,ne,err2=sample(**kw)
        if err!=err2 or bc!=nc:
            base_games={(z['week'],z['game']) for z in bc}
            new_games={(z['week'],z['game']) for z in nc}
            raise ValueError(f'{mode}: Different historical evaluation cohort; '
                f'baseline errors={err[:8]}; candidate errors={err2[:8]}; '
                f'missing games={sorted(base_games-new_games)[:8]}; '
                f'extra games={sorted(new_games-base_games)[:8]}')
        if mode=='explosive' and (not audit or set(z['channel'] for z in audit)!={'receiving','rushing'}):
            raise ValueError('Missing applied per-play gain evidence')
        dk=pair_rows(base,new,KEYS,'actual_partial_dk',DK_FIELDS)
        stats=pair_rows(pd.DataFrame(bs),pd.DataFrame(ns),STATS,'actual',STAT_FIELDS)
        events=pair_rows(pd.DataFrame(be),pd.DataFrame(ne),KEYS+['event'],'actual_event',['probability'])
        report=dict(report_for(dk,stats),season=season,mode=mode,skipped_games=err,
            event_metrics={k:event_grade(g) for k,g in events.groupby('event')},
            events_by_position={f'{p}.{e}':event_grade(g) for (p,e),g in events.groupby(['position','event'])},
            application_count=len(audit),research_only=True,production_approved=False,
            limitations=['Reconstructed pools and partial offensive DK scoring.',
                         'Empirical gains normalized to existing pregame means and reconciled to QB yards.',
                         'TD arms separately test existing red-zone and catch-TD weights, not a new team scoring model.',
                         'No candidate stacking or tuning on 2025/26 results; retrospective evidence only.'])
        dk.to_csv(out/f'{mode}_dk.csv',index=False)
        stats.to_csv(out/f'{mode}_stats.csv',index=False)
        events.to_csv(out/f'{mode}_events.csv',index=False)
        if audit:
            pd.DataFrame(audit).to_csv(out/f'{mode}_application.csv',index=False)
        reports[mode]=report
        print('EXPLOSIVE_REPORT',json.dumps(report,allow_nan=False),flush=True)
    (out/'report.json').write_text(json.dumps(reports,indent=2,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--season',type=int,required=True,choices=[2025,2026])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.season,a.output)
