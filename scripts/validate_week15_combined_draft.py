"""Real Week 15 salary inputs, isolated review-only acceptance; not entry approval."""
import argparse
import csv
import hashlib
import io
import json
import os
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from ai2_nfl_oneclick import build_oneclick_portfolio,_slate_week
from ai2_nfl_unified_availability import prepare_unified_nfl_availability
from ai2_nfl_availability_auto import select_nfl_engine_from_sources
from ai2_nfl_combined_draft import MODE,load_combined_inputs
from ai2_nfl_lineup import check_classic_lineup
from ai2_nfl_qb_audit import qb_and_partners
from ai2_nfl_matchups import canonical_team

def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False)+'\n')

def run(day,out):
    count,games,expected_rows=(15,11,577) if day=='sunday' else (4,2,104)
    fixture=Path(f'tests/fixtures/2026_week15_{day}_dk_slate.csv')
    payload=fixture.read_bytes()
    now=datetime.now(timezone.utc).isoformat()
    saved=(fixture.name,payload,now)
    season,week=_slate_week(saved)
    rows=list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))
    by_id={r['ID']:r for r in rows}
    matchups={r['Game Info'].split()[0] for r in rows}
    if ((season,week)!=(2026,15) or len(rows)!=expected_rows or
        len(by_id)!=len(rows) or len(matchups)!=games):
        raise ValueError('Unexpected real salary fixture identity or slate size')
    out.mkdir(parents=True,exist_ok=True)
    meta=dict(day=day,season=season,week=week,count=count,seed=42,
              input_rows=len(rows),games=sorted(matchups),
              salary_fixture_sha256=hashlib.sha256(payload).hexdigest(),
              source='User-provided DK salary fixture, text representation',
              started_utc=now,commit=os.environ.get('GITHUB_SHA'),
              review_only=True,production_approved=False,entry_ready=False,
              final_game_day_status_verified=False,
              note='Wednesday pregame research; not a final active roster or independent accuracy result.')
    write(out/'run_manifest.json',meta)
    # Match the actual unified application source selection, without loading
    # or altering its persistent user uploads or approved lineup storage.
    context=prepare_unified_nfl_availability(saved,season=season,week=week,
        data_dir=out/'isolated_source_captures')
    mode,reason=select_nfl_engine_from_sources(context)
    write(out/'availability_precheck.json',context.get('report',{}))
    bundle=load_combined_inputs(season,week)
    write(out/'combined_input_manifest.json',bundle['manifest'])
    # User explicitly authorized small-slate exposure relaxation to obtain
    # four Saturday drafts. 50% already failed twice on this exact fixture.
    # Try 3/4 first, then 4/4 only if the entire portfolio is infeasible.
    # Sunday remains unchanged. Never relax salary, roles, DST conflicts,
    # roster legality, or the independent final portfolio checks.
    attempts=[]
    for limit in ((.75,1.) if day=='saturday' else (None,)):
        try:
            result=build_oneclick_portfolio(saved,count=count,seed=42,
                simulation_mode=mode,availability_context=context,
                draft_manual_review=True,draft_combined_engine=True,
                combined_inputs=bundle,draft_role_defense_strength=1.,
                retain_review_worlds=(day=='sunday'),
                small_slate_exposure=limit)
        except ValueError as exc:
            attempts.append(dict(exposure_limit=limit,status='FAILED',reason=str(exc)))
            write(out/'portfolio_attempts.json',attempts)
            if not (day=='saturday' and limit==.75 and
                    'solver_status=2' in str(exc)):
                raise
            continue
        attempts.append(dict(exposure_limit=limit,status='COMPLETE'))
        write(out/'portfolio_attempts.json',attempts)
        break
    else:
        raise ValueError('No complete portfolio with authorized Saturday exposure limits')
    report=result['combined_engine_intelligence']
    if report['mode']!=MODE or not result['draft_manual_review_only']:
        raise ValueError('Combined engine review-only identity missing')
    # Preserve generic model worlds (not any user's manually chosen lineup)
    # for exact fixed-roster re-scoring, including shared game correlations.
    # This is a research artifact only; it never changes app data or approvals.
    if day=='sunday':
        import numpy as np
        worlds=result['fixed_roster_review_worlds']
        ids=np.asarray(worlds['ids'],dtype=str)
        selection=np.asarray(worlds['selection'],dtype=float)
        holdout=np.asarray(worlds['holdout'],dtype=float)
        if (selection.shape!=(7000,len(ids)) or holdout.shape!=(3000,len(ids))
                or len(set(ids))!=len(ids) or not np.isfinite(selection).all()
                or not np.isfinite(holdout).all() or np.shares_memory(selection,holdout)):
            raise ValueError('Invalid fixed-roster review worlds')
        np.savez_compressed(out/'fixed_roster_review_worlds.npz',
                            ids=ids,selection=selection,holdout=holdout)
    write(out/'engine_application.json',report)
    write(out/'paired_player_projections.json',result['paired_combined_projections'])
    write(out/'player_simulation_audit.json',result['player_simulation_audit'])
    write(out/'pregame_sources.json',result['pregame_report'])
    write(out/'market_sources.json',result['market_scoring_report'])
    write(out/'qb_selection.json',result['qb_selection_audit'])
    write(out/'pool_coverage.json',result['audit'].get('player_pool_coverage',[]))
    write(out/'projection_review_flags.json',result.get('projection_review_flags',[]))
    write(out/'role_projection_anomalies.json',result.get('role_projection_anomalies',[]))
    expected_teams={canonical_team(r['TeamAbbrev']) for r in rows}
    modeled_teams={canonical_team(t) for t in report['simulated_teams']}
    if modeled_teams!=expected_teams:
        raise ValueError(f'Missing simulated slate teams: {sorted(expected_teams-modeled_teams)}')
    if len(result['ranked'])!=count or len(result['summary'])!=count:
        raise ValueError('Incomplete research portfolio')
    exposures=Counter(); rosters=[]; reviewed=[]
    blocked={'OUT','O','IR','INACTIVE','SUSPENDED','PUP','NFI','DOUBTFUL','D'}
    for choice in result['ranked']:
        roster=choice['candidate']['players']
        issues=check_classic_lineup(roster,salary_floor=49600)
        if issues:
            raise ValueError(f'Illegal roster: {issues}')
        ids={str(p['ID']) for p in roster}
        if any(ident not in by_id for ident in ids):
            raise ValueError('Non-slate player in review portfolio')
        if any(int(p['Salary'])!=int(by_id[str(p['ID'])]['Salary']) for p in roster):
            raise ValueError('Roster salary does not match source')
        if any(str(by_id[i].get('Status','')).strip().upper() in blocked for i in ids):
            raise ValueError('Salary-file unavailable player in roster')
        if any(str(p.get('dk_status','')).strip().upper() in blocked for p in roster):
            raise ValueError('Effective unavailable player in roster')
        if ids in rosters:
            raise ValueError('Duplicate portfolio roster')
        rosters.append(ids); exposures.update(ids)
        qb,partners=qb_and_partners(roster)
        reviewed.append(dict(qb=qb['Name'],pass_partners=[p['Name'] for p in partners],
                             players=[dict(name=p['Name'],team=p['TeamAbbrev'],
                                           position=p['Position'],salary=p['Salary'],
                                           status=p.get('dk_status')) for p in roster]))
    exposure_limit=float(result['pregame_report']['portfolio_exposure_limit'])
    if max(exposures.values())>int(count*exposure_limit):
        raise ValueError('Portfolio exposure limit exceeded')
    overlap=max((len(a&b) for i,a in enumerate(rosters) for b in rosters[:i]),default=0)
    if overlap>(7 if day=='saturday' else 4):
        raise ValueError(f'Unexpected portfolio overlap: {overlap}')
    if len(list(csv.reader(io.StringIO(result['csv']))))!=count+1:
        raise ValueError('Incomplete DK export format')
    # Save named diagnostic results, not entry uploads or approvals.
    write(out/'review_portfolio.json',reviewed)
    write(out/'review_summary.json',result['summary'])
    summary=dict(meta,software_validation='PASS',engine_mode=mode,source_selection_reason=reason,
        completed_lineups=len(rosters),simulated_teams=len(modeled_teams),
        applied_gain_count=report['applied_gain_count'],applied_workload=report['applied_workload_non_neutral'],
        paired_players=report['paired_player_count'],exposure_limit=exposure_limit,
        maximum_appearances=max(exposures.values()),maximum_overlap=overlap,
        stacked_lineups=sum(bool(x['pass_partners']) for x in reviewed),
        injury_status_coverage_incomplete=result['official_injury_status_coverage_incomplete'],
        availability=result['availability_intelligence'],market_games=result['market_scoring_report']['games_with_market'],
        completed_utc=datetime.now(timezone.utc).isoformat())
    write(out/'run_manifest.json',summary)
    print('WEEK15_REVIEW',json.dumps(summary,default=str,allow_nan=False),flush=True)
    if day=='saturday':
        print('SATURDAY_REVIEW_ROSTERS',json.dumps(reviewed,default=str,allow_nan=False),flush=True)
        print('SATURDAY_REVIEW_PROJECTIONS',json.dumps(result['summary'],default=str,allow_nan=False),flush=True)
        print('SATURDAY_EXPOSURE_ATTEMPTS',json.dumps(attempts,default=str),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--day',choices=['sunday','saturday'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.day,a.output)
