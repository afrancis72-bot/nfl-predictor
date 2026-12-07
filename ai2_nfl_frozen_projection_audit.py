"""Postgame research audit of frozen NFL manifest means/P90s; not certification."""
from datetime import datetime
import numpy as np
import pandas as pd


def audit_frozen_manifest(manifest, actuals, *, season, week, kickoff_utc):
    """actuals: ID, season, week, actual_dk. Missing IDs stay unresolved.

    The caller must independently verify actual IDs, scoring and first slate kickoff.
    Uses only saved forecasts, never a retrospective rerun. Extra actual IDs are ignored.
    """
    def timestamp(value):
        t = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
        if t.tzinfo is None:
            raise ValueError('Timezone-aware timestamps required')
        return t
    if timestamp(manifest['generated_utc']) >= timestamp(kickoff_utc):
        raise ValueError('Forecast was not frozen before slate kickoff')
    f = pd.DataFrame(manifest['paired_matchup_projections']).rename(columns={'player_id': 'ID'})
    a = pd.DataFrame(actuals).copy()
    for x in (f, a):
        if x.empty or not ((x['season'] == season) & (x['week'] == week)).all():
            raise ValueError('Missing or mismatched season/week')
        x['ID'] = x['ID'].astype('string').str.strip()
        if x['ID'].isna().any() or x['ID'].eq('').any() or x['ID'].duplicated().any():
            raise ValueError('Missing or duplicate ID')
    for x, fields in ((f, ['adjusted_mean','adjusted_p90','neutral_mean','neutral_p90']), (a, ['actual_dk'])):
        for col in fields:
            x[col] = pd.to_numeric(x[col], errors='raise')
            if not np.isfinite(x[col].to_numpy(dtype=float)).all():
                raise ValueError('Nonfinite forecast or actual: '+col)
    rows = f.merge(a[['ID','actual_dk']], on='ID', how='left', validate='one_to_one')
    rows['matched'] = rows['actual_dk'].notna()
    rows['error'] = rows['adjusted_mean'] - rows['actual_dk']
    rows['abs_error'] = rows['error'].abs()
    def metrics(group):
        m = group[group['matched']]
        n = len(m)
        result = {'projected': len(group), 'matched': n, 'unresolved': len(group)-n,
                  'coverage': n/len(group) if len(group) else None}
        if not n:
            return result
        result.update(mae=float(m.abs_error.mean()), bias=float(m.error.mean()),
                      rmse=float(np.sqrt((m.error**2).mean())),
                      neutral_mae=float((m.neutral_mean-m.actual_dk).abs().mean()),
                      p90_exceedance=float((m.actual_dk>m.adjusted_p90).mean()))
        for t in (3,5,10):
            result['within_'+str(t)] = float((m.abs_error<=t).mean())
        return result
    offensive = rows[rows.position!='DST']
    groups = {'all':rows,'offense':offensive,'offense_mean_10plus':offensive[offensive.adjusted_mean>=10]}
    groups.update({str(k):v for k,v in rows.groupby('position')})
    return rows, {k:metrics(v) for k,v in groups.items()}
