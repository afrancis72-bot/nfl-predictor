"""Research-only empirical per-opportunity yard distributions from prior PBP.
GSIS identities, current-team sample, shrink toward same-position league pool.
No target-week plays enter the distribution; conditional mean is matched to
the existing simulator's pregame yards/opportunity estimate.
"""
import numpy as np
import pandas as pd
from props_data import clean_weekly
from ai2_nfl_auto_baselines import _norm_name
from ai2_nfl_pbp_drives import engine_team

SOURCE='nflverse-prior-pbp-empirical-gains'
FIELDS={'season','week','season_type','game_id','play_id','posteam','play_type',
        'complete_pass','rush_attempt','receiver_player_id','rusher_player_id',
        'yards_gained','two_point_attempt','qb_kneel'}
CHANNELS={'receiving':('receiver_player_id',12,40.),'rushing':('rusher_player_id',24,80.)}
BINS=np.arange(-99,100)


def profiles(pbp,weekly,season,week):
    if not FIELDS.issubset(pbp.columns):
        raise ValueError('Missing play-by-play gain evidence')
    p=pbp[(pbp.season==season)&(pbp.week<week)&(pbp.season_type=='REG')].copy()
    p=p[(p.two_point_attempt.fillna(0)==0)&(p.qb_kneel.fillna(0)==0)]
    if p.duplicated(['game_id','play_id']).any():
        raise ValueError('Duplicate prior PBP plays')
    p['team']=p.posteam.map(engine_team)
    p['gain']=pd.to_numeric(p.yards_gained,errors='coerce')
    p=p[p.gain.between(-99,99)]
    h=clean_weekly(weekly)
    if 'player_id' not in h:
        raise ValueError('Missing GSIS player ID evidence')
    h=h[(h.season==season)&(h.week<week)].dropna(subset=['player_id']).copy()
    h['team']=h.recent_team.map(engine_team)
    labels=h.sort_values('week').drop_duplicates('player_id',keep='last')
    labels=labels[['player_id','team','position','player_name']].copy()
    labels['player_id']=labels.player_id.astype(str)
    result={}
    for channel,(idcol,minimum,prior) in CHANNELS.items():
        if channel=='receiving':
            a=p[(p.play_type=='pass')&(p.complete_pass==1)].copy()
        else:
            a=p[(p.play_type=='run')&(p.rush_attempt==1)].copy()
        a=a.dropna(subset=[idcol])
        a['player_id']=a[idcol].astype(str)
        a=a.merge(labels,on=['player_id','team'],how='inner',validate='many_to_one')
        a=a[a.position.isin(('RB','WR','TE') if channel=='receiving' else ('RB',))]
        for pos,g in a.groupby('position'):
            # Receiving gains in the existing simulator are nonnegative.
            # Preserve signed rushing gains; clip negative receiving plays to zero.
            def counts(rows):
                y=rows.gain.to_numpy(int)
                if channel=='receiving':
                    y=np.maximum(y,0)
                return np.bincount(y+99,minlength=len(BINS)).astype(float)
            league=counts(g)
            if league.sum()<100:
                continue
            league/=league.sum()
            for (team,pid,name),r in g.groupby(['team','player_id','player_name']):
                if len(r)<minimum:
                    continue
                hist=counts(r)
                prob=(hist+prior*league)/(hist.sum()+prior)
                mean=float(prob@BINS)
                if mean<=1:
                    continue
                key=(team,_norm_name(name),channel)
                if key in result:
                    raise ValueError('Ambiguous player name/team in explosive profiles')
                result[key]=dict(source=SOURCE,target_season=int(season),target_week=int(week),
                    latest_week=int(r.week.max()),observations=int(len(r)),player_id=pid,
                    probabilities=prob.tolist(),mean=mean,
                    explosive_rate=float(prob[BINS>=20 if channel=='receiving' else BINS>=10].sum()))
    return result


def validate(profile,season,week):
    if not isinstance(profile,dict) or season is None or week is None:
        raise ValueError('Explosive profiles require dated source evidence')
    for key,r in profile.items():
        if not isinstance(key,tuple) or len(key)!=3 or key[2] not in CHANNELS:
            raise ValueError('Invalid explosive identity')
        prob=np.asarray(r['probabilities'],float)
        if (r['source']!=SOURCE or r['target_season']!=season or r['target_week']!=week
            or not 1<=r['latest_week']<week or r['observations']<CHANNELS[key[2]][1]
            or not r['player_id'] or prob.shape!=BINS.shape or not np.isfinite(prob).all()
            or np.any(prob<0) or not np.isclose(prob.sum(),1.)
            or not np.isclose(prob@BINS,r['mean']) or r['mean']<=1
            or (key[2]=='receiving' and np.any(prob[BINS<0]>0))):
            raise ValueError('Invalid or future explosive-play evidence')
    return profile


def draw_gains(rng,opportunities,mean,profile):
    """Sum sampled real-play gains, preserving number of opportunities.
    Scale to the existing conditional mean (not an extra fantasy bonus).
    Individual scaled gains capped to physical field length; cap can lower mean.
    """
    n=np.asarray(opportunities,int)
    if n.ndim!=1 or np.any(n<0) or not np.isfinite(mean):
        raise ValueError('Invalid simulated opportunity or mean')
    if mean<=0 or not n.any():
        return np.zeros(len(n),float)
    values=np.clip(BINS*float(mean)/profile['mean'],-99,99)
    samples=rng.choice(values,size=int(n.sum()),p=profile['probabilities'])
    totals=np.bincount(np.repeat(np.arange(len(n)),n),weights=samples,minlength=len(n))
    return totals
