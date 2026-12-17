"""Research-only learned game-condition residuals, fitted to simulator errors.

Game features use historical closing spread/total (pregame proxy), home field
and fixed dome classification. No realized wind, score or player outcomes
enter forecast features. Fit conditional efficiency, not volume. This is an
adaptation of Stitch's penalized residual driver concept, not a verbatim port.
"""
import numpy as np
import pandas as pd
from ai2_nfl_matchups import canonical_team

CHANNELS={'pass_ypa':('QB','passing_yards','pass_attempts'),
          'catch_rate':('SKILL','receptions','targets'),
          'rb_ypc':('RB','rushing_yards','carries')}
FEATURES=('intercept','implied_points','spread','home','fixed_dome')
KEYS=['season','week','game','team']


def game_features(match,team):
    team=canonical_team(team)
    home=canonical_team(match['home_team'])
    away=canonical_team(match['away_team'])
    if team not in (home,away):
        raise ValueError('Team not in scheduled matchup')
    spread=pd.to_numeric(match.get('spread_line'),errors='coerce')
    total=pd.to_numeric(match.get('total_line'),errors='coerce')
    known=np.isfinite([spread,total]).all() and abs(spread)<=28 and 20<=total<=80
    favored=(float(spread) if team==home else -float(spread)) if known else 0.
    implied=(float(total)+favored)/2 if known else 22.5
    dome=str(match.get('roof','')).lower().strip()=='dome'
    return np.array([1.,(implied-22.5)/4.,favored/7.,.5 if team==home else -.5,float(dome)])


def schedule_features(schedule):
    lookup={}
    for match in schedule.to_dict('records'):
        if str(match.get('game_type'))!='REG':
            continue
        away,home=canonical_team(match['away_team']),canonical_team(match['home_team'])
        for t in (away,home):
            key=(int(match['season']),int(match['week']),f'{away}@{home}',t)
            if key in lookup:
                raise ValueError('Duplicate schedule identity')
            lookup[key]=game_features(match,t)
    return lookup


def conditional_rows(stat_rows,schedule):
    """Actual opportunities are used ONLY as denominator for scoring/training.
    The expectation uses simulated efficiency, not actual efficiency.
    """
    frame=pd.DataFrame(stat_rows)
    lookup=schedule_features(schedule)
    result=[]
    for channel,(pos,num,den) in CHANNELS.items():
        group=frame[frame.position.isin(('RB','WR','TE'))] if pos=='SKILL' else frame[frame.position.eq(pos)]
        group=group[group.stat.isin([num,den])]
        if group.empty:
            continue
        pivot=group.pivot(index=KEYS+['player','position'],columns='stat',values=['actual','predicted_mean'])
        pivot=pivot.dropna()
        for key,g in pivot.groupby(level=KEYS):
            if key not in lookup:
                raise ValueError('Missing scheduled game context')
            a=float(g[('actual',num)].sum()); d=float(g[('actual',den)].sum())
            pred=float(g[('predicted_mean',num)].sum()); pdn=float(g[('predicted_mean',den)].sum())
            if d<5 or pdn<5 or pred<=0 or a<0:
                continue
            expected=pred/pdn*d
            result.append(dict(season=int(key[0]),week=int(key[1]),game=key[2],team=key[3],
                channel=channel,features=lookup[key].tolist(),actual=a,expected=expected,opportunities=d))
    return result


def factor(coefficients,x):
    return float(np.clip(np.exp(np.clip(np.dot(coefficients,x),-.5,.5)),.85,1.15))


def fit_channel(rows,penalty=100.):
    """Offset log-link fit, scaled by residual dispersion; shrink toward neutral."""
    if len(rows)<40:
        raise ValueError('Insufficient historical game observations')
    X=np.array([r['features'] for r in rows],float)
    y=np.array([r['actual'] for r in rows],float)
    e=np.array([r['expected'] for r in rows],float)
    if not np.isfinite(X).all() or not np.isfinite(y).all() or not np.isfinite(e).all() or np.any(e<=0):
        raise ValueError('Invalid training observations')
    phi=max(float(np.mean((y-e)**2/e)),1.)
    b=np.zeros(len(FEATURES))
    # Ridge-penalized Poisson quasi-likelihood; backtracking prevents overshoot.
    def loss(v):
        eta=np.clip(X@v,-2.,2.)
        return float(np.sum(e*np.exp(eta)-y*eta)/phi+penalty*np.dot(v,v)/2)
    for _ in range(50):
        mu=e*np.exp(np.clip(X@b,-2.,2.))
        step=np.linalg.solve((X.T*(mu/phi))@X+penalty*np.eye(len(b)),
                             X.T@(y-mu)/phi-penalty*b)
        scale=1.
        while scale>1e-6 and loss(b+scale*step)>loss(b):
            scale*=.5
        b+=scale*step
        if np.max(np.abs(scale*step))<1e-6:
            break
    return b.tolist()


def conditional_mae(rows,b):
    if not rows:
        raise ValueError('Missing conditional evaluation rows')
    return float(sum(abs(r['actual']-r['expected']*factor(b,r['features'])) for r in rows)/
                 sum(r['opportunities'] for r in rows))


def train_drivers(rows):
    """Fixed 2025 weeks 5-14 fit; 15-18 validation selects on/off only."""
    if not rows or any(r['season']!=2025 or not 5<=r['week']<=18 for r in rows):
        raise ValueError('Driver training requires completed 2025 weeks 5-18 only')
    neutral=[0.]*len(FEATURES)
    models={}; report={}
    for channel in CHANNELS:
        train=[r for r in rows if r['channel']==channel and r['week']<=14]
        valid=[r for r in rows if r['channel']==channel and r['week']>=15]
        if len(train)<40 or len(valid)<20:
            raise ValueError(f'Insufficient fit/validation games for {channel}')
        b=fit_channel(train)
        base=conditional_mae(valid,neutral); candidate=conditional_mae(valid,b)
        enabled=candidate<base
        models[channel]=b if enabled else neutral.copy()
        report[channel]=dict(fit_n=len(train),validation_n=len(valid),validation_base_mae=base,
            validation_candidate_mae=candidate,enabled=enabled,coefficients=models[channel])
    return models,report


def factors_for_game(models,match):
    if set(models)!=set(CHANNELS):
        raise ValueError('Invalid efficiency model channels')
    return {canonical_team(match[k]):{c:factor(b,game_features(match,match[k])) for c,b in models.items()}
            for k in ('away_team','home_team')}
