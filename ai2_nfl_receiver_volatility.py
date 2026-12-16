"""Research: pregame player-specific receiving-yard volatility.

Estimate excess game-to-game receiving efficiency variance, beyond ordinary
per-catch sampling variance, using current-team completed weekly box scores.
No target-week outcomes or postgame injury labels. This is game-level yard
dispersion, not a play-by-play explosive-catch or touchdown model.
"""
import numpy as np
from props_data import clean_weekly
from dfs_stats_engine import _team, _clean_name

BASE_SIGMA=.14
PER_CATCH_SHAPE=2.2
PRIOR_GAMES=12.
MIN_GAMES=4
MIN_CATCHES=16
MIN_SIGMA=.08
MAX_SIGMA=.55


def estimate_sigma(catches,yards):
    n=np.asarray(catches,float)
    y=np.asarray(yards,float)
    if n.ndim!=1 or y.shape!=n.shape or not np.isfinite(n).all() or not np.isfinite(y).all() or np.any(n<=0):
        raise ValueError('Invalid observed receiving efficiency sample')
    if len(n)<MIN_GAMES or n.sum()<MIN_CATCHES:
        return BASE_SIGMA
    mean=y.sum()/n.sum()
    if mean<2.:
        return BASE_SIGMA
    # Under gamma per-catch sampling and a mean-one lognormal game shock,
    # Var(Y / (n * mean)) = 1/(shape*n) + (1+1/(shape*n))*expm1(sigma**2).
    # Sample-centered squared residuals estimate the excess variance; shrink
    # aggressively because a handful of games cannot identify stable tails.
    residual=y/(n*mean)-1.
    sampling=1./(PER_CATCH_SHAPE*n)
    excess=float(np.mean((residual**2*len(n)/(len(n)-1)-sampling)/(1.+sampling)))
    prior=np.expm1(BASE_SIGMA**2)
    weight=len(n)/(len(n)+PRIOR_GAMES)
    shrunk=(1.-weight)*prior+weight*max(0.,excess)
    return float(np.clip(np.sqrt(np.log1p(shrunk)),MIN_SIGMA,MAX_SIGMA))


def profiles(history,season,week):
    h=clean_weekly(history)
    h=h[(h.season==int(season)) & (h.week<int(week))].copy()
    h=h[h.position.astype(str).str.upper().isin(('RB','WR','TE'))]
    h['team']=h.recent_team.map(_team)
    h['name']=h.player_name.map(_clean_name)
    result={}
    for (team,name),g in h.groupby(['team','name'],sort=True):
        # No data from previous teams; reject ambiguous same-week identities.
        if g.week.duplicated().any():
            continue
        if 'player_id' in g and g.player_id.dropna().nunique()>1:
            continue
        g=g.sort_values('week').tail(12)
        n=g.receptions.to_numpy(float)
        y=g.receiving_yards.to_numpy(float)
        valid=np.isfinite(n)&np.isfinite(y)&(n>0)
        n,y=n[valid],y[valid]
        if len(n)<MIN_GAMES or n.sum()<MIN_CATCHES:
            continue
        result[(team,name)]=dict(sigma=estimate_sigma(n,y),observed_games=int(len(n)),
            observed_catches=int(n.sum()),target_season=int(season),target_week=int(week),
            latest_week=int(g.week.max()))
    return result
