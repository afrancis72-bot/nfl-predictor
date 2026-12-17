"""Reduced-feature research mapping shared by prospective and historical forecasts."""
import numpy as np
from ai2_nfl_learned_workload import COLS, multipliers
from dfs_stats_engine import _clean_name, _team

def build_features(history,rates,season,week):
    prior=history[(history.season<season)|((history.season==season)&(history.week<week))]
    current=prior[prior.season==season]
    features,positions={},{}
    for p in rates.itertuples():
        if p.position not in ('RB','WR','TE'): continue
        team=current[current.recent_team==p.team]
        past=team[team.player_name==p.player].sort_values('week')
        if past.empty: continue
        f=dict.fromkeys(COLS,float('nan'))
        f.update(w_games=len(past),w_gap=week-int(past.week.max()),g_week=week,
                 e_car=p.carries_pg,e_tgt=p.targets_pg,e_rec=p.receptions_pg,
                 e_recyds=p.receiving_yards_pg,e_rectd=p.receiving_tds_pg,
                 e_ryds=p.rushing_yards_pg,e_rtd=p.rushing_tds_pg)
        for stat,k in [('targets','ts'),('carries','cs')]:
            denom=team.groupby('week')[stat].sum(min_count=1)
            share=past[stat]/past.week.map(denom).replace(0,np.nan)
            f.update({f'w_{k}1':share.iloc[-1],f'w_{k}3':share.tail(3).mean(),f'w_{k}s':share.mean()})
        key=(p.team,p.player)
        if key in features: raise ValueError("Duplicate workload feature identity")
        features[key]=f
        positions[key]=p.position
    return features,positions

def forecast_factors(models,history,rates,season,week):
    features,positions=build_features(history,rates,season,week)
    targets,carries=multipliers(models,features,positions)
    out={}
    for key in targets.keys()|carries.keys():
        canonical=(_team(key[0]),_clean_name(key[1]))
        if canonical in out: raise ValueError("Ambiguous canonical workload identity")
        out[canonical]={'targets':targets.get(key,1.),'carries':carries.get(key,1.)}
    return out
