"""Component screen only: conditional on observed player-games, not full DFS simulation."""
import pandas as pd
import numpy as np
from props_data import fetch_weekly, clean_weekly, make_rates
from ai2_nfl_historical_target_share import historical_target_shares, historical_first_allocation
from ai2_nfl_auto_baselines import _norm_name
from ai2_nfl_matchups import canonical_team

def evaluate(history):
    h=clean_weekly(history)
    rows=[]
    for season in (2023,2024,2025):
        for week in range(5,19):
            prior=h[(h.season<season)|((h.season==season)&(h.week<week))]
            actual=h[(h.season==season)&(h.week==week)]
            rates=make_rates(prior,season,week,current_team_only=True)
            for channel,positions in [('carries',('RB',)),('targets',('RB','WR','TE'))]:
                profiles=historical_target_shares(prior,season,week,channel=channel)
                for team,g in rates.groupby('team'):
                    skill=g[g.position.isin(['RB','WR','TE'])].copy()
                    if skill.empty: continue
                    values=skill[channel+'_pg'].fillna(0).clip(lower=0).to_numpy()
                    qb=g[g.position.eq('QB')]
                    fixed=float(qb.carries_pg.max()) if channel=='carries' and len(qb) else 0.
                    fixed=max(0.,fixed) if np.isfinite(fixed) else 0.
                    team_history=prior[(prior.season==season)&(prior.recent_team==team)&(prior.week>=week-8)]
                    source=team_history if channel=='carries' else team_history[team_history.position.eq('QB')]
                    totals=source.groupby('week')['carries' if channel=='carries' else 'attempts'].sum(min_count=1).dropna()
                    if totals.empty: continue
                    budget=float(np.average(totals,weights=.87**(week-1-totals.index.to_numpy())))
                    other=max(.5,budget-values.sum()-fixed)
                    pool=skill.rename(columns={'player':'Name','position':'Position'})
                    predictions={s:historical_first_allocation(values,other,pool,profiles,team=team,season=season,week=week,strength=s,positions=positions,fixed_budget=fixed)[0] for s in (0.,.5,1.)}
                    for i,p in enumerate(skill.itertuples()):
                        if p.position not in positions: continue
                        obs=actual[(actual.player_name==p.player)&(actual.recent_team==team)]
                        if len(obs)!=1 or not np.isfinite(obs.iloc[0][channel]): continue
                        y=float(obs.iloc[0][channel])
                        for s,v in predictions.items():
                            rows.append(dict(season=season,week=week,player=p.player,team=team,position=p.position,channel=channel,strength=s,actual=y,predicted=v[i],error=v[i]-y,absolute_error=abs(v[i]-y)))
    return pd.DataFrame(rows)

if __name__=='__main__':
    result=evaluate(fetch_weekly([2023,2024,2025]))
    if result.empty: raise RuntimeError('No matched observations')
    print(result.groupby(['season','channel','position','strength']).agg(n=('error','size'),mae=('absolute_error','mean'),bias=('error','mean')).to_string())
    result.to_csv('workload_component_results.csv',index=False)
