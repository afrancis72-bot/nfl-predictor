"""Reduced-feature component screen; not a full simulator or archived forecast replay."""
import numpy as np
import pandas as pd
from props_data import fetch_weekly, clean_weekly, make_rates
from ai2_nfl_learned_workload import COLS, train, multipliers

def evaluate(raw):
    h=clean_weekly(raw)
    training=[]
    results=[]
    for season in (2023,2024,2025,2026):
        models=train(training) if season>=2025 else None
        for week in range(5,15 if season==2026 else 19):
            prior=h[(h.season<season)|((h.season==season)&(h.week<week))]
            actual=h[(h.season==season)&(h.week==week)]
            if actual.empty: continue
            rates=make_rates(prior,season,week,current_team_only=True)
            features,positions,truth={}, {}, {}
            for p in rates.itertuples():
                if p.position not in ('RB','WR','TE'): continue
                past=prior[(prior.season==season)&(prior.recent_team==p.team)&(prior.player_name==p.player)]
                obs=actual[(actual.recent_team==p.team)&(actual.player_name==p.player)]
                if len(obs)!=1 or past.empty: continue
                team=prior[(prior.season==season)&(prior.recent_team==p.team)]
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
                y={'car':float(obs.iloc[0].carries),'tgt':float(obs.iloc[0].targets)}
                if not all(np.isfinite(list(y.values()))): continue
                features[key]=f;positions[key]=p.position;truth[key]=y
            if models:
                tm,cm=multipliers(models,features,positions)
                for key,f in features.items():
                    for stat,m in [('car',cm),('tgt',tm)]:
                        if stat=='car' and positions[key]!='RB': continue
                        base=f['e_'+stat]
                        if not np.isfinite(base): continue
                        y=truth[key][stat]
                        pred=base*m.get(key,1.)
                        results.append(dict(season=season,week=week,team=key[0],player=key[1],position=positions[key],stat=stat,actual=y,baseline=base,learned=pred,baseline_ae=abs(base-y),learned_ae=abs(pred-y)))
            training.extend((positions[k],[f[c] for c in COLS],truth[k]) for k,f in features.items())
    return pd.DataFrame(results)

if __name__=='__main__':
    result=evaluate(fetch_weekly([2023,2024,2025,2026]))
    if result.empty: raise RuntimeError('No held-out results')
    print(result.groupby(['season','position','stat']).agg(n=('actual','size'),baseline_mae=('baseline_ae','mean'),learned_mae=('learned_ae','mean')).to_string())
    result.to_csv('learned_workload_results.csv',index=False)
