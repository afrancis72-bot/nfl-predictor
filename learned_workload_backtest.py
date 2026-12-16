"""Reduced-feature component screen; not a full simulator or archived forecast replay."""
import numpy as np
import pandas as pd
from props_data import fetch_weekly, clean_weekly, make_rates
from ai2_nfl_learned_workload import COLS, train, multipliers
from ai2_nfl_workload_features import build_features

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
            features,positions=build_features(prior,rates,season,week)
            truth={}
            for key in features:
                obs=actual[(actual.recent_team==key[0])&(actual.player_name==key[1])]
                if len(obs)!=1: continue
                y={'car':float(obs.iloc[0].carries),'tgt':float(obs.iloc[0].targets)}
                if all(np.isfinite(list(y.values()))): truth[key]=y
            if models:
                tm,cm=multipliers(models,features,positions)
                for key,f in features.items():
                    if key not in truth: continue
                    for stat,m in [('car',cm),('tgt',tm)]:
                        if stat=='car' and positions[key]!='RB': continue
                        base=f['e_'+stat]
                        if not np.isfinite(base): continue
                        y=truth[key][stat]
                        pred=base*m.get(key,1.)
                        results.append(dict(season=season,week=week,team=key[0],player=key[1],position=positions[key],stat=stat,actual=y,baseline=base,learned=pred,baseline_ae=abs(base-y),learned_ae=abs(pred-y)))
            training.extend((positions[k],[f[c] for c in COLS],truth[k]) for k,f in features.items() if k in truth)
    return pd.DataFrame(results)

if __name__=='__main__':
    result=evaluate(fetch_weekly([2023,2024,2025,2026]))
    if result.empty: raise RuntimeError('No held-out results')
    print(result.groupby(['season','position','stat']).agg(n=('actual','size'),baseline_mae=('baseline_ae','mean'),learned_mae=('learned_ae','mean')).to_string())
    result.to_csv('learned_workload_results.csv',index=False)
