"""Independent outcome-first research. Input is archived pregame/outcome panel.
Learn comparable historical situations, not legacy simulator allocations.
Select configuration on 2024 only; later years are retrospective diagnostics.
"""
import argparse, json
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

POS=('QB','RB','WR','TE')
COMMON=['season_dk','history_dk_median','history_zero_rate','season_td_game','observed_games','history_dk_max','history_dk_std','last3_dk','season_non_td_dk','last3_non_td_dk','season_offense_pct','last3_offense_pct','role_rank','role_volume','weeks_since_observed']
ROLE={'QB':['season_attempts','last3_attempts','season_passing_yards','season_carries'], 'RB':['season_carries','last3_carries','season_targets','last3_targets','season_rushing_yards'], 'WR':['season_targets','last3_targets','season_receptions','season_receiving_yards'], 'TE':['season_targets','last3_targets','season_receptions','season_receiving_yards']}
CONTEXT=['home','indoor','implied_points','spread','defense_allowed_dk','team_prior_attempts','team_prior_carries']

def forecast(train,test,pos,config):
    if (int(train.season.max())>=int(test.season.min())):raise ValueError('Nonchronological training')
    method,scope,param=config
    cols=COMMON+ROLE[pos]+(CONTEXT if scope=='context' else [])
    # Only explicit pregame fields. Outcomes determine historical cohort labels, never queries.
    t=train.dropna(subset=['actual_dk','history_dk_median']).reset_index(drop=True)
    q=test.reset_index(drop=True)
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    X=imp.fit_transform(t[cols]);Y=imp.transform(q[cols])
    actual=t.actual_dk.to_numpy();baseline=t.history_dk_median.to_numpy()
    if method=='tree':
        # Find partitions of prior player-games with different actual outcomes.
        m=DecisionTreeRegressor(criterion='absolute_error',max_depth=param,min_samples_leaf=60,random_state=17).fit(X,actual)
        groups=m.apply(X);inds=[np.flatnonzero(groups==i) for i in m.apply(Y)]
    else:
        scale=StandardScaler();X=scale.fit_transform(X);Y=scale.transform(Y)
        m=NearestNeighbors(n_neighbors=min(param,len(t)),algorithm='brute',n_jobs=2).fit(X)
        inds=m.kneighbors(Y,return_distance=False)
    p=q[['season','week','name','team','position','actual_dk','season_dk','history_dk_median','actual_non_td_dk','actual_td_game']].copy()
    p['comparable_games']=[len(i) for i in inds]
    for k,v in [('p10',.1),('median',.5),('p90',.9)]:p[k]=[np.quantile(actual[i],v) for i in inds]
    p['mean']=[actual[i].mean() for i in inds]
    p['non_td_median']=[t.actual_non_td_dk.iloc[i].median() for i in inds]
    p['td_probability']=[t.actual_td_game.iloc[i].mean() for i in inds]
    p['zero_probability']=[(actual[i]==0).mean() for i in inds]
    p['prob_10plus']=[(actual[i]>=10).mean() for i in inds]
    p['method']=str(config)
    return p

def score(p,col='median'):
    x=p.dropna(subset=['actual_dk',col]);e=x[col]-x.actual_dk
    return {'n':len(x),'mae':float(e.abs().mean()),'bias':float(e.mean()),'within5':float((e.abs()<=5).mean()),'rank':float(x.groupby(['week','position']).apply(lambda g:g[col].corr(g.actual_dk,method='spearman'),include_groups=False).mean())}

def run(d,out):
    configs=[(m,s,k) for s in ('history','context') for m,ks in [('tree',(3,5,7)),('neighbors',(50,100,200))] for k in ks]
    chosen={};preds=[];validation=[]
    for pos in POS:
        x=d[d.position.eq(pos)]
        train=x[x.season<=2023];val=x[x.season==2024]
        scores=[]
        for c in configs:
            p=forecast(train,val,pos,c);v=score(p)['mae'];scores.append(v);validation.append(dict(position=pos,config=str(c),mae=v))
        c=configs[int(np.argmin(scores))];chosen[pos]=c
        for y in (2025,2026):preds.append(forecast(x[x.season<y],x[x.season==y],pos,c))
    p=pd.concat(preds,ignore_index=True)
    p.to_csv(out+'_predictions.csv',index=False);pd.DataFrame(validation).to_csv(out+'_validation.csv',index=False)
    results=[]
    for y,g in p.groupby('season'):
        for pos,q in [('ALL',g)]+list(g.groupby('position')):
            for cohort,a in [('all',q),('history10plus',q[q.season_dk>=10])]:
                if len(a)==0:continue
                results.append(dict(season=int(y),position=pos,cohort=cohort,**{c:score(a,c) for c in ('median','mean','season_dk','history_dk_median')}))
    report={'chosen':chosen,'metrics':results,'limitations':['Archived features are not complete pregame intelligence; no injuries/news or current roster coverage.','Observed participant outcomes only; unmatched outcomes not scored. Partial offensive DK.','2025 and 2026 have been examined in earlier experiments; not pristine held-out validation.','Comparable-game forecasts are marginal distributions, not a correlated game simulator.']}
    open(out+'_report.json','w').write(json.dumps(report,indent=2));return report,p

if __name__=='__main__':
    import zipfile
    ap=argparse.ArgumentParser();ap.add_argument('panel');ap.add_argument('--out',default='outcome_discovery');a=ap.parse_args()
    if a.panel.endswith('.zip'):
        with zipfile.ZipFile(a.panel) as z:d=pd.read_csv(z.open('feature_outcome_panel.csv'),low_memory=False)
    else:d=pd.read_csv(a.panel,low_memory=False)
    r,p=run(d,a.out)
    print(json.dumps(r['chosen']));print(pd.DataFrame([{'year':x['season'],'pos':x['position'],'cohort':x['cohort'],'analog_mae':x['median']['mae'],'baseline_mae':x['season_dk']['mae']} for x in r['metrics']]).to_string(index=False))
    print(p[(p.season==2026)&(p.week==13)&p.name.isin(['gunnar helm','saquon barkley','chuba hubbard','justin jefferson'])].to_string(index=False))
