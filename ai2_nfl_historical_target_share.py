"""Historical-first receiving opportunity: conditional pregame target shares.
Research candidate. No target-week data or actual availability inferred.
"""
import numpy as np
import pandas as pd
from props_data import clean_weekly
from ai2_nfl_matchups import canonical_team
from ai2_nfl_auto_baselines import _norm_name

def historical_target_shares(history,season,week,window=8,*,channel='targets'):
    if channel not in ('targets','carries'): raise ValueError('Unknown historical workload channel')
    h=clean_weekly(history)
    h=h[(h.season==season)&(h.week<week)&(h.week>=week-window)].copy()
    h["team_key"]=h.recent_team.map(canonical_team)
    h["name_key"]=h.player_name.map(_norm_name)
    if channel=="targets":
        totals=h[h.position.astype(str).str.upper()=="QB"].groupby(["team_key","week"]).attempts.sum(min_count=1)
    else:
        totals=h[h.position.astype(str).str.upper().isin(["QB","RB","WR","TE"])].groupby(["team_key","week"]).carries.sum(min_count=1)
    result={}
    for (team,name),g in h[h.position.astype(str).str.upper().isin(["WR","RB","TE"])].groupby(["team_key","name_key"]):
        if g.week.duplicated().any(): continue
        samples=[]
        for row in g.to_dict("records"):
            a=totals.get((team,row["week"]),np.nan)
            t=row.get(channel,np.nan)
            if pd.notna(a) and pd.notna(t) and 10<=a<=75 and 0<=t<=a:
                samples.append((float(t),float(a),.87**(week-1-int(row["week"]))))
        if len(samples)<3: continue
        x=np.asarray(samples)
        share=float(np.sum(x[:,0]*x[:,2])/np.sum(x[:,1]*x[:,2]))
        result[(team,name)]={"share":share,"games":len(samples),
            "season":int(season),"week":int(week)}
    return result

def historical_first_allocation(target_rates,other,skill,profiles,*,team,season,week,strength,
                                positions=("WR",),fixed_budget=0.):
    """Blend selected position shares toward measured share, keep total opportunities.
    Protect other positions and at least the current OTHER share or 5% of all
    attempts, whichever is smaller. If constraints bind, scale proposed
    increases proportionately; no opportunity or player is created.
    """
    if not np.isfinite(strength) or not 0<=strength<=1: raise ValueError("Invalid historical share strength")
    active=np.asarray(target_rates,dtype=float).copy()
    other=float(other)
    if len(active)!=len(skill) or not np.isfinite(active).all() or (active<0).any() or not np.isfinite(other) or other<0:
        raise ValueError("Invalid target allocation")
    if not np.isfinite(fixed_budget) or fixed_budget<0: raise ValueError("Invalid fixed workload")
    budget=active.sum()+other+fixed_budget
    if budget<=0 or not strength:return active,other,{"applied":0}
    new=active.copy()
    applied=0
    for i,row in enumerate(skill.to_dict("records")):
        if row["Position"] not in positions:continue
        x=profiles.get((canonical_team(team),_norm_name(row["Name"])))
        if not x:continue
        if (x["season"],x["week"])!=(season,week) or x["games"]<3 or not 0<=x["share"]<=1:
            raise ValueError("Invalid dated historical share")
        new[i]=(1-strength)*active[i]+strength*budget*x["share"]
        applied+=1
    delta=new-active
    increases=np.maximum(delta,0)
    decreases=np.minimum(delta,0)
    floor=min(other,.05*budget)
    available=max(0.,other-floor-decreases.sum())
    scale=min(1.,available/increases.sum()) if increases.sum()>0 else 1.
    new=active+decreases+scale*increases
    new_other=float(budget-new.sum()-fixed_budget)
    if new_other<floor-1e-8 or not np.isclose(new.sum()+new_other+fixed_budget,budget,atol=1e-8,rtol=0):
        raise ValueError("Historical share budget conservation failed")
    return new,new_other,{"applied":applied,"before":active.tolist(),"after":new.tolist(),
        "other_before":other,"other_after":new_other,"increase_scale":scale,
        "other_floor":floor}
