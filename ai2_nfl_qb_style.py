"""Pregame QB usage styles and observed group rushing-TD priors.

Style describes observed workload, not a permanent label or a scouting claim.
A minimum of three substantial QB games is required. Only earlier weeks
are used for classification and pooled priors; missing evidence is neutral.
"""
import numpy as np
import pandas as pd
from props_data import included_history
from ai2_nfl_opponent_relative import _identity

STYLES=("mobile","pocket")
MIN_CARRIES=5.
MIN_RUSH_YARDS=25.

def classify_qb(carries,yards,games):
    try: c,y,n=map(float,(carries,yards,games))
    except (TypeError,ValueError): return None
    if not np.isfinite([c,y,n]).all() or n<3 or c<0: return None
    return "mobile" if c>=MIN_CARRIES and y>=MIN_RUSH_YARDS else "pocket"

def qb_style_from_games(games):
    good=[]
    for row in games:
        try:
            a,c,y=(float(row[k]) for k in ("attempts","carries","rushing_yards"))
        except (KeyError,TypeError,ValueError): continue
        if np.isfinite([a,c,y]).all() and (a>=15 or c>=8) and c>=0:
            good.append((c,y))
    if len(good)<3: return None
    data=np.asarray(good[-8:],float)
    return classify_qb(data[:,0].mean(),data[:,1].mean(),len(data))

def qb_td_priors(history,season,week):
    """Prior-season/current pregame style-conditioned TD/carry; no target actual.

    Group membership for each training game is frozen BEFORE that game.
    Rates shrink toward an empirical pooled prior, then bounded for safety.
    """
    from collections import defaultdict,deque
    h=included_history(history,season,week)
    h=h[h.position.astype(str).str.upper().eq("QB")]
    previous=defaultdict(lambda:deque(maxlen=8))
    totals={k:[0.,0.,0] for k in (*STYLES,"pooled")}
    seen=set()
    for (sy,sw),frame in h.groupby(["season","week"],sort=True):
        pending=[]
        for row in frame.to_dict("records"):
            ident=_identity(row)
            stamp=(int(sy),int(sw),ident)
            if stamp in seen: raise ValueError("Duplicate QB player-week in prior history")
            seen.add(stamp)
            try: a,c,y,t=(float(row[k]) for k in ("attempts","carries","rushing_yards","rushing_tds"))
            except (KeyError,TypeError,ValueError): continue
            if not np.isfinite([a,c,y,t]).all() or not (a>=15 or c>=8) or c<0 or not 0<=t<=c: continue
            style=qb_style_from_games(previous[ident])
            if style and c>0:
                for k in (style,"pooled"):
                    totals[k][0]+=t
                    totals[k][1]+=c
                    totals[k][2]+=1
            pending.append((ident,row))
        for ident,row in pending: previous[ident].append(row)
    t,c,n=totals["pooled"]
    if c<200 or n<40: return {}
    pooled=float(np.clip(t/c,.01,.20))
    result={}
    for style in STYLES:
        t,c,n=totals[style]
        if c<100 or n<20: continue
        result[style]={"td_per_carry":float(np.clip((t+200*pooled)/(c+200),.01,.20)),
                       "carries":c,"games":n,"tds":t,"pooled_rate":pooled,
                       "target_season":int(season),"target_week":int(week)}
    return result
