"""Research-only individual workload distributions and TD allocation.

Learn shared teammate opportunity residuals from prior same-team games.
Missing historical appearances are unknown, not zero. Remove estimated
ordinary binomial sampling noise before adding latent role volatility.
Maintain the existing expected opportunity budget and scenario totals.
TD conversion uses observed player and positional counts, never adds TDs.
"""
import numpy as np
import pandas as pd
from props_data import included_history
from ai2_nfl_auto_baselines import _norm_name
from ai2_nfl_matchups import canonical_team

SOURCE="nflverse prior same-team player opportunity and TD observations"
MODES=("off","workload","conversion","both")
POSITIONS=("QB","RB","WR","TE")
def key(name,pos):
    return (_norm_name(name),str(pos).upper())

def pregame_player_profiles(history,season,week):
    h=included_history(history,season,week).copy()
    h["team_key"]=h.recent_team.map(canonical_team)
    h["key"]=[key(n,p) for n,p in zip(h.player_name,h.position)]
    # Exclude ambiguous identities rather than merge two distinct players.
    if "player_id" in h:
        ambiguous=h.groupby(["team_key","key"]).player_id.nunique()
        bad=set(ambiguous[ambiguous>1].index)
        h=h[[ (t,k) not in bad for t,k in zip(h.team_key,h.key)]]
    teams={}; priors={}
    for channel,opp,td in (("receiving","receptions","receiving_tds"),("rushing","carries","rushing_tds")):
        for pos,g in h.groupby("position"):
            z=g[[opp,td]].dropna()
            z=z[(z[opp]>=0)&(z[td]>=0)&(z[td]<=z[opp])]
            n=float(z[opp].sum())
            if n>=100:
                priors[(channel,str(pos).upper())]=float(np.clip(z[td].sum()/n,.005,.35))
    for team,g in h.groupby("team_key"):
        if not team: continue
        games=[]; conversion={}
        for (sy,sw),frame in g.groupby(["season","week"],sort=True):
            if frame.key.duplicated().any(): continue
            q=frame[frame.position.astype(str).str.upper().eq("QB")]
            skill=frame[frame.position.astype(str).str.upper().isin(["RB","WR","TE"])]
            if q.empty or skill.empty: continue
            rec={}; rush={}
            if q.attempts.notna().all() and skill.targets.notna().all() and (skill.targets>=0).all():
                n=float(q.attempts.sum())
                if 10<=n<=65 and skill.targets.sum()<=n:
                    rec={"total":n,"shares":dict(zip(skill.key,skill.targets.astype(float)/n))}
            if frame.carries.notna().all() and (frame.carries>=0).all():
                n=float(frame.carries.sum())
                if 5<=n<=65:
                    rush={"total":n,"shares":dict(zip(frame.key,frame.carries.astype(float)/n))}
            if rec or rush:
                games.append({"season":int(sy),"week":int(sw),"receiving":rec,"rushing":rush})
        for player,frame in g.groupby("key"):
            frame=frame.sort_values(["season","week"]).tail(16)
            for channel,opp,td,minimum,shrink in (("receiving","receptions","receiving_tds",10,40.),
                                                    ("rushing","carries","rushing_tds",15,50.)):
                if channel=="receiving" and player[1]=="QB": continue
                prior=priors.get((channel,player[1]))
                if prior is None: continue
                z=frame[[opp,td]].dropna()
                z=z[(z[opp]>=0)&(z[td]>=0)&(z[td]<=z[opp])]
                n=float(z[opp].sum()); scores=float(z[td].sum())
                if len(z)<3 or n<minimum: continue
                rate=(scores+shrink*prior)/(n+shrink)
                conversion[(channel,player)]={"rate":float(rate),"prior":prior,"opportunities":n,"tds":scores,"games":len(z)}
        if games:
            teams[team]={"games":games[-12:],"conversion":conversion}
    if not teams: raise ValueError("No measured pregame player profiles")
    return {"source":SOURCE,"season":int(season),"week":int(week),"teams":teams,"position_priors":priors}

def validate_profile(profile,season,week):
    if not isinstance(profile,dict) or profile.get("source")!=SOURCE or (
        profile.get("season"),profile.get("week"))!=(int(season),int(week)):
        raise ValueError("Unverified or wrong-week player distribution evidence")
    if not isinstance(profile.get("teams"),dict) or not profile["teams"]:
        raise ValueError("Missing measured player profiles")
    for data in profile["teams"].values():
        stamps=[(r["season"],r["week"]) for r in data["games"]]
        if len(set(stamps))!=len(stamps) or any(s>=(season,week) for s in stamps):
            raise ValueError("Duplicate or target/future player observations")
    return profile

def team_profile(profile,team):
    return profile["teams"].get(canonical_team(team),{"games":[],"conversion":{}})

def scenario_shares(base,totals,keys,data,channel,rng):
    """Return scenario shares with opportunity-weighted column means equal to base.

    Learn conditional observed share residuals among historical appearances.
    Never infer a missing player was OUT. Reuse a historical week across all
    teammates within each channel; retain an explicit OTHER opportunity slot.
    """
    b=np.asarray(base,float); totals=np.asarray(totals,float)
    if len(b)!=len(keys)+1 or len(set(keys))!=len(keys) or (b<0).any() or not np.isclose(b.sum(),1.) or (totals<0).any():
        raise ValueError("Invalid player share allocation")
    n=len(totals); result=np.broadcast_to(b,(n,len(b))).copy()
    diag={"channel":channel,"status":"neutral_insufficient_history","players":[],"max_budget_mean_error":0.}
    games=[g[channel] for g in data["games"] if g[channel]]
    if len(games)<4 or totals.sum()<=0: return result,diag
    shocks=np.zeros((len(games),len(b)))
    for j,k in enumerate(keys):
        if b[j]<=0: continue
        observed=[(i,g["shares"][k],g["total"]) for i,g in enumerate(games) if k in g["shares"]]
        if len(observed)<4: continue
        idx,y,denom=map(np.asarray,zip(*observed)); y=y.astype(float); denom=denom.astype(float)
        avg=float(y.mean())
        if not 0<avg<1: continue
        var=float(y.var(ddof=1)); sampling=float(np.mean(avg*(1-avg)/denom))
        excess=max(0.,var-sampling)
        # Center observed share shocks and shrink unreliable samples. The
        # ratio describes role variability, not extra team plays or mean share.
        scale=np.sqrt(excess/max(var,1e-12))*np.sqrt(len(y)/(len(y)+6.))
        shocks[idx.astype(int),j]=np.clip(scale*(y-avg)/max(avg,.03),-.85,2.)
        diag["players"].append({"name":k[0],"position":k[1],"games":len(y),
            "observed_share":avg,"observed_share_sd":float(np.sqrt(var)),
            "latent_share_sd":float(np.sqrt(excess)*np.sqrt(len(y)/(len(y)+6.)))})
    if not np.any(shocks): return result,diag
    chosen=rng.integers(0,len(games),size=n)
    # Positive probabilities on existing eligible players only.
    result=b*np.exp(shocks[chosen])
    result/=result.sum(axis=1,keepdims=True)
    # Rake to unchanged expected allocation weighted by scenario team volume.
    # This removes accidental mean shifts from nonlinear normalization.
    for _ in range(80):
        mean=np.average(result,axis=0,weights=totals)
        factors=np.divide(b,mean,out=np.ones_like(b),where=mean>0)
        result*=factors
        result/=result.sum(axis=1,keepdims=True)
        if np.max(np.abs(np.average(result,axis=0,weights=totals)-b))<1e-9: break
    error=float(np.max(np.abs(np.average(result,axis=0,weights=totals)-b)))
    if error>1e-6 or not np.isfinite(result).all(): raise ValueError("Player share calibration did not conserve expected budget")
    diag.update(status="applied",max_budget_mean_error=error,history_games=len(games))
    return result,diag

def conversion_weights(keys,data,profile,channel):
    """Shrunk player conversion rate relative to pooled event rate.

    Use one common channel reference (not separate position normalization)
    so historically different scoring propensities can affect allocation.
    The OTHER bucket retains a neutral reference. Missing player evidence
    uses a measured positional prior where available, otherwise neutral.
    """
    priors=profile["position_priors"]
    ref=priors.get((channel,"WR" if channel=="receiving" else "RB"))
    if ref is None or not np.isfinite(ref) or ref<=0:
        return np.ones(len(keys)+1),[]
    factors=[]; audit=[]
    for k in keys:
        info=data["conversion"].get((channel,k))
        rate=info["rate"] if info else priors.get((channel,k[1]),ref)
        if not np.isfinite(rate) or not 0<=rate<=1: raise ValueError("Invalid observed conversion rate")
        factor=float(np.clip(rate/ref,.35,2.5))
        factors.append(factor)
        audit.append({"name":k[0],"position":k[1],"factor":factor,
                      "source":"player_shrunk" if info else "position_prior",
                      "opportunities":info["opportunities"] if info else 0.})
    return np.asarray(factors+[1.]),audit
