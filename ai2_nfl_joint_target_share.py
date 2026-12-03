"""Research-only same-game receiving share model.

A receiver's conditional target share uses the actual team QB attempts in
the SAME historical game. Omitted receivers and unattributed attempts retain
a measured joint budget. No current-week outcomes or inferred active status.
"""
import numpy as np
import pandas as pd
from props_data import included_history
from ai2_nfl_matchups import canonical_team
from ai2_nfl_auto_baselines import _norm_name

SOURCE="nflverse prior completed same-team target/attempt observations"

def pregame_target_profiles(history,season,week,window=6,*,min_games=3):
    h=included_history(history,season,week)
    h=h[h.season.eq(season)].copy()
    h["team_key"]=h.recent_team.map(canonical_team)
    out={}
    for team,frame in h.groupby("team_key"):
        if not team: continue
        rows=[]
        for (yr,wk),g in frame.groupby(["season","week"],sort=True):
            q=g[g.position.astype(str).str.upper().eq("QB")]
            skill=g[g.position.astype(str).str.upper().isin(["RB","WR","TE"])]
            if q.empty or skill.empty or q.attempts.isna().any() or skill.targets.isna().any(): continue
            attempts=float(q.attempts.sum())
            if not 10<=attempts<=65 or (skill.targets<0).any(): continue
            names=skill.player_name.map(_norm_name)
            if names.duplicated().any() or names.eq("").any(): continue
            targets=dict(zip(names,skill.targets.astype(float)))
            assigned=sum(targets.values())
            if assigned>attempts: continue
            rows.append({"season":int(yr),"week":int(wk),"attempts":attempts,
                         "targets":targets,"unattributed":attempts-assigned})
        rows=rows[-window:]
        if len(rows)>=min_games:
            out[team]={"source":SOURCE,"season":int(season),"week":int(week),"games":rows}
    return out

def reconcile_target_share(active,other,names,profile,*,season,week,strength=.7):
    """Blend current allocation with observed same-game conditional shares.

    Estimate named shares only on historical appearances, not imputed zeros.
    Require a jointly observed recent receiver core before estimating the
    OTHER floor. Never cut below the measured omitted/unattributed budget.
    Rescale *shares* only, leaving the team's existing attempt count intact.
    """
    a=np.asarray(active,float).copy()
    other=float(other)
    if a.ndim!=1 or len(a)!=len(names) or not np.isfinite(a).all() or (a<0).any() or not np.isfinite(other) or other<0:
        raise ValueError("Invalid receiving opportunity budget")
    if not 0<=strength<=1: raise ValueError("Invalid target share strength")
    total=float(a.sum()+other)
    if total<=0: raise ValueError("Empty target budget")
    base=np.append(a,other)/total
    audit={"status":"no_profile","before_other_share":float(base[-1]),"after_other_share":float(base[-1]),
           "source":SOURCE,"players":[],"budget_before":total,"budget_after":total}
    if not profile or strength==0: return a,other,audit
    if profile.get("source")!=SOURCE or (profile.get("season"),profile.get("week"))!=(int(season),int(week)):
        raise ValueError("Unverified target profile or wrong target week")
    rows=profile["games"]
    if len(rows)<3: return a,other,audit
    keys=[_norm_name(n) for n in names]
    if len(set(keys))!=len(keys): raise ValueError("Duplicate modeled receiver identity")
    for row in rows:
        if (row["season"],row["week"]) >= (season,week): raise ValueError("Target/future week in target profile")
        if row["attempts"]<=0 or any(v<0 for v in row["targets"].values()) or not np.isclose(sum(row["targets"].values())+row["unattributed"],row["attempts"]):
            raise ValueError("Invalid observed target accounting")
    weights=np.power(.85,np.arange(len(rows)-1,-1,-1))
    keyset=set(keys)
    # Conditional on the current modeled core accounting for at least 70%
    # of its historical allocated share: do not donate targets from an absent
    # prior starter merely because he is not in this retrospective pool.
    core=[k for k,v in zip(keys,base[:-1]) if v>=.08]
    joint=[i for i,r in enumerate(rows) if core and sum(k in r["targets"] for k in core)>=.7*len(core)]
    if len(joint)<3:
        audit["status"]="insufficient_joint_receiver_core"
        return a,other,audit
    w=weights[joint]
    denominator=sum(weights[i]*rows[i]["attempts"] for i in joint)
    omitted=sum(weights[i]*sum(v for k,v in rows[i]["targets"].items() if k not in keyset) for i in joint)/denominator
    unattributed=sum(weights[i]*rows[i]["unattributed"] for i in joint)/denominator
    floor=float(np.clip(omitted+unattributed,0.,1.))
    candidate=base[:-1].copy()
    for j,key in enumerate(keys):
        idx=[i for i in joint if key in rows[i]["targets"]]
        if len(idx)<3 or a[j]<=0: continue
        denom=sum(weights[i]*rows[i]["attempts"] for i in idx)
        obs=sum(weights[i]*rows[i]["targets"][key] for i in idx)/denom
        reliability=len(idx)/(len(idx)+3.)
        # Preserve context/snap effects by blending rather than overwriting.
        candidate[j]=(1-strength*reliability)*base[j]+strength*reliability*obs
        audit["players"].append({"name":names[j],"games":len(idx),"observed_share":float(obs),"before_share":float(base[j])})
    if not audit["players"]:
        audit["status"]="insufficient_player_observations"
        return a,other,audit
    # Protect historical omitted/unattributed volume; do not increase total
    # named receiver shares beyond the actual remaining team attempt share.
    if candidate.sum()>1.-floor:
        candidate*=max(0.,1.-floor)/candidate.sum()
    new_other=float(1.-candidate.sum())
    new_a=candidate*total
    new_other*=total
    if not np.isclose(new_a.sum()+new_other,total,atol=1e-8,rtol=0) or new_other<0:
        raise ValueError("Target budget not conserved")
    audit.update(status="applied",after_other_share=float(new_other/total),
                 measured_omitted_share=float(omitted),measured_unattributed_share=float(unattributed),
                 joint_games=len(joint),budget_after=float(new_a.sum()+new_other))
    return new_a,new_other,audit


def reconcile_other_share(active,other,names,profile,*,season,week):
    """Use a common team-game denominator for omitted receivers and unassigned
    attempts. Preserve named relative roles, team attempts, and uncertainty.
    Distinct from the prior joint named-share experiment. Only caller may
    enable this in a pregame experiment without concurrent OUT redistribution.
    """
    a=np.asarray(active,float)
    total=float(a.sum()+other)
    if a.ndim!=1 or len(a)!=len(names) or not np.isfinite(a).all() or (a<0).any() or not np.isfinite(other) or other<0 or total<=0:
        raise ValueError("Invalid opportunity budget")
    base=float(other/total)
    audit={"status":"no_profile","before_other_share":base,"after_other_share":base,"source":SOURCE}
    if not profile:return a,other,audit
    if profile.get("source")!=SOURCE or (profile.get("season"),profile.get("week"))!=(int(season),int(week)):
        raise ValueError("Wrong pregame receiving evidence")
    keys=[_norm_name(n) for n in names]
    if len(keys)!=len(set(keys)):raise ValueError("Ambiguous receiver identity")
    named=set(keys)
    core={k for k,v in zip(keys,a) if v/total>=.08}
    rows=profile["games"]
    stamps=[(row["season"],row["week"]) for row in rows]
    if len(stamps)!=len(set(stamps)) or any(s>=(season,week) for s in stamps):raise ValueError("Invalid receiving history date")
    matched=[]
    for i,row in enumerate(rows):
        attempts=float(row["attempts"]); vals=row["targets"]; residual=float(row["unattributed"])
        if not np.isfinite(attempts) or attempts<=0 or residual<0 or not np.isfinite(residual) or any(not np.isfinite(v) or v<0 for v in vals.values()) or not np.isclose(sum(vals.values())+residual,attempts):
            raise ValueError("Invalid team receiving accounting")
        if core and len(core.intersection(vals))>=.7*len(core):
            matched.append((.85**(len(rows)-1-i),attempts,residual+sum(v for k,v in vals.items() if k not in named)))
    if len(matched)<2 or a.sum()<=0:
        audit["status"]="insufficient_joint_core"
        return a,other,audit
    observed=sum(w*v for w,_,v in matched)/sum(w*n for w,n,_ in matched)
    reliability=len(matched)/(len(matched)+4.)
    # Shrink toward the previous forecast; cap movement at 10 percentage points.
    revised=float(np.clip(base+np.clip(reliability*(observed-base),-.10,.10),0.,1.))
    next_other=revised*total
    next_active=a*((total-next_other)/a.sum())
    if not np.isclose(next_active.sum()+next_other,total,rtol=0,atol=1e-7):
        raise ValueError("Receiving budget not conserved")
    audit.update(status="applied",observed_other_share=float(observed),after_other_share=revised,matched_team_games=len(matched),budget=total)
    return next_active,next_other,audit
