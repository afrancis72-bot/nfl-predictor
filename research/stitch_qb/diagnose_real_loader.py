"""Diagnostic only: isolate historical label errors without changing either engine.
Use only the supplied starter selections. PBP is used solely as completed-game labels.
A game-specific roster slice is tested as a candidate input adapter, not a model change.
"""
import csv,hashlib,json,traceback,tempfile
from pathlib import Path
from collections import Counter,defaultdict
import pandas as pd
import numpy as np
import pregame_data as P
import def_engine as D
import qb_engine as Q

# Reuse the existing independent source audit's exact hash checks and PBP preparation.
# Do not execute its scoring section.
src=Path("audit_real_defense_loader.py").read_text()
prefix=src.split("results=[];skips=[];errors=[];recon=[]",1)[0]
assert prefix!=src
exec(compile(prefix,"audit_real_defense_loader_prefix","exec"))
diag=Path("loader_diagnosis");diag.mkdir(exist_ok=True)
starters=P.starters_for(out)
clear=P.starters_for(out,clear_only=True)
a=pd.read_csv(out/"pregame_active.csv",dtype={"gsis_id":str})
global_pos=dict(zip(a.gsis_id,a.position))
ever_q=set(a.loc[a.position.eq("QB"),"gsis_id"])
switches=a.groupby("gsis_id").position.agg(lambda x: ",".join(sorted(set(x))))
switches=switches[switches.str.contains("QB")&switches.str.contains(",")]
print("MULTI_POSITION_QBS",json.dumps(switches.to_dict()),flush=True)
print("KEYERROR_PLAYER_HISTORY",a[a.gsis_id.eq("00-0036825")].groupby(["season","position"]).size().to_dict(),flush=True)
coverage=[];errors=[];event_rows=[];label_rows=[];position_rows=[]
fields={"attempts":"attempts","completions":"completions","pass_yards":"passing_yards","pass_tds":"passing_tds","ints":"passing_interceptions","sacks":"sacks_suffered","carries":"carries","rush_yards":"rushing_yards","rush_tds":"rushing_tds"}
for y,p in full.items():
    plays=pd.read_csv(p,low_memory=False,dtype={"passer_player_id":str,"rusher_player_id":str,"receiver_player_id":str})
    wk=pd.read_csv(f"{P.NFLVERSE}/stats_player/stats_player_week_{y}.csv",low_memory=False)
    wk=wk[wk.season_type.eq("REG")].copy()
    teamcol=next(k for k in ["recent_team","team","team_abbr"] if k in wk)
    poscol=next(k for k in ["position","position_group","pos"] if k in wk)
    wk["team_key"]=wk[teamcol].replace({"LAR":"LA","WSH":"WAS"})
    counts=Counter()
    for gid,ps in plays.groupby("game_id",sort=True):
        rr=a[a.game_id.eq(gid)]
        pp=ps[ps.posteam.notna()&ps.play_type.isin(["pass","run","qb_kneel","qb_spike"])&ps.two_point_attempt.fillna(0).eq(0)].sort_values("play_id")
        # Reproduce original classification conflict and track actual rush events
        # without replacing or altering forecast starter identity.
        raw=defaultdict(lambda:np.zeros(3))
        assigned=defaultdict(lambda:np.zeros(3))
        localpos=dict(zip(rr.gsis_id,rr.position))
        for team,ts in pp.groupby("posteam"):
            current=starters.get((gid,team))
            if not current:continue
            for rec in ts.fillna("").to_dict("records"):
                scr=bool(Q._f(rec,"qb_scramble"));drop=scr or bool(Q._f(rec,"pass_attempt")) or bool(Q._f(rec,"sack"))
                if not drop and not Q._f(rec,"rush_attempt"):continue
                passer=rec["rusher_player_id"] if scr else rec["passer_player_id"]
                runner=rec["rusher_player_id"]
                if drop and (passer in ever_q)!=(global_pos.get(passer)=="QB"):
                    position_rows.append(dict(season=y,game_id=gid,team=team,play_id=rec["play_id"],passer=passer,global_position=global_pos.get(passer),local_position=localpos.get(passer),description=rec["play_type"]))
                before=current
                if drop and global_pos.get(passer)=="QB":current=passer
                if (scr or not drop) and localpos.get(runner)=="QB":
                    v=np.array([1,Q._f(rec,"rushing_yards"),Q._f(rec,"rush_touchdown")])
                    raw[team,runner]+=v
                    if (scr and global_pos.get(passer)=="QB") or (not drop and runner==current):
                        assigned[team,runner]+=v
                    else:
                        event_rows.append(dict(season=y,game_id=gid,team=team,play_id=rec["play_id"],runner=runner,prior_qb=before,forecast_starter=starters[gid,team],yards=v[1],td=v[2],play_type=rec["play_type"],reason="QB rush while another QB is tracked" if not drop else "QB scramble excluded by global position"))
        # Game-specific roster adapter removes cross-season positional overwrite;
        # original functions are invoked unchanged. No actual starter data used.
        with tempfile.TemporaryDirectory() as tmp:
            gp=Path(tmp)/"game.csv";rp=Path(tmp)/"roster.csv"
            ps.to_csv(gp,index=False);rr.to_csv(rp,index=False)
            try: loaded=D.load_nflverse([gp],[rp],starters)
            except Exception as e:
                errors.append(dict(season=y,game_id=gid,error=repr(e),traceback=traceback.format_exc()))
                counts["failed_games"]+=1
                continue
        counts["loaded_team_games"]+=len(loaded)
        for g in loaded:
            team=g.pre.team;sub=wk[(wk.week==g.pre.week)&(wk.team_key==team)]
            for _,v in sub[sub[poscol].eq("QB")].iterrows():
                pid=v.player_id;l=g.qbs.get(pid);s=l.stats() if l else {}
                rawv=raw[team,pid];av=assigned[team,pid]
                for k,c in fields.items():
                    if c not in v or pd.isna(v[c]):continue
                    j={"carries":0,"rush_yards":1,"rush_tds":2}.get(k)
                    label_rows.append(dict(season=y,game_id=gid,team=team,player_id=pid,stat=k,weekly=float(v[c]),adapter=float(s.get(k,0)),raw_rusher=float(rawv[j]) if j is not None else None,original_assignment=float(av[j]) if j is not None else None,clear=(gid,team) in clear))
    coverage.append(dict(season=y,**counts));print("ADAPTER_COVERAGE",json.dumps(coverage[-1]),flush=True)
pd.DataFrame(errors).to_json(diag/"adapter_errors.json",orient="records",indent=2)
pd.DataFrame(position_rows).to_csv(diag/"position_conflicts.csv",index=False)
pd.DataFrame(event_rows).to_csv(diag/"qb_rush_events_misattributed.csv",index=False)
pd.DataFrame(label_rows).to_csv(diag/"qb_label_diagnostic.csv",index=False)
d=pd.DataFrame(label_rows)
for m in ("all","clear"):
    x=d if m=="all" else d[d.clear]
    for (y,k),z in x.groupby(["season","stat"]):
        den=max(z.weekly.abs().sum(),1)
        v={"mode":m,"season":int(y),"stat":k,"n":len(z),"adapter_error":float(abs(z.adapter.sum()-z.weekly.sum())/den),"adapter_individual_error":float((z.adapter-z.weekly).abs().sum()/den)}
        if k in ("carries","rush_yards","rush_tds"):
            v.update(raw_rusher_error=float(abs(z.raw_rusher.sum()-z.weekly.sum())/den),raw_rusher_individual_error=float((z.raw_rusher-z.weekly).abs().sum()/den),original_assignment_error=float(abs(z.original_assignment.sum()-z.weekly.sum())/den))
        print("DIAGNOSTIC",json.dumps(v),flush=True)
print("POSITION_CONFLICTS",len(position_rows),"MISATTRIBUTED_RUSH_EVENTS",len(event_rows),"ADAPTER_ERRORS",len(errors),flush=True)
for e in position_rows[:20]:print("POSITION_EXAMPLE",json.dumps(e),flush=True)
for e in errors[:10]:print("ADAPTER_ERROR",json.dumps({k:v for k,v in e.items() if k!="traceback"}),flush=True)
print("NO_MODEL_FIT_OR_SELECTION",flush=True)
