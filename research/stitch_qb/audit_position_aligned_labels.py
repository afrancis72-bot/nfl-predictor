"""Gate 3/4: unmodified defense loader and retrospective-only label audit.
No forecasts, model fitting, selection, or actual-starter corrections.
"""
import csv,hashlib,json,traceback
from pathlib import Path
from collections import Counter,defaultdict
import pandas as pd
import numpy as np
import pregame_data as P
import def_engine as D
import historical_label_adapter as H

root=Path("position_aligned_audit");root.mkdir(exist_ok=True)
data=Path("DATA");data.mkdir(exist_ok=True)
out=Path("OUT");out.mkdir(exist_ok=True)
P.fetch(P.GAMES,data/"games.csv",tries=2)
games=P.load_games(data)
for y in P.SEASONS:
    for tag,base in (("depth_charts","depth_charts"),("injuries","injuries"),("weekly_rosters","roster_weekly")):
        name=f"{base}_{y}.csv"
        P.fetch(f"{P.NFLVERSE}/{tag}/{name}",data/name,tries=2)
inj,_=P.build_injuries(data,games)
act,espn=P.build_active(data,games)
dep=P.build_depth(data,games,espn)
T=dict(injuries=inj,active=act,depth=dep,starters=P.build_starters(games,dep,act,inj),weather=[])
P.validate(games,T)
hashes={"active":"a5fb4b200493ecc6725d751ff6a7b6c6a4be36dbf7a4a7c234bbb3cec5958c6b","depth":"07a163b78b7f71b4f9e844c1f22111077a4c8248630937c1db352d899096906d","injuries":"b88987300acf1d21352618e519e0486d79782311392a7f98e3568d14454e22a3","starters":"7f9993c0dca41e2b99356bf9006a5a0b57d93cf9db1271d4d933dbad35f05515"}
for k,h in hashes.items():
    f=out/f"pregame_{k}.csv";P.write(f,list(T[k][0]),T[k])
    assert hashlib.sha256(f.read_bytes()).hexdigest()==h, f"supplied archive mismatch {k}"
print("ALL_FOUR_HASHES_MATCH",flush=True)
# audit source timestamp for ALL schedule rows, including future dates
print("TIMESTAMP_COUNTS",json.dumps({k:sum(bool(x[c]) for x in T[k]) for k,c in [("depth","snapshot"),("injuries","published")]}),flush=True)
played={(g["game_id"],t):g for g,t in P.team_games(games) if g["result"] and g["game_type"]=="REG"}
full={}
for y in P.SEASONS:
    s=pd.read_parquet(f"{P.NFLVERSE}/pbp/play_by_play_{y}.parquet")
    cols=["game_id","season","week","season_type","play_id","posteam","defteam","play_type","pass_attempt","sack","qb_scramble","rush_attempt","complete_pass","interception","passing_yards","rushing_yards","pass_touchdown","rush_touchdown","two_point_attempt","passer_player_id","receiver_player_id","rusher_player_id","air_yards","yardline_100","qb_hit","home_team","spread_line","roof","wind","temp"]
    s=s.loc[s.season_type.eq("REG"),cols].copy()
    # neutralize retrospective context before handing to engine
    for c in ["spread_line","roof","wind","temp"]:s[c]=None
    s=s[s.game_id.isin({g for g,t in played})]
    p=data/f"pbp_{y}.csv";s.to_csv(p,index=False)
    full[y]=p
    print("PBP_READY",y,len(s),flush=True)
results=[];skips=[];errors=[];recon=[];unified=[];position_conflicts=[];mismatch_plays=[]
roster=pd.read_csv(out/"pregame_active.csv",dtype=str)
positions=roster.set_index(["game_id","team","gsis_id"]).position.to_dict()
for clear in [False,True]:
    mode="clear" if clear else "all"; starters=P.starters_for(out,clear_only=clear)
    for y,p in full.items():
        wk=pd.read_csv(f"{P.NFLVERSE}/stats_player/stats_player_week_{y}.csv")
        wk=wk[wk.season_type.eq("REG")].copy()
        teamcol=next(k for k in ["recent_team","team","team_abbr"] if k in wk)
        poscol=next(k for k in ["position","position_group","pos"] if k in wk)
        wk["team_key"]=wk[teamcol].replace({"LAR":"LA","WSH":"WAS"})
        actual=wk.set_index(["week","team_key","player_id"])
        expected={(gid,t):g for (gid,t),g in played.items() if int(g["season"])==y}
        excluded=Counter()
        for (gid,t),g in expected.items():
            if (gid,t) not in starters:
                excluded["no_inferred_starter"]+=1;skips.append(dict(mode=mode,game_id=gid,team=t,reason="no_inferred_starter"))
        try:
            loaded, rejected=H.load([p],out/"pregame_active.csv",starters)
            for e in rejected:
                if not e["missing_starter"]:
                    errors.append(dict(mode=mode,season=y,**e))
                    print("ADAPTER_REJECTION",mode,y,json.dumps(e),flush=True)
        except Exception as e:
            errors.append(dict(mode=mode,season=y,error=repr(e),traceback=traceback.format_exc()))
            print("LOADER_ERROR",mode,y,repr(e),flush=True);continue
        by={(int(g["week"]),t):(gid,t) for (gid,t),g in expected.items()}
        seen=set();rows=[]
        for g in loaded:
            g.validate();key=by[(g.pre.week,g.pre.team)];seen.add(key)
            l=g.qbs.get(g.pre.starter)
            # Distinguish no football participation from a phantom line created by early non-QB runs.
            ix=(g.pre.week,g.pre.team,g.pre.starter)
            if l is None:
                excluded["walk_forward_missing_starter"]+=1;skips.append(dict(mode=mode,game_id=key[0],team=key[1],reason="walk_forward_missing_starter"))
            elif ix not in actual.index or (l.attempts+l.sacks+l.carries+l.scrambles==0):
                excluded["present_but_no_qb_stat_opportunity"]+=1
            fields={"attempts":"attempts","completions":"completions","pass_yards":"passing_yards","pass_tds":"passing_tds","ints":"passing_interceptions","sacks":"sacks_suffered","carries":"carries","rush_yards":"rushing_yards","rush_tds":"rushing_tds"}
            sub=wk[(wk.week==g.pre.week)&(wk.team_key==g.pre.team)]
            # Use the same game-specific position on both sides; the weekly position is not authoritative for this split.
            # Independently reconcile every player\x27s combined rushing total regardless of classification.
            for _,a in sub.iterrows():
                pid=a.player_id; l=g.qbs.get(pid); rr=g.runners.get(pid,[0]*5)
                st=l.stats() if l else {}
                for k,c,j in [("all_carries","carries",0),("all_rush_yards","rushing_yards",1),("all_rush_tds","rushing_tds",4)]:
                    if c not in a or pd.isna(a[c]):continue
                    qstat={"all_carries":"carries","all_rush_yards":"rush_yards","all_rush_tds":"rush_tds"}[k]
                    x=float(st.get(qstat,0))+float(rr[j]);v=float(a[c])
                    unified.append(dict(mode=mode,season=y,game_id=key[0],team=key[1],player_id=pid,stat=k,pbp=x,weekly=v))
                    if k=="all_rush_tds" and x!=v: mismatch_plays.append(dict(mode=mode,season=y,game_id=key[0],team=key[1],player_id=pid,pbp=x,weekly=v))
            for _,a in sub.iterrows():
                pid=a.player_id;line=g.qbs.get(pid);stats=line.stats() if line else {}
                gamepos=positions.get((key[0],key[1],pid),a[poscol])
                if (gamepos=="QB")!=(a[poscol]=="QB"):
                    position_conflicts.append(dict(mode=mode,season=y,game_id=key[0],team=key[1],player_id=pid,roster_pos=gamepos,weekly_pos=a[poscol]))
                d={k:(float(stats.get(k,0)),float(a[v])) for k,v in fields.items() if v in a and pd.notna(a[v]) and gamepos=="QB"}
                rec=np.sum([l.targets.get(pid,[0]*4) for l in g.qbs.values()],axis=0)
                for k,v,j in [("targets","targets",0),("receptions","receptions",1),("rec_yards","receiving_yards",2),("rec_tds","receiving_tds",3)]:
                    if v in a and pd.notna(a[v]):d[k]=(float(rec[j]),float(a[v]))
                if gamepos!="QB":
                    run=g.runners.get(pid,[0]*5)
                    for k,v,j in [("rb_carries","carries",0),("rb_yards","rushing_yards",1),("rb_tds","rushing_tds",4)]:
                        if v in a and pd.notna(a[v]):d[k]=(float(run[j]),float(a[v]))
                for k,(x,v) in d.items():rows.append(dict(mode=mode,season=y,game_id=key[0],team=key[1],player_id=pid,stat=k,pbp=x,weekly=v))
        for key in expected.keys()-seen:
            if key in starters:excluded["loader_excluded"]+=1;skips.append(dict(mode=mode,game_id=key[0],team=key[1],reason="loader_excluded"))
        report=dict(mode=mode,season=y,expected=len(expected),loaded=len(loaded),walk_forward_scored=len(loaded)-excluded["walk_forward_missing_starter"],**excluded)
        results.append(report);print("STARTER_COVERAGE",json.dumps(report),flush=True)
        recon+=rows
pd.DataFrame(results).to_csv(root/"starter_coverage.csv",index=False)
pd.DataFrame(skips).to_csv(root/"skipped_team_games.csv",index=False)
pd.DataFrame(errors).to_json(root/"loader_errors.json",orient="records",indent=2)
pd.DataFrame(position_conflicts).to_csv(root/"position_conflicts.csv",index=False)
pd.DataFrame(mismatch_plays).to_csv(root/"unified_td_discrepancies.csv",index=False)
for m in mismatch_plays:
    if m["mode"]=="all":print("UNIFIED_TD_MISMATCH",json.dumps(m),flush=True)
rr=pd.DataFrame(recon+unified);rr.to_csv(root/"label_reconciliation_rows.csv",index=False)
summary=[]
if len(rr):
    for (m,y,k),g in rr.groupby(["mode","season","stat"]):
        den=max(g.weekly.abs().sum(),1)
        s=dict(mode=m,season=int(y),stat=k,aggregate_error=float(abs(g.pbp.sum()-g.weekly.sum())/den),individual_error=float((g.pbp-g.weekly).abs().sum()/den))
        summary.append(s);print("LABEL_RECONCILIATION",json.dumps(s),flush=True)
pd.DataFrame(summary).to_csv(root/"label_reconciliation_summary.csv",index=False)
print("POSITION_CONFLICT_COUNT",len(position_conflicts),flush=True)
print("LOADER_GATE", "BLOCKED" if errors or any(s["aggregate_error"]>.01 for s in summary) else "AGGREGATE_PASS_PENDING_MANUAL_SOURCE_AUDIT",flush=True)
if errors:raise SystemExit("Adapter rejected nonmissing starter games; no defense selection permitted")
if any(s["aggregate_error"]>.01 for s in summary):raise SystemExit("1% reconciliation gate failed; no defense selection permitted")
