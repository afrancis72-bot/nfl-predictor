"""Research diagnostic: Stitch QB engine on real NFL data.
Prior-week roster and starter proxies are NOT confirmed pregame snapshots.
Only completed historical PBP provides labels. No live deployment.
"""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from props_data import fetch_weekly,clean_weekly
from ai2_nfl_matchups import canonical_team
from ai2_nfl_pbp_drives import PBP_RELEASE
from research.stitch_qb import qb_engine as Q

COLS=["season","week","season_type","game_id","play_id","posteam","defteam",
      "play_type","pass_attempt","sack","qb_scramble","rush_attempt",
      "complete_pass","interception","passing_yards","rushing_yards","pass_touchdown",
      "rush_touchdown","two_point_attempt","passer_player_id","receiver_player_id","rusher_player_id"]
FIELDS={"attempts":"attempts","completions":"completions","pass_yards":"passing_yards",
        "pass_tds":"passing_tds","ints":"interceptions","carries":"carries",
        "rush_yards":"rushing_yards","rush_tds":"rushing_tds"}
def number(r,k):
    v=getattr(r,k)
    return float(v) if pd.notna(v) else 0.
def pid(r,k):
    v=getattr(r,k)
    return str(v) if pd.notna(v) and str(v) not in ("","NA") else None

def label_game(ps,positions):
    """Reconstruct label-only QB lines. Tenure of runs without QB identity is a proxy."""
    qbs={};q=None
    records=list(ps.itertuples(index=False))
    # This is used ONLY to reconstruct completed-game labels, never for Pregame.
    for r in records:
        z=pid(r,"rusher_player_id") if number(r,"qb_scramble") else pid(r,"passer_player_id")
        if z and positions.get(z)=="QB":
            q=z;break
    if q is None:return {}
    for r in records:
        scr=number(r,"qb_scramble")>0
        drop=scr or number(r,"pass_attempt")>0 or number(r,"sack")>0 or r.play_type=="qb_spike"
        rush=number(r,"rush_attempt")>0 or r.play_type=="qb_kneel"
        if not (drop or rush):continue
        passer=pid(r,"rusher_player_id") if scr else pid(r,"passer_player_id")
        runner=pid(r,"rusher_player_id")
        if drop:
            if positions.get(passer)!="QB":continue
            q=passer
        elif positions.get(runner)=="QB":
            q=runner
        l=qbs.setdefault(q,Q.QBLine())
        l.plays+=1
        if not drop:
            if runner==q:
                l.carries+=1;l.carry_yards+=number(r,"rushing_yards")
                l.rush_tds+=int(number(r,"rush_touchdown")>0)
            continue
        l.dropbacks+=1
        if number(r,"sack"):l.sacks+=1
        elif scr:
            l.scrambles+=1;l.scramble_yards+=number(r,"rushing_yards")
            l.rush_tds+=int(number(r,"rush_touchdown")>0)
        else:
            l.ints+=int(number(r,"interception")>0)
            rec=pid(r,"receiver_player_id");catch=int(number(r,"complete_pass")>0)
            if rec is None and not catch:l.untargeted+=1
            else:
                v=l.targets.setdefault(rec or "UNKNOWN",[0,0,0,0])
                v[0]+=1;v[1]+=catch
                v[2]+=number(r,"passing_yards") if catch else 0
                v[3]+=int(catch and number(r,"pass_touchdown")>0)
    return qbs

def build(years):
    h=clean_weekly(fetch_weekly(years)).copy()
    h=h[h.player_id.notna()].copy()
    h["player_id"]=h.player_id.astype(str);h["team"]=h.recent_team.map(canonical_team)
    h["position"]=h.position.astype(str).str.upper()
    h["position"]=h.position.replace({"FB":"RB","HB":"RB"})
    h=h[h.position.isin(["QB","RB","WR","TE"])]
    h=h.drop_duplicates(["season","week","team","player_id"],keep=False)
    games=[];audit=[];load=[]
    for y in years:
        p=pd.read_parquet(PBP_RELEASE.format(season=y),columns=COLS)
        p=p[p.season_type.eq("REG")&p.posteam.notna()&p.defteam.notna()&p.play_type.isin(["pass","run","qb_kneel","qb_spike"])&p.two_point_attempt.fillna(0).eq(0)].copy()
        p["team"]=p.posteam.map(canonical_team);p["opp"]=p.defteam.map(canonical_team)
        hh=h[h.season.eq(y)]
        # All current-season positions are used only for reconstructing labels.
        pos=hh.drop_duplicates("player_id",keep="last").set_index("player_id").position.to_dict()
        for w,wk in p.groupby("week",sort=True):
            prior=hh[hh.week.lt(w)&hh.week.ge(w-3)].sort_values("week")
            prior=prior.drop_duplicates("player_id",keep="last")
            # Actual historical role summaries are strictly lagged.
            past=hh[hh.week.lt(w)&hh.week.ge(w-3)]
            qb=past[past.position.eq("QB")].groupby(["team","player_id"]).attempts.sum()
            for (gid,team),ps in wk.groupby(["game_id","team"],sort=True):
                qbs=label_game(ps.sort_values("play_id"),pos)
                if not qbs:continue
                # Label reconstruction reconciliation, independently of forecast universe.
                actual=hh[hh.week.eq(w)&hh.team.eq(team)&hh.position.eq("QB")]
                for a in actual.itertuples(index=False):
                    l=qbs.get(a.player_id,Q.QBLine()).stats()
                    audit.append(dict(season=int(y),week=int(w),team=team,player_id=a.player_id,
                                      **{f"pbp_{k}":l[k] for k in FIELDS},
                                      **{f"weekly_{k}":getattr(a,v) for k,v in FIELDS.items()}))
                pre=prior[prior.team.eq(team)]
                candidates=pre[pre.position.eq("QB")].player_id.tolist()
                candidates=sorted(candidates,key=lambda x:(-float(qb.get((team,x),0)),x))
                # No current-week actual starter or receiver identities allowed.
                if not candidates:
                    load.append((y,int(w),team,"no_prior_qb"));continue
                receivers=pre[pre.position.ne("QB")].set_index("player_id").position.to_dict()
                if not receivers:
                    load.append((y,int(w),team,"no_prior_receivers"));continue
                g=Q.TeamGame(Q.Pregame(int(y),int(w),team,str(ps.opp.iloc[0]),candidates[0],candidates[1] if len(candidates)>1 else "RELIEF",receivers),qbs)
                try:g.validate()
                except ValueError:
                    load.append((y,int(w),team,"inconsistent_labels"));continue
                load.append((y,int(w),team,"proxy_starter_observed" if g.pre.starter in qbs else "proxy_starter_missing"))
                games.append(g)
        print("QB_SOURCE",y,"team_games",len([g for g in games if g.pre.season==y]),flush=True)
    return games,pd.DataFrame(audit),pd.DataFrame(load,columns=["season","week","team","status"])

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--test-season",type=int,required=True);a=ap.parse_args()
    y=a.test_season
    out=Path("qb_real_diagnostic");out.mkdir(exist_ok=True)
    games,audit,coverage=build(list(range(2021,y+1)))
    audit.to_csv(out/"label_reconciliation.csv",index=False)
    coverage.to_csv(out/"coverage.csv",index=False)
    reconc=[]
    for season,g in audit.groupby("season"):
        for k in FIELDS:
            x=g[f"pbp_{k}"];v=g[f"weekly_{k}"];den=float(v.abs().sum())
            reconc.append(dict(season=int(season),stat=k,aggregate_abs_relative_error=float(abs(x.sum()-v.sum())/max(den,1)),individual_abs_relative_error=float((x-v).abs().sum()/max(den,1))))
    print("QB_LABEL_RECONCILIATION",json.dumps(reconc),flush=True)
    print("QB_COVERAGE",coverage.groupby(["season","status"]).size().to_string(),flush=True)
    # Stop before model fit if critical pass labels fail Stitch's preregistered 1% gate.
    critical={"attempts","completions","pass_yards","pass_tds","ints"}
    if any(r["aggregate_abs_relative_error"]>.01 for r in reconc if r["stat"] in critical):
        raise ValueError("Passing label reconciliation gate failed; inspect audit")
    rows,diag=Q.walk_forward(games,y,n=1000)
    df=pd.DataFrame(rows);df.to_csv(out/"forecasts.csv",index=False)
    pd.DataFrame(diag).to_json(out/"diagnosis.json",orient="records")
    report={"season":y,"scope":"Prior-week inferred starter and roster, not timestamped announcements. Scores conditional on proxy starter appearing; missing starters separately counted. Partial QB DK. PBP run tenure proxy. Historical seasons already used in development.","reconciliation":reconc,"stats":{}}
    for k,g in df[df.who.eq(df.qb)].groupby("stat"):
        known=g[g.known]
        rr=g.to_dict("records")
        report["stats"][k]={"n":len(g),"mae":float((g["mean"]-g.actual).abs().mean()),"bias":float((g["mean"]-g.actual).mean()),"coverage80":float(g.cover.mean()),"live_vs_frozen":Q.compare(rr),"live_vs_trailing":Q.compare(rr,"b"),"known_only":Q.compare(known.to_dict("records")) if len(known) else None}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("QB_REAL_REPORT",json.dumps(report),flush=True)
if __name__=="__main__":main()
