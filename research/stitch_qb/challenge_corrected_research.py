"""Corrected historical challenge, using unchanged QB engine and scoring definitions.
Separate forecast contexts from completed labels; actual runner ID in historical_label_adapter
replaces the original loader's incorrect QB rushing attribution. Keep all active QBs.
Unknown actual starter games are scored but excluded from starter-dependent engine learning.
"""
import argparse,csv,gzip,json,math,copy
from pathlib import Path
from collections import defaultdict
from dataclasses import replace
import numpy as np
import pregame_data as P
import qb_engine as Q
import qb_mixture as M
import historical_label_adapter as H
from standing_qb_benchmarks import Bench,walk_bench

def load(year):
    data=Path("starter_replay_inputs");out=Path("final_research_out")
    ros=defaultdict(list);pr=defaultdict(dict)
    for r in P.read(out/"pregame_active.csv"):ros[r["game_id"],r["team"]].append(r)
    for r in P.read(out/"starter_probs.csv"):pr[r["game_id"],r["team"]][r["qb_id"]]=float(r["prob"])
    rule=P.starters_for(out)
    labels={(r["game_id"],r["team"]):r["qb_id"] for r in P.read(out/"completed_starter_labels.csv")}
    sched={(g["game_id"],t):g for g,t in P.team_games(P.load_games(data)) if g["result"] and int(g["season"])<=year and int(g["season"])>=2021}
    games=[];pre={};listed={};top={};keyids={};fallback=[];unknown=[];seen=set()
    for y in range(2021,year+1):
        pp=defaultdict(list)
        with gzip.open(data/f"play_by_play_{y}.csv.gz","rt",newline="") as f:
            for r in csv.DictReader(f):
                k=r["game_id"],r["posteam"]
                if k in sched and r["play_type"] in ("pass","run","qb_kneel","qb_spike") and not Q._f(r,"two_point_attempt"):pp[k].append(r)
        for k,plays in sorted(pp.items()):
            sg=sched[k];t=(y,int(sg["week"]),k[1])
            assert t not in listed
            qbs=sorted({r["gsis_id"] for r in ros[k] if r["status"]=="ACT" and r["position"]=="QB"})
            assert qbs
            if y>=2022:assert set(pr[k])==set(qbs),(k,"probability coverage")
            pick=rule.get(k)
            if pick not in qbs:
                pick=max(pr[k],key=pr[k].get) if pr[k] else qbs[0];fallback.append(k)
            assert pick in qbs
            active={r["gsis_id"]:{"FB":"RB","HB":"RB"}.get(r["position"],r["position"]) for r in ros[k] if r["status"]=="ACT" and r["position"] in ("RB","FB","HB","WR","TE")}
            opp=sg["away_team"] if sg["home_team"]==k[1] else sg["home_team"]
            # Forecast context uses only schedule, rule/probabilities, and active list.
            p=Q.Pregame(y,int(sg["week"]),k[1],opp,pick,next((q for q in qbs if q!=pick),"RELIEF"),active)
            pre[t]=p;listed[t]=qbs;top[t]=pick;keyids[t]=k
            # Retrospective labels constructed separately. Adapter credits actual runner ID.
            g=H.build_team_game(plays,ros[k],pick);g.validate()
            assert g.pre.active==active and g.pre.opp==opp
            true=labels.get(k)
            if true:assert true in qbs,(k,true)
            else:unknown.append(k)
            hp=replace(p,starter=true or "",backup=next((q for q in qbs if q!=true),"RELIEF"))
            games.append(Q.TeamGame(hp,g.qbs));seen.add(k)
    assert seen==set(sched),(set(sched)-seen,seen-set(sched))
    print("CORRECTED_POPULATION",len(games),"unknown",unknown,"rule_fallback",fallback,flush=True)
    return games,pre,listed,top,keyids

def run(year):
    games,pre,listed,top,keyids=load(year)
    train=[g for g in games if g.pre.season<year and g.pre.starter]
    weeks=Q.by_week([g for g in games if g.pre.season==year])
    e=Q.QBEngine().fit(train);fr=copy.deepcopy(e);fr.freeze_qb(weeks[0][0])
    b=Bench();hist=defaultdict(list);pool=[];known={q for g in games if g.pre.season<year for q in g.qbs}
    def remember(wk):
        for g in wk:
            l=g.qbs.get(g.pre.starter)
            if l:
                v=l.stats();hist[g.pre.starter].append(v);pool.append(v)
    for t,wk in Q.by_week([g for g in games if g.pre.season<year]):
        walk_bench(b,wk,listed,top);remember(wk)
    rows=[];seen=set()
    for t,wk in weeks:
        idx={id(g):i for i,g in enumerate(wk)}
        def forecast(g,k,pick,center):
            p=pre[k];qs=listed[k];w={q:float(q==pick) for q in qs}
            # No label or outcome is passed to either forecast.
            ss={"engine":M.simulate(e,p,w,1000,[*t,idx[id(g)]]),
                "frozen_qb":M.simulate(fr,p,w,1000,[*t,idx[id(g)]])}
            h=hist[pick][-8:];h=h if len(h)>=2 else pool[-200:]
            for q in qs:
                line=g.qbs.get(q);actual=line.stats() if line else M.ZERO
                for stat in Q.QB_STATS:
                    row=dict(season=t[0],week=t,game_id=keyids[k][0],team=k[2],qb=q,role="starter" if q==pick else "backup",
                        known=q in known,stat=stat,actual=float(actual[stat]),unresolved=not bool(g.pre.starter))
                    for a,sim in ss.items():
                        x=sim["qbs"][q][stat];row[a]=Q.crps(x,actual[stat])
                        if a=="engine":
                            lo,hi=np.quantile(x,[.1,.9]);row["cover80"]=bool(lo<=actual[stat]<=hi);row["mean"]=float(np.mean(x))
                    for a in ("league","oppadj"):
                        row[a]=Q.crps(b.sample(a,stat,center,q==pick),actual[stat])
                    row["raw_trailing"]=Q.crps([v[stat] for v in h],actual[stat]) if q==pick and h else math.nan
                    ix=(k,q,stat);assert ix not in seen;seen.add(ix);rows.append(row)
        walk_bench(b,wk,listed,top,forecast)
        # Only after this week's predictions: completed-game labels become history.
        complete=[g for g in wk if g.pre.starter]
        if complete:e.observe(complete);fr.observe(complete)
        remember(wk)
        print("CORRECTED_WEEK",t,len(wk),len(rows),flush=True)
    expected={(k,q,s) for k,qs in listed.items() if k[0]==year for q in qs for s in Q.QB_STATS}
    assert expected==seen
    print("CORRECTED_SCORE_COVERAGE",year,len(expected),len(seen),flush=True)
    dst=Path("corrected_challenge_result");dst.mkdir(exist_ok=True)
    # Serialize week as number for cross-season pooled analysis.
    for r in rows:r["week"]=r["week"][1]
    P.write(dst/f"rows_{year}.csv",list(rows[0]),rows)

def summarize(rows):
    for r in rows:r["week"]=(int(r["season"]),int(r["week"]));r["known"]=str(r["known"])=="True"
    for years in [(2023,),(2024,),(2025,),(2026,),(2024,2025,2026),(2025,2026)]:
        for scope in ("all_active","rule_starter","known_starter"):
            for stat in Q.QB_STATS:
                v=[r for r in rows if int(r["season"]) in years and r["stat"]==stat and (scope=="all_active" or (r["role"]=="starter" and (scope!="known_starter" or r["known"])))]
                if not v:continue
                for r in v:
                    for a in ("engine","frozen_qb","league","oppadj","raw_trailing","actual","mean"):r[a]=float(r[a])
                avg=np.mean([r["actual"] for r in v]);bias=np.mean([r["mean"]-r["actual"] for r in v])
                d=dict(years=years,population=scope,stat=stat,n=len(v),bias_pct=float(100*bias/avg) if avg else None,
                    cover80=float(np.mean([str(r["cover80"])=="True" for r in v])),
                    frozen=Q.compare(v,"frozen_qb","engine"),league=Q.compare(v,"league","engine"),oppadj=Q.compare(v,"oppadj","engine"),
                    trailing=Q.compare(v,"raw_trailing","engine") if scope!="all_active" else None)
                print("CORRECTED_GATE",json.dumps(d),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--season",type=int);a.add_argument("--summary",nargs="+");x=a.parse_args()
    if x.summary:summarize([r for f in x.summary for r in P.read(Path(f))])
    else:run(x.season)
