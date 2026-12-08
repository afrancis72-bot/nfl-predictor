"""All-active QB replay, corrected historical labels. No predictive engine changes.
Forecast pregame objects use only the roster and pregame probability/rule files.
Actual-starter labels are used in a separately marked oracle and completed history.
Unknown actual starters: score every active QB; do not train starter-dependent
rates on those games and do not assign an oracle starter.
"""
import argparse,csv,gzip,json
from pathlib import Path
from collections import defaultdict,Counter
from dataclasses import replace
import numpy as np
import pregame_data as P
import qb_engine as Q
import qb_mixture as M
import historical_label_adapter as H

def main(y):
    data=Path("starter_replay_inputs");out=Path("corrected_replay_out")
    result=Path("replay_result");result.mkdir(exist_ok=True)
    rosters=defaultdict(list);probs=defaultdict(dict)
    for r in P.read(out/"pregame_active.csv"):rosters[r["game_id"],r["team"]].append(r)
    for r in P.read(out/"starter_probs.csv"):probs[r["game_id"],r["team"]][r["qb_id"]]=float(r["prob"])
    rule=P.starters_for(out)
    labels={(r["game_id"],r["team"]):r["qb_id"] for r in P.read(out/"completed_starter_labels.csv")}
    sched={(g["game_id"],t):g for g,t in P.team_games(P.load_games(data)) if g["result"] and int(g["season"])<=y}
    # Pregame candidate set independently derived from active roster.
    candidates={k:sorted({r["gsis_id"] for r in rosters[k] if r["status"]=="ACT" and r["position"]=="QB"}) for k in sched}
    assert all(candidates.values())
    games={};history={};pregame={};fallback=[];missing_history=[]
    for yr in range(2021,y+1):
        ps=defaultdict(list)
        with gzip.open(data/f"play_by_play_{yr}.csv.gz","rt",newline="") as fh:
            for r in csv.DictReader(fh):
                k=r["game_id"],r["posteam"]
                if k in sched and r["play_type"] in ("pass","run","qb_kneel","qb_spike") and not Q._f(r,"two_point_attempt"):ps[k].append(r)
        for k in sorted(ps):
            active=candidates[k];pick=rule.get(k)
            if yr==y:
                assert set(probs[k])==set(active)
                if pick is None:
                    pick=max(probs[k],key=probs[k].get);fallback.append(k)
                assert pick in active
                # The only forecast context is built before loading completed labels.
                a=ps[k][0]
                rec={r["gsis_id"]:{"FB":"RB","HB":"RB"}.get(r["position"],r["position"]) for r in rosters[k] if r["status"]=="ACT" and r["position"] in ("RB","FB","HB","WR","TE")}
                pregame[k]=Q.Pregame(yr,int(a["week"]),k[1],a["defteam"],pick,next((q for q in active if q!=pick),"RELIEF"),rec)
                # Actual lines are kept separately from forecast context.
                g=H.build_team_game(ps[k],rosters[k],pick);games[k]=g
                assert g.pre.active==pregame[k].active
            else:
                # Historical-only construction. No forecast is performed for these years.
                if not labels.get(k):missing_history.append(k);continue
                g=H.build_team_game(ps[k],rosters[k],labels[k])
            true=labels.get(k)
            if true:
                assert true in active,(k,true)
                p=g.pre
                hp=Q.Pregame(p.season,p.week,p.team,p.opp,true,next((q for q in active if q!=true),"RELIEF"),dict(p.active))
                history[k]=Q.TeamGame(hp,g.qbs)
            elif yr==y:missing_history.append(k)
    expected={k for k,g in sched.items() if int(g["season"])==y}
    assert set(games)==expected,(expected-set(games),set(games)-expected)
    assert set(pregame)==expected
    train=[g for k,g in history.items() if g.pre.season<y]
    print("TRAINING_GAMES",len(train),"MISSING_HISTORY_LABELS",missing_history,"TEST_GAMES",len(expected),"RULE_FALLBACK",fallback,flush=True)
    eng=Q.QBEngine().fit(train)
    weeks=defaultdict(list)
    for k in sorted(expected):weeks[pregame[k].week].append(k)
    rows=[];seen=set()
    for week,keys in sorted(weeks.items()):
        for i,k in enumerate(keys):
            p=pregame[k];listed=candidates[k];pick=p.starter
            w=probs[k];one=lambda q:{x:float(x==q) for x in listed}
            # Forecast calls have no access to completed-game starter labels or outcome objects.
            sims={"mix":M.simulate(eng,p,w,1000,[y,week,i]),"rule":M.simulate(eng,p,one(pick),1000,[y,week,i])}
            # Only after both forecast arms are generated: retrospective oracle and scoring.
            true=labels.get(k)
            if true:sims["known"]=M.simulate(eng,p,one(true),1000,[y,week,i])
            rr=M.score_game(sims,games[k],listed)
            for r in rr:
                r.update(game_id=k[0],wrong=(pick!=true) if true else None,skipped_before=pick not in games[k].qbs,
                         unresolved=not bool(true),fallback=k in fallback,known=r.get("known",float("nan")))
                if r["kind"]=="qb":
                    ix=(k,r["who"],r["stat"]);assert ix not in seen;seen.add(ix)
            rows.extend(rr)
        completed=[history[k] for k in keys if k in history]
        if completed:eng.observe(completed)
        print("WEEK",week,"team_games",len(keys),"rows",len(rows),flush=True)
    exp={(k,q,s) for k in expected for q in candidates[k] for s in Q.QB_STATS}
    assert seen==exp,(len(exp-seen),len(seen-exp))
    print("ALL_ACTIVE_QB_COVERAGE",len(exp),len(seen),"missing",len(exp-seen),flush=True)
    report=[]
    for scope,subset in [("all",rows),("regular",[r for r in rows if sched[r["game_id"],r["team"]]["game_type"]=="REG"])]:
        for kind,stats in [("qb",Q.QB_STATS),("rec",Q.REC_STATS)]:
            for stat in stats:
                v=[r for r in subset if r["kind"]==kind and r["stat"]==stat]
                z=[r for r in v if not r["unresolved"]]
                gain=Q.compare(v,"rule","mix")
                oracle=Q.compare(z,"rule","known") if z else None
                d=dict(scope=scope,kind=kind,stat=stat,n=len(v),mixture_vs_rule=gain,oracle_vs_rule=oracle,oracle_n=len(z))
                report.append(d);print("REPLAY_REPORT",json.dumps(d),flush=True)
    with (result/"scores.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    (result/"report.json").write_text(json.dumps(report,indent=2))
    (result/"coverage.json").write_text(json.dumps(dict(expected_team_games=len(expected),expected_qb_stat_rows=len(exp),scored_qb_stat_rows=len(seen),fallback=fallback,missing_history=missing_history),indent=2))

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--season",type=int,required=True);main(a.parse_args().season)
