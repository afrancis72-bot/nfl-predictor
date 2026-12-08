"""Defensive preflight on corrected QB replay inputs. No selection or engine changes."""
import csv,gzip,json
from pathlib import Path
from collections import defaultdict,Counter
import pregame_data as P
import qb_engine as Q
import def_engine as D
import historical_label_adapter as H

data=Path("starter_replay_inputs");out=Path("corrected_replay_out")
ros=defaultdict(list);prob=defaultdict(dict)
for r in P.read(out/"pregame_active.csv"):ros[r["game_id"],r["team"]].append(r)
for r in P.read(out/"starter_probs.csv"):prob[r["game_id"],r["team"]][r["qb_id"]]=float(r["prob"])
rule=P.starters_for(out)
labels={(r["game_id"],r["team"]):r["qb_id"] for r in P.read(out/"completed_starter_labels.csv")}
sched={(g["game_id"],t):g for g,t in P.team_games(P.load_games(data)) if g["result"] and g["game_type"]=="REG" and 2023<=int(g["season"])<=2026}
expected=set(sched);seen=set();fail=[];fallback=[];skipped=[];unresolved=[];counts=Counter();statcounts=Counter()
for y in range(2023,2027):
    plays=defaultdict(list)
    with gzip.open(data/f"play_by_play_{y}.csv.gz","rt",newline="") as f:
        for p in csv.DictReader(f):
            k=p["game_id"],p["posteam"]
            if k in expected and p["play_type"] in ("pass","run","qb_kneel","qb_spike") and not Q._f(p,"two_point_attempt"):plays[k].append(p)
    for k,ps in sorted(plays.items()):
        try:
            g0=sched[k];active={r["gsis_id"] for r in ros[k] if r["status"]=="ACT" and r["position"]=="QB"}
            assert active and active==set(prob[k]),(k,"candidate mismatch")
            pick=rule.get(k)
            if not pick:
                pick=max(prob[k],key=prob[k].get);fallback.append(k)
            assert pick in active
            g=H.build_team_game(ps,ros[k],pick)
            g.validate()
            assert g.pre.starter==pick and g.pre.opp==next(t for t in (g0["home_team"],g0["away_team"]) if t!=k[1])
            assert g.pre.spread is None and g.pre.out is None
            assert all(getattr(g.pre,f) is None for f in ("roof","wind","temp"))
            if pick not in g.qbs:skipped.append(k)
            if not labels.get(k):unresolved.append(k)
            counts[y]+=1;statcounts[y,"qb"]+=len(active)*len(Q.QB_STATS)
            statcounts[y,"rec"]+=len(g.pre.active)*len(Q.REC_STATS)
            statcounts[y,"rb"]+=len([r for r,p in g.pre.active.items() if p=="RB"])*len(D.RUN_STATS)
            seen.add(k)
        except (AssertionError,ValueError,KeyError) as e:fail.append(dict(game=k,error=repr(e)))
allpairs=sorted(D.candidates())
weather_ready=(out/"pregame_weather.csv").exists()
eligible=[p for p in allpairs if p[1] not in {"script","personnel"} and (weather_ready or p[1]!="environment")]
report=dict(expected=len(expected),loaded=len(seen),missing=sorted(expected-seen),failures=fail,by_year=dict(counts),expected_stat_rows={f"{y}:{k}":n for (y,k),n in statcounts.items()},old_skip_cases=skipped,rule_fallback=fallback,unresolved_label=unresolved,all_candidates=allpairs,eligible_context_only=eligible,weather_file_present=weather_ready,official_player_audit="INCOMPLETE",selection="BLOCKED_NOT_RUN")
Path("defensive_preflight.json").write_text(json.dumps(report,indent=2))
print("DEFENSIVE_PREFLIGHT",json.dumps(report),flush=True)
assert seen==expected and not fail
