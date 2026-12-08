"""Historical label adapter. Original prediction engines are not modified.

Only roster and fixed pregame starter inputs construct Pregame. Actual plays
construct outcome labels separately. Non-QB runs lack QB-on-field IDs in PBP:
assign their tenure to the latest observed QB action (first observed action
for the opening plays). This is an explicitly retrospective label proxy,
NOT an announced starter or a forecast input. Non-QB trick passes remain
excluded consistently with the original QB engine.
"""
from collections import defaultdict
import qb_engine as Q
import def_engine as D

def build_team_game(plays, roster, starter):
    """One completed team-game. roster contains ACT and INA records for this game."""
    if not starter or not roster:
        raise ValueError("missing pregame starter or roster")
    ps=sorted(plays,key=lambda r:float(r["play_id"]))
    if not ps:raise ValueError("no qualifying plays")
    pos={r["gsis_id"]:{"FB":"RB","HB":"RB"}.get(r["position"],r["position"]) for r in roster}
    active={r["gsis_id"]:pos[r["gsis_id"]] for r in roster if r["status"]=="ACT" and pos[r["gsis_id"]] in ("QB","RB","WR","TE")}
    qbids={q for q,p in pos.items() if p=="QB"}
    if not active or starter not in active or active[starter]!="QB":
        raise ValueError("starter not on pregame active QB list")
    a=ps[0]
    pre=D.AdvPregame(int(a["season"]),int(a["week"]),a["posteam"],a["defteam"],starter,
        next((q for q,p in active.items() if p=="QB" and q!=starter),"RELIEF"),
        {q:p for q,p in active.items() if p!="QB"})
    g=D.AdvGame(pre,{})
    def classify(r):
        scr=bool(Q._f(r,"qb_scramble"))
        drop=scr or bool(Q._f(r,"pass_attempt")) or bool(Q._f(r,"sack"))
        rush=not drop and bool(Q._f(r,"rush_attempt"))
        passer=r["rusher_player_id"] if scr else r["passer_player_id"]
        runner=r["rusher_player_id"]
        actor=passer if drop else runner if rush else ""
        return scr,drop,rush,actor,runner
    # Outcome-only tenure proxy; never set pre.starter from this value.
    first=next((actor for r in ps for scr,drop,rush,actor,runner in [classify(r)]
                if (drop or rush) and actor in qbids),None)
    if first is None:raise ValueError("no identified QB action in completed labels")
    current=first
    def add(d,key,cell,vals):
        v=d.setdefault(key,{}).setdefault(cell,[0]*len(vals))
        for i,x in enumerate(vals):v[i]+=x
    for r in ps:
        scr,drop,rush,actor,runner=classify(r)
        if not (drop or rush):continue
        if drop and actor not in qbids:continue
        if actor in qbids:current=actor
        l=g.qbs.setdefault(current,Q.QBLine())
        l.plays+=1
        yl=D._num(r,"yardline_100")
        zone="4 unknown" if yl is None else "1 in5" if yl<=5 else "2 in10" if yl<=10 else "3 in20" if yl<=20 else "4 open"
        td=int(Q._f(r,"rush_touchdown"));yd=Q._f(r,"rushing_yards")
        if rush:
            add(g.rz_rush,runner,zone,(1,td))
            if runner in qbids:
                l.carries+=1;l.carry_yards+=yd;l.rush_tds+=td
            else:
                v=g.runners.setdefault(runner,[0]*5);big=yd>=10
                for i,x in enumerate((1,yd,int(big),yd if big else 0,td)):v[i]+=x
            continue
        l.dropbacks+=1
        g.hits[current]=g.hits.get(current,0)+int(bool(Q._f(r,"qb_hit") or Q._f(r,"sack")))
        if Q._f(r,"sack"):l.sacks+=1;continue
        if scr:
            l.scrambles+=1;l.scramble_yards+=yd;l.rush_tds+=td
            add(g.rz_rush,current,zone,(1,td));continue
        l.ints+=int(Q._f(r,"interception"))
        rid=r["receiver_player_id"];ca=int(Q._f(r,"complete_pass"))
        if rid in ("","NA") and not ca:l.untargeted+=1;continue
        rid=rid or "UNKNOWN"
        y=Q._f(r,"passing_yards") if ca else 0
        ptd=int(ca and Q._f(r,"pass_touchdown"))
        v=l.targets.setdefault(rid,[0,0,0,0])
        for i,x in enumerate((1,ca,y,ptd)):v[i]+=x
        air=D._num(r,"air_yards")
        cell="unknown" if air is None else "short" if air<10 else "mid" if air<20 else "deep"
        add(g.depth,(current,rid),cell,(1,ca,y))
        if ca:add(g.rz_pass,(current,rid),zone,(1,ptd))
    g.validate()
    # Stronger label reconciliation checks; no correcting labels from weekly totals.
    for q,l in g.qbs.items():
        for r,v in l.targets.items():
            cells=g.depth[q,r]
            assert [sum(x[j] for x in cells.values()) for j in range(3)]==v[:3]
        rz=g.rz_rush.get(q,{})
        assert sum(x[0] for x in rz.values())==l.carries+l.scrambles
        assert sum(x[1] for x in rz.values())==l.rush_tds
    for r,v in g.runners.items():
        assert sum(x[0] for x in g.rz_rush[r].values())==v[0]
        assert sum(x[1] for x in g.rz_rush[r].values())==v[4]
    return g

def load(pbp_csvs,roster_csv,starters):
    import csv
    rosters=defaultdict(list)
    with open(roster_csv,newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f):rosters[r["game_id"],r["team"]].append(r)
    ps=defaultdict(list)
    for path in pbp_csvs:
        with open(path,newline="",encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["posteam"] and r["play_type"] in ("pass","run","qb_kneel","qb_spike") and not Q._f(r,"two_point_attempt"):
                    ps[r["game_id"],r["posteam"]].append(r)
    out=[];errors=[]
    for key,plays in sorted(ps.items()):
        try:out.append(build_team_game(plays,rosters.get(key,[]),starters.get(key)))
        except (ValueError,KeyError,AssertionError) as e:
            errors.append({"game_id":key[0],"team":key[1],"reason":repr(e),"missing_starter":key not in starters})
    return out,errors
