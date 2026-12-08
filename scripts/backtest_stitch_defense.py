"""Research-only defense ablation for Stitch's conserved QB/receiving simulator.
Role = trailing prior observed target rank, not official depth or coverage assignment.
No future outcomes enter role construction. All arms refit on same historical data.
"""
import argparse
import copy
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from research.stitch_qb import qb_engine as Q
from scripts.backtest_stitch_qb import build

DEF={"def","defpos","defrole"}
ROLE_COMPONENTS={"target","catch","ypc","ptd"}

def role_snapshots(games):
    hist=defaultdict(list)
    for (y,w),week in Q.by_week(games):
        for g in week:
            p=g.pre
            # All ranks assigned before any game of this week is observed.
            ranked=defaultdict(list)
            for player,pos in p.active.items():
                prior=[(t,v) for t,v in hist[y,p.team,player] if t<w and t>=w-3]
                score=sum(v for _,v in prior)
                ranked[pos].append((player,score))
            p.depth_roles={}
            for pos,players in ranked.items():
                for i,(player,_) in enumerate(sorted(players,key=lambda a:(-a[1],a[0])),1):
                    p.depth_roles[player]=pos+str(min(i,4))
        for g in week:
            p=g.pre
            targets=defaultdict(int)
            for l in g.qbs.values():
                for player,v in l.targets.items():targets[player]+=v[0]
            for player in p.active:
                hist[y,p.team,player].append((w,targets[player]))
            for player in targets:
                if player not in p.active:hist[y,p.team,player].append((w,targets[player]))
    return games

class DefenseEngine(Q.QBEngine):
    def __init__(self,mode="basic"):
        self.mode=mode
        super().__init__()
        for k,(kind,slots) in Q.SPECS.items():
            if mode=="none":
                slots=tuple(s for s in slots if s not in DEF)
            elif mode=="role" and k in ROLE_COMPONENTS:
                # Role replaces broad position effect, rather than double counting it.
                slots=tuple(s for s in slots if s!="defpos")+("defrole",)
            self.rates[k]=Q.Rate(kind,slots)
    def _ctx(self,pre,qb,role,recv=None,pos=None):
        c=super()._ctx(pre,qb,role,recv,pos)
        c["defrole"]=(pre.opp,getattr(pre,"depth_roles",{}).get(recv,pos or "OTHER"))
        return c
    def fit(self,games):
        # Base fit calls self.__init__() without arguments; retain the ablation mode.
        mode=self.mode
        self.__init__(mode)
        data=defaultdict(list)
        for t,wk in Q.by_week(games):
            rows=defaultdict(list)
            for g in wk:
                for k,v in self._rows(g).items():rows[k]+=v
            for k,v in rows.items():data[k].append((t,v))
            self._note_starters(wk)
        for k,r in self.rates.items():
            r.fit(data[k])
            # Rate.fit estimates common QB day variance only if defpos is present.
            # Preserve that identical estimator for every arm using residuals from its fit.
            if k in {"catch","ypc","ptd"} and "defpos" not in r.slots:
                weeks=data[k]
                n=np.array([z[1] for _,rows in weeks for z in rows],float)
                a=np.array([z[2] for _,rows in weeks for z in rows],float)
                if not len(n):continue
                pred=r._run(weeks);m=n*pred;res=a-m
                grp=defaultdict(list)
                for i,key in enumerate((t,c["team"],c["qb"]) for t,rows in weeks for c,_,_ in rows):grp[key].append(i)
                num=sum(res[ix].sum()**2-(res[ix]**2).sum() for ix in grp.values())
                den=sum(m[ix].sum()**2-(m[ix]**2).sum() for ix in grp.values())
                r.shared=float(max(num/den,0)) if den>0 else 0.
                own=np.maximum(res**2-r.shared*m**2,0)
                if r.kind=="binom":
                    p=np.clip(pred,1e-4,.999)
                    r.disp=float(np.clip((own/(n*p*(1-p))-1).sum()/max((n-1).sum(),1),1e-6,.5))
                else:r.disp=float(max(np.mean(own/n),1e-6))
        return self

def evaluate(games,year,n=1000):
    train=[g for g in games if g.pre.season<year]
    modes=("none","basic","role")
    engines={m:DefenseEngine(m).fit(train) for m in modes}
    hp={m:{k:{s:[str(v) if math.isinf(v) else v for v in values] for s,values in r.hp.items()} for k,r in e.rates.items()} for m,e in engines.items()}
    out=[]
    for t,wk in Q.by_week([g for g in games if g.pre.season==year]):
        for i,g in enumerate(wk):
            p=g.pre;seed=[*t,i]
            sims={m:e.simulate(p,n,seed) for m,e in engines.items()}
            # Score the proxy starter only if observed. Receiver zero outcomes
            # include unresolved participation under the same proxy in every arm.
            def score(who,role,stat,actual,arr):
                row=dict(season=year,week=t[1],team=p.team,opp=p.opp,player=who,role=role,stat=stat,actual=float(actual))
                for m,x in arr.items():
                    row[m]=Q.crps(x,actual);row[m+"_mean"]=float(x.mean())
                    lo,hi=np.quantile(x,[.1,.9]);row[m+"_cover"]=bool(lo<=actual<=hi)
                out.append(row)
            line=g.qbs.get(p.starter)
            if line:
                for k,v in line.stats().items():score(p.starter,"QB",k,v,{m:s["qbs"][p.starter][k] for m,s in sims.items()})
            for player in p.active:
                v=np.sum([l.targets.get(player,(0,)*4) for l in g.qbs.values()],axis=0)
                for k,y in zip(Q.REC_STATS,v):score(player,p.depth_roles[player],k,y,{m:s["receivers"][player][k] for m,s in sims.items()})
        for e in engines.values():e.observe(wk)
    return pd.DataFrame(out),hp

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--test-season",type=int,required=True);y=ap.parse_args().test_season
    games,audit,coverage=build(list(range(2021,y+1)))
    # Basic passing label consistency gate from prior diagnostic.
    for k in ("attempts","completions","pass_yards","pass_tds","ints"):
        for season,g in audit.groupby("season"):
            if (g["pbp_"+k]-g["weekly_"+k]).abs().sum()/max(g["weekly_"+k].abs().sum(),1)>.01:raise ValueError("Label gate: "+k)
    games=role_snapshots(games)
    df,hp=evaluate(games,y)
    out=Path("defense_diagnostic");out.mkdir(exist_ok=True)
    df.to_csv(out/"forecasts.csv",index=False);coverage.to_csv(out/"coverage.csv",index=False)
    report={"season":y,"scope":"Research-only; prior-three-week roster and target rank proxy, no confirmed depth or injury data. Same evaluation rows across arms. Receivers may be absent; not a coverage chart. No RB rushing defense or DST scoring yet.","groups":{},"hyperparameters":hp}
    for (role,stat),g in df.groupby(["role","stat"]):
        rows=g.to_dict("records")
        report["groups"][role+"/"+stat]={"n":len(g),"basic_vs_none":Q.compare(rows,"none","basic"),"role_vs_basic":Q.compare(rows,"basic","role"),"role_vs_none":Q.compare(rows,"none","role"),"mae":{m:float((g[m+"_mean"]-g.actual).abs().mean()) for m in ("none","basic","role")}}
    for stat,g in df.groupby("stat"):
        rows=g.to_dict("records")
        report["groups"]["ALL/"+stat]={"n":len(g),"basic_vs_none":Q.compare(rows,"none","basic"),"role_vs_basic":Q.compare(rows,"basic","role"),"role_vs_none":Q.compare(rows,"none","role")}
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print("DEFENSE_REPORT",json.dumps({k:v for k,v in report.items() if k!="hyperparameters"}),flush=True)
if __name__=="__main__":main()
