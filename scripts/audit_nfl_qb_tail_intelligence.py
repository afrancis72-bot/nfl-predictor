"""Paired QB-tail candidate experiment; pregame freeze before contest access.
No retrospective injury overrides, no changes to projections or roster rules.
"""
import argparse,json,re,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scripts import backtest_nfl_contest_replay as r
from ai2_nfl_claude_candidates import supplemental_candidates
from ai2_nfl_role_evidence import player_opportunity_evidence

def build(week,out):
    r.WEEK=week
    raw,digest=r.fetch(r.SALARY_SOURCES[week]); salary,date=r.parse_salary(raw,r.YEAR,week)
    hist,schedule,snaps,manifest=r.load_sources(r.YEAR)
    history=r.included_history(hist,r.YEAR,week)
    snaps=snaps[(snaps.season<r.YEAR)|((snaps.season==r.YEAR)&(snaps.week<week))].copy()
    known={r.game(f"{z.away_team}@{z.home_team}") for z in schedule[(schedule.season==r.YEAR)&(schedule.week==week)].itertuples()}
    if not set(salary.game).issubset(known): raise ValueError("Unexpected slate")
    rates=r.make_rates(history,r.YEAR,week)
    env=r.predict_team_environment(history,r.YEAR,week)
    snap=r.predict_snap_roles(history,snaps,r.YEAR,week,team_environment=env)
    pool,outs,coverage=r.pregame_pool(salary,rates)
    ids=pool.ID.astype(str).tolist()
    p,x,_=r.simulate_stat_driven_dfs(pool,rates,n_sims=r.WORLDS,seed=r.SEED,allow_role_proxies=False,
        out_players=outs,injury_presence={},team_environment=env,snap_profiles=snap)
    order={str(k):i for i,k in enumerate(p.ID)}
    if set(order)!=set(ids): raise ValueError("Player universe changed")
    x=x[:,[order[k] for k in ids]]
    # Separate model-selection worlds from evaluation worlds.
    train=x[:1400]; test=x[1400:]
    prepared=pool.assign(proj=train.mean(0)).to_dict("records")
    base=r.build_classic_candidates(prepared,count=600,attempts=40000,seed=r.SEED,
        salary_floor=49600,salary_cap=50000,max_exposure=.60,min_wr_salary=4000,min_rb_salary=4500,require_opportunity=True)
    base=[c for c in base if r.stack(c) and not r.check_classic_lineup(c["players"],salary_floor=49600)]
    expanded,tail=supplemental_candidates(prepared,base,pool,train,seed=r.SEED,min_wr_salary=4000,min_rb_salary=4500)
    old=[c for c in expanded if c.get("candidate_origin")!="QB_TAIL_MIP"]
    groups={"original":old,"qb_tail":expanded}
    portfolios={};candidates={}; qb_counts={}
    for name,group in groups.items():
        portfolios[name]=r.select(group,ids,train)
        candidates[name]=[list(r.signature(c)) for c in group]
        qb_counts[name]=dict(Counter(str(z["ID"]) for c in group for z in c["players"] if z["Position"]=="QB"))
        for l in portfolios[name]:
            score=test[:,[ids.index(k) for k in l["ids"]]].sum(1)
            l["holdout_mean"]=float(score.mean());l["holdout_p90"]=float(np.quantile(score,.9))
    ledger={}
    for z in salary.to_dict("records"):
        k=str(z["ID"]); ledger[k]={"name":str(z["Name"]),"position":str(z["position"]),"team":str(z["team"]),"game":str(z["game"]),"salary":int(z["salary"]),"status":str(z.get("Status","")),"in_pool":False}
    for j,z in enumerate(prepared):
        k=str(z["ID"]); ok,reason=player_opportunity_evidence(z)
        ledger[k].update(in_pool=True,selectable=bool(ok and (z["Position"]!="WR" or z["Salary"]>=4000) and (z["Position"]!="RB" or z["Salary"]>=4500)),role_reason=reason,
            mean=float(train[:,j].mean()),p90=float(np.quantile(train[:,j],.9)),p99=float(np.quantile(train[:,j],.99)),
            history=float(z["history_projection"]))
    report={"week":week,"salary_sha256":digest,"coverage":coverage,"source_manifest":manifest,
            "ledger":ledger,"candidates":candidates,"portfolios":portfolios,"qb_candidates":qb_counts,"tail":tail}
    out.mkdir(parents=True,exist_ok=True);(out/"frozen.json").write_text(json.dumps(report,allow_nan=False))
    print("FROZEN",week,len(old),len(expanded),tail,flush=True)

def grade(week,frozen,out):
    f=json.loads(frozen.read_text())
    if f["week"]!=week: raise ValueError("Wrong frozen week")
    c,digest=r.fetch(r.CONTEST_SOURCES[week]); points=r.contest_points(c)
    entries=c.dropna(subset=["Rank","EntryId","Points","Lineup"]).copy()
    if entries.EntryId.duplicated().any(): raise ValueError("Duplicate entries")
    field=np.round(pd.to_numeric(entries.Points,errors="raise").to_numpy(float),2)
    ledger=f["ledger"]
    def score(ids):
        vals=[points.get((r.norm(ledger[k]["name"]),ledger[k]["position"])) for k in ids]
        return None if any(v is None for v in vals) else round(float(sum(vals)),2)
    def rank(s): return 1+int((field>s).sum())
    summary={}
    for arm,ls in f["portfolios"].items():
        scores=[score(l["ids"]) for l in ls]; valid=[s for s in scores if s is not None]
        cs=[score(ids) for ids in f["candidates"][arm]]; good=[s for s in cs if s is not None]
        summary[arm]={"graded":len(valid),"scores":scores,"mean":float(np.mean(valid)) if valid else None,
          "best":max(valid) if valid else None,"best_rank":rank(max(valid)) if valid else None,
          "above_median":int(sum(s>np.median(field) for s in valid)),
          "top_1pct":int(sum(rank(s)<=len(field)*.01 for s in valid)),
          "candidates":len(cs),"graded_candidates":len(good),"best_candidate":max(good) if good else None}
    lookup={}
    for k,z in ledger.items(): lookup.setdefault(r.norm(z["name"]),[]).append(k)
    top=[];unknown=[]
    for row in entries.sort_values("Rank",key=lambda z:pd.to_numeric(z)).head(100).itertuples():
        parts=re.findall(r"(?:^|\s)(DST|FLEX|QB|RB|WR|TE)\s+(.+?)(?=\s+(?:DST|FLEX|QB|RB|WR|TE)\s+|$)",str(row.Lineup).strip())
        ids=[]
        for slot,name in parts:
            keys=[k for k in lookup.get(r.norm(name),[]) if ledger[k]["position"] in (("RB","WR","TE") if slot=="FLEX" else (slot,))]
            if len(keys)!=1: unknown.append({"name":name,"rank":int(row.Rank)});continue
            ids.append(keys[0])
        if len(set(ids))!=9: continue
        truth=set(ids)
        detail=[]
        for k in ids:
            z=ledger[k]
            detail.append(dict(z,actual=points.get((r.norm(z["name"]),z["position"])),
                candidate_appearances={a:sum(k in sig for sig in ss) for a,ss in f["candidates"].items()},
                final_appearances={a:sum(k in l["ids"] for l in ls) for a,ls in f["portfolios"].items()}))
        top.append({"rank":int(row.Rank),"score":float(row.Points),"in_pool":sum(ledger[k]["in_pool"] for k in ids),
          "selectable":sum(bool(ledger[k].get("selectable")) for k in ids),
          "candidate_overlap":{a:max(len(truth.intersection(s)) for s in ss) for a,ss in f["candidates"].items()},
          "final_overlap":{a:max(len(truth.intersection(l["ids"])) for l in ls) for a,ls in f["portfolios"].items()},
          "players":detail})
    report={"week":week,"contest_sha256":digest,"frozen_sha256":hashlib.sha256(frozen.read_bytes()).hexdigest(),
      "entries":len(field),"median":float(np.median(field)),"winner":float(field.max()),"summary":summary,
      "coverage":f["coverage"],"tail_audit":f["tail"],"top100_parsed":len(top),"unmatched":unknown,"top100":top}
    out.mkdir(parents=True,exist_ok=True);(out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False,default=lambda v:v.item()))
    print(json.dumps({k:v for k,v in report.items() if k!="top100"},indent=2,allow_nan=False,default=lambda v:v.item()))
    if top: print("WINNER TRACE",json.dumps(top[0],allow_nan=False,default=lambda v:v.item()))

def main():
    p=argparse.ArgumentParser();p.add_argument("--week",type=int,choices=(3,4),required=True);p.add_argument("--build",action="store_true");p.add_argument("--frozen");p.add_argument("--out",required=True);a=p.parse_args()
    if a.build==bool(a.frozen): p.error("Choose build or grade")
    if a.build: build(a.week,Path(a.out))
    else: grade(a.week,Path(a.frozen),Path(a.out))
if __name__=="__main__": main()
