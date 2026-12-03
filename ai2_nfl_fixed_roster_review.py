"""Fixed-roster NFL scenario review; no optimizer, no approval writes.
The exact same joint worlds are used for every roster and every construction.
"""
import csv
import io
import re
from collections import defaultdict
import numpy as np
from ai2_nfl_lineup import check_classic_lineup
from ai2_nfl_qb_audit import qb_and_partners
from ai2_nfl_role_evidence import player_opportunity_evidence

SLOTS=("QB","RB1","RB2","WR1","WR2","WR3","TE","FLEX","DST")
def _player_id(value):
    v=str(value or "").strip()
    m=re.fullmatch(r"\d+",v) or re.search(r"\((\d+)\)\s*$",v)
    if not m:
        raise ValueError("Every roster slot must contain an exact DK player ID or Name (ID)")
    return m.group(1) if m.lastindex else m.group(0)

def _stats(matrix,columns,prefix):
    total=matrix[:,columns].sum(axis=1)
    p10,p50,p90,p99=np.quantile(total,[.1,.5,.9,.99])
    return {f"{prefix} {k}":round(float(v),2) for k,v in
            (("Mean",total.mean()),("P10",p10),("Median",p50),
             ("P90",p90),("P99",p99),("SD",total.std()))}

def evaluate_fixed_files(files,worlds):
    ids=list(map(str,worlds["ids"]))
    if len(ids)!=len(set(ids)):raise ValueError("Duplicate simulation IDs")
    idx={v:i for i,v in enumerate(ids)}
    selection=np.asarray(worlds["selection"],dtype=float)
    holdout=np.asarray(worlds["holdout"],dtype=float)
    if selection.shape!=(7000,len(ids)) or holdout.shape!=(3000,len(ids)):
        raise ValueError("Expected disjoint 7000/3000 scenario matrices")
    if np.shares_memory(selection,holdout) or not np.isfinite(selection).all() or not np.isfinite(holdout).all():
        raise ValueError("Overlapping or invalid scenario matrices")
    players={str(p["ID"]):p for p in worlds["roster_rows"]}
    if len(players)!=len(worlds["roster_rows"]):raise ValueError("Duplicate roster IDs")
    output=[]
    for filename,raw in files:
        if len(raw)>2_000_000:raise ValueError("Review CSV exceeds 2 MB")
        reader=csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        if not reader.fieldnames or not set(SLOTS)<=set(reader.fieldnames) or len(reader.fieldnames)!=len(set(reader.fieldnames)):
            raise ValueError(f"{filename}: expected distinct QB,RB1,RB2,WR1,WR2,WR3,TE,FLEX,DST columns")
        for n,row in enumerate(reader,1):
            if n>200:raise ValueError("Maximum 200 fixed rosters per file")
            entry={"File":filename,"Construction":row.get("Construction") or "Prior review",
                   "Lineup":row.get("Lineup") or row.get("Review lineup") or str(n),
                   "Seed":worlds["seed"]}
            try:
                roster_ids=[_player_id(row.get(s)) for s in SLOTS]
                missing=[v for v in roster_ids if v not in idx or v not in players]
                if missing:raise ValueError("Absent from current model pool: "+", ".join(missing))
                roster=[players[v] for v in roster_ids]
                errors=check_classic_lineup(roster,salary_floor=49600)
                for s,p in zip(SLOTS,roster):
                    pos=str(p["Position"]).upper()
                    if (s=="FLEX" and pos not in {"RB","WR","TE"}) or (s!="FLEX" and pos!=s.rstrip("123")):
                        errors.append(f"Invalid slot {s}: {p.get('Name')}")
                if errors:raise ValueError("; ".join(errors))
                qb,partners=qb_and_partners(roster)
                warnings=[] if partners else ["No direct QB/WR-TE stack"]
                for p in roster:
                    ok,reason=player_opportunity_evidence(p)
                    if not ok:warnings.append(f"{p.get('Name')}: {reason}")
                    if p.get("pregame_role_gate")=="BLOCK":warnings.append(f"{p.get('Name')}: historical role BLOCK")
                entry.update({"Salary":sum(int(p["Salary"]) for p in roster),
                    "QB salary":sum(int(p["Salary"]) for p in roster if p["Position"]=="QB"),
                    "RB salary":sum(int(p["Salary"]) for p in roster if p["Position"]=="RB"),
                    "WR+TE salary":sum(int(p["Salary"]) for p in roster if p["Position"] in ("WR","TE")),
                    "DST salary":sum(int(p["Salary"]) for p in roster if p["Position"]=="DST"),
                    "QB":qb.get("Name","") if qb else "",
                    "Stack":", ".join(p["Name"] for p in partners),
                    "Status":"Scored — review flags" if warnings else "Scored",
                    "Flags":"; ".join(warnings)})
                columns=[idx[v] for v in roster_ids]
                entry.update(_stats(selection,columns,"Selection"))
                entry.update(_stats(holdout,columns,"Holdout"))
            except (ValueError,KeyError,TypeError) as exc:
                entry.update({"Status":"Not scored","Flags":str(exc)})
            output.append(entry)
    if not output:raise ValueError("No review rosters found")
    return output

def summarize_groups(rows):
    groups=defaultdict(list)
    for r in rows:groups[(r["File"],r["Construction"])].append(r)
    results=[]
    for (file,construction),group in groups.items():
        scored=[r for r in group if r["Status"].startswith("Scored")]
        result={"File":file,"Construction":construction,"Scored":len(scored),"Submitted":len(group),
                "Flagged":sum(r["Status"]=="Scored — review flags" for r in scored)}
        if scored:
            for key in ("Selection Mean","Selection P10","Selection Median","Selection P90","Selection P99",
                        "Holdout Mean","Holdout P10","Holdout Median","Holdout P90","Holdout P99"):
                result["Average "+key]=round(float(np.mean([r[key] for r in scored])),2)
        results.append(result)
    return results
