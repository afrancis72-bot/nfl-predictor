"""Review-only Sunday Week 13 draft on the unified development branch.
Uses the user-provided salary slate, dated public football data and the
existing one-click pipeline. No approval, submission, or release certification.
"""
from pathlib import Path
import csv,io,json,hashlib
from datetime import datetime,timezone
from collections import Counter
import numpy as np
import pandas as pd
from ai2_nfl_oneclick import build_oneclick_portfolio,_slate_week
from ai2_nfl_lineup import check_classic_lineup
from ai2_nfl_review import named_csv,named_excel
SLATE=Path("tests/fixtures/2026_week13_user_dk_slate.csv")
OUT=Path("report")
def main():
    raw=SLATE.read_bytes(); saved=(SLATE.name,raw,datetime.now(timezone.utc).isoformat())
    rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    assert len(rows)==575 and len(set(z["ID"] for z in rows))==575
    assert _slate_week(saved)==(2026,13)
    ids={z["ID"] for z in rows}
    print("SLATE",len(rows),len(set(z["Game Info"] for z in rows)),hashlib.sha256(raw).hexdigest(),flush=True)
    result=build_oneclick_portfolio(saved,seed=42,count=15,draft_manual_review=True,draft_role_defense_strength=.5)
    OUT.mkdir(exist_ok=True)
    for k in ("player_prop_forecasts","qb_selection_audit","role_projection_anomalies","lineup_role_warnings","pregame_report","audit","claude_mip_candidate_report","input_lineage","qb_selection_diagnostics","player_simulation_audit","paired_matchup_projections","injury_context_report","role_trends","opponent_role_defense_report","summary"):
        val=result.get(k)
        if isinstance(val,pd.DataFrame):val=val.to_dict("records")
        (OUT/(k+".json")).write_text(json.dumps(val,default=lambda x:x.item() if isinstance(x,np.generic) else str(x),indent=2))
    prop=result["player_prop_forecasts"]
    pd.DataFrame(prop).to_csv(OUT/"player_prop_forecasts.csv",index=False)
    ranked=result["ranked"];assert len(ranked)==15
    exposure=Counter(); qb=Counter(); roster=[]
    for i,l in enumerate(ranked,1):
        ps=l["candidate"]["players"]
        assert not check_classic_lineup(ps,salary_floor=49600)
        assert len(ps)==9 and all(str(p["ID"]) in ids for p in ps)
        exposure.update(str(p["ID"]) for p in ps)
        q=next(p for p in ps if p["Position"]=="QB");qb[q["Name"]]+=1
        assert any(p["Position"] in ("WR","TE") and p["TeamAbbrev"]==q["TeamAbbrev"] for p in ps)
        roster.append({"lineup":i,"salary":sum(int(p["Salary"]) for p in ps),"players":[{"name":p["Name"],"position":p["Position"],"team":p["TeamAbbrev"],"salary":p["Salary"]} for p in ps]})
    assert max(exposure.values())<=4
    (OUT/"draft_named.csv").write_bytes(named_csv(ranked))
    (OUT/"draft_named.xlsx").write_bytes(named_excel(ranked))
    (OUT/"draft_REVIEW_ONLY.csv").write_text(result["csv"])
    (OUT/"rosters.json").write_text(json.dumps(roster,default=str,indent=2))
    print("DRAFT",json.dumps({"lineups":len(ranked),"max_exposure":max(exposure.values()),"qbs":qb,"official_status_incomplete":result.get("official_injury_status_coverage_incomplete"),"model_version":result.get("statistical_engine_version")},default=str),flush=True)
    print("QB_AUDIT",json.dumps(result.get("qb_selection_audit"),default=str),flush=True)
    print("ROSTERS",json.dumps(roster,default=str),flush=True)
if __name__=="__main__":main()
