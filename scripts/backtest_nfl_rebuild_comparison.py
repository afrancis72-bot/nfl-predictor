"""Fixed retrospective research comparison, never a frozen live prediction."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from props_data import fetch_weekly
from ai2_nfl_snap_roles import fetch_snap_counts
from scripts.backtest_nfl_player_dk_means import GAMES_SOURCE,evaluate

KEYS=["season","week","game","team","player","position"]
MODES={
 "legacy_proxy":dict(role_defense_strength=.25),
 "rebuilt_neutral":dict(rebuild=True),
 "rebuilt_market":dict(rebuild=True,market_weight=.75,historical_spreads=True),
 "rebuilt_market_defense":dict(rebuild=True,market_weight=.75,historical_spreads=True,role_defense_strength=1.)
}
def metrics(g,col):
    y=g.actual_partial_dk.to_numpy(float)
    p=g[col].to_numpy(float)
    e=p-y
    d=np.abs(p)
    valid=d>1e-9
    rel=np.abs(e[valid])/d[valid]
    return dict(n=len(g),mae=round(float(np.abs(e).mean()),3),
        rmse=round(float(np.sqrt(np.mean(e**2))),3),bias=round(float(e.mean()),3),
        weighted_pct_error=round(float(100*np.abs(e).sum()/d.sum()),2) if d.sum()>0 else None,
        median_pct_error=round(float(100*np.median(rel)),2) if valid.any() else None,
        within_3=round(float(100*np.mean(np.abs(e)<=3)),2),
        within_5=round(float(100*np.mean(np.abs(e)<=5)),2),
        within_25pct=round(float(100*np.mean(rel<=.25)),2) if valid.any() else None,
        within_50pct=round(float(100*np.mean(rel<=.50)),2) if valid.any() else None,
        p90_exceedance=round(float(100*np.mean(y>g[col+"_p90"])),2) if col+"_p90" in g else None)

def main():
    history=fetch_weekly([2025,2026])
    schedules=pd.read_csv(GAMES_SOURCE)
    snaps=fetch_snap_counts([2026])
    weeks=[10,11,12,13]
    combined=None
    coverage={}
    for label,opts in MODES.items():
        cov=[]
        rows,errors=evaluate(history,schedules,snaps,2026,weeks,
            n_sims=240,games_per_week=3,other_yard_strength=.7,
            draft_personnel=True,coverage_rows=cov,**opts)
        coverage[label]=dict(matched_rows=len(rows),games=cov,errors=errors)
        print("COVERAGE",label,len(rows),len(cov),errors[:8],flush=True)
        if rows.empty: raise ValueError("No matched player-games for "+label)
        cols=KEYS+["actual_partial_dk","simulated_mean_dk","simulated_p90_dk"]
        if combined is None: cols+=["history_mean_partial_dk"]
        rows=rows[cols].rename(columns={"simulated_mean_dk":label,"simulated_p90_dk":label+"_p90"})
        if combined is None: combined=rows
        else:
            combined=combined.merge(rows,on=KEYS,validate="one_to_one",suffixes=("","_check"))
            if not np.allclose(combined.actual_partial_dk,combined.actual_partial_dk_check):
                raise ValueError("Actual score disagreement")
            combined=combined.drop(columns="actual_partial_dk_check")
    if combined.empty: raise ValueError("No common observations")
    fields=["history_mean_partial_dk",*MODES]
    def group_metrics(g): return {f:metrics(g,f) for f in fields}
    # Same fixed sample for every comparison, including projection tiers.
    core=combined[combined.legacy_proxy>=10]
    report=dict(weeks=weeks,worlds_per_game=240,games_per_week=3,
        matched_common=len(combined),common_games=len(combined[["week","game"]].drop_duplicates()),
        overall=group_metrics(combined),
        by_position={str(p):group_metrics(g) for p,g in combined.groupby("position")},
        by_week={str(w):group_metrics(g) for w,g in combined.groupby("week")},
        core_legacy_mean_10plus=group_metrics(core) if len(core) else {},
        coverage=coverage,
        limitations=["Legacy proxy uses current code in legacy rate mode, not original frozen app or exact old commit.",
        "Reconstructed prior-week player pool, not original DK salaries or official historical injury snapshots; matched box-score offense only, no DST.",
        "Three Sunday games per week sorted by game ID. Closing lines are retrospective pregame market proxies, not original early-week snapshots.",
        "Partial DK actual scoring; draft personnel enabled, no frozen redzone input. Not prospective or contest validation."])
    dest=Path("nfl_rebuild_replay");dest.mkdir(exist_ok=True)
    combined.to_csv(dest/"player_comparison.csv",index=False)
    (dest/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={k:v for k,v in report.items() if k!="coverage"}
    print("REBUILD_REPORT_BEGIN",flush=True)
    print(json.dumps(compact,allow_nan=False),flush=True)
    print("REBUILD_REPORT_END",flush=True)
    for label,v in coverage.items():
        print("COVERAGE_SUMMARY",label,json.dumps(dict(projected=sum(g["projected"] for g in v["games"]),actual_offense=sum(g["actual_offense"] for g in v["games"]),matched=v["matched_rows"],games=len(v["games"]),market_games=sum(g["market_available"] for g in v["games"]),role_adjustments=sum(g["role_adjusted_players"] for g in v["games"]),errors=v["errors"])),flush=True)

if __name__=="__main__": main()
