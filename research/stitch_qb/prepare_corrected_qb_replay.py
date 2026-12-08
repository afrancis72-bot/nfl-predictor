"""Prepare corrected starter replay sources; exact supplied probability model unchanged.
No weather or betting context is used by the QB-only model.
"""
from pathlib import Path
import hashlib,runpy
import pregame_data as P
import qb_starter as S
from apply_verified_corrections import main as apply

runpy.run_path("stage_starter_replay_inputs.py")
data=Path("starter_replay_inputs"); orig=Path("original_replay_out");orig.mkdir(exist_ok=True)
for y in P.SEASONS:
    for tag,base in (("depth_charts","depth_charts"),("injuries","injuries")):
        name=f"{base}_{y}.csv"
        P.fetch(f"{P.NFLVERSE}/{tag}/{name}",data/name,tries=2)
games=P.load_games(data)
inj,_=P.build_injuries(data,games)
act,espn=P.build_active(data,games);dep=P.build_depth(data,games,espn)
T=dict(injuries=inj,active=act,depth=dep,starters=P.build_starters(games,dep,act,inj),weather=[])
P.validate(games,T)
for k in ("injuries","active","depth","starters"):
    P.write(orig/f"pregame_{k}.csv",list(T[k][0]),T[k])
S.labels(data)
out=Path("corrected_replay_out");dst=Path("corrected_replay_data")
apply(orig,data,out,dst)
preds,_=S.walk_forward(S.load(dst,out))
done=[r for r in preds if r["start"]]
S.summary(done,"corrected")
P.write(out/"starter_probs.csv",
 ["season","week","game_id","team","qb_id","prob","rule_pick","rule_confidence"],
 [dict(season=r["season"],week=r["week"][1],game_id=r["game_id"],team=r["team"],qb_id=q,
 prob=round(v,5),rule_pick=int(q in r["rule"]),rule_confidence=r["conf"])
 for r in preds for q,v in r["blend"].items()])
assert len(done)==2662
print("CORRECTED_PROBABILITY_HASH",hashlib.sha256((out/"starter_probs.csv").read_bytes()).hexdigest(),flush=True)
# Archive completed-game labels separately. No symlinked raw input duplication.
import shutil
shutil.copy2(dst/"starter_labels.csv",out/"completed_starter_labels.csv")
shutil.copy2(dst/"completed_label_changes.csv",out/"completed_label_changes.csv")
print("REPLAY_INPUTS_READY",flush=True)
