"""Second-stage research data corrections, no engine edits.
Input is the hash-verified corrected data artifact from run 48113195323.
The 90-minute snapshot and completed-game answer key remain separate.
"""
from pathlib import Path
import hashlib, shutil
import pregame_data as P
import qb_starter as S

LATE = [
 ("2021_04_CAR_DAL","DAL","00-0035418","Brandon Knight","https://www.dallascowboys.com/news/updates-october-2021"),
 ("2021_14_NO_NYJ","NYJ","00-0035187","Austin Walter","https://www.newyorkjets.com/news/jets-saints-game-inactives-week-14-2021"),
 ("2024_02_CLE_JAX","JAX","00-0033881","Evan Engram","https://www.jaguars.com/news/jaguars-in-and-out-2024-week-2-update-evan-engram-ruled-out"),
 ("2024_12_TEN_HOU","TEN","00-0035632","Amani Hooker","https://www.tennesseetitans.com/news/game-inactives-week-12-titans-at-texans"),
]
LABELS = [
 ("2022_14_LV_LA","LA","00-0034855","00-0034899","https://www.nflgsis.com/2022/REG/14/59033/Gamebook.pdf"),
 ("2024_18_BUF_NE","BUF","00-0033869","00-0034857","https://www.nflgsis.com/2024/REG/18/59774/Gamebook.pdf"),
]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    src=Path("corrected_replay_out");raw=Path("starter_replay_inputs")
    dst=Path("final_research_out");data=Path("final_research_data")
    dst.mkdir(exist_ok=True);data.mkdir(exist_ok=True)
    assert sha(src/"pregame_active.csv")=="82483c5d2774de326d81a99e7a151fe2e5c723ae0843af8eb584aa7c2135778e"
    assert sha(src/"completed_starter_labels.csv")=="d320c302369e7ae25d9deb0a8e5cd41875ff7b9539e48b92737e3f505216dd08"
    for p in src.glob("*.csv"):shutil.copy2(p,dst/p.name)
    for p in raw.iterdir():
        if p.name!="starter_labels.csv" and not (data/p.name).exists():(data/p.name).symlink_to(p.resolve())
    rows=list(P.read(src/"pregame_active.csv"))
    by={(r["game_id"],r["team"],r["gsis_id"]):r for r in rows}
    changes=[]
    for gid,team,q,name,url in LATE:
        x=by[gid,team,q];assert x["status"]=="INA"
        x["status"]="ACT"
        changes.append(dict(game_id=gid,team=team,gsis_id=q,player=name,before="INA",after="ACT",cutoff="T-90",source=url))
    P.write(dst/"pregame_active.csv",list(rows[0]),rows)
    P.write(dst/"late_cutoff_changes.csv",list(changes[0]),changes)
    # Pregame rule rebuilt without actual labels; these four non-QBs should not affect it.
    games=P.load_games(raw)
    depth=list(P.read(dst/"pregame_depth.csv"));inj=list(P.read(dst/"pregame_injuries.csv"))
    for r in depth:r["rank"]=int(r["rank"])
    st=P.build_starters(games,depth,rows,inj)
    P.write(dst/"pregame_starters.csv",list(st[0]),st)
    assert sha(dst/"pregame_starters.csv")==sha(src/"pregame_starters.csv")
    # Completed answer key, never consulted by pregame starter rule.
    labs=list(P.read(src/"completed_starter_labels.csv"))
    lb={(r["game_id"],r["team"]):r for r in labs};ll=[]
    for gid,team,old,new,url in LABELS:
        x=lb[gid,team];assert x["qb_id"]==old;x["qb_id"]=new
        ll.append(dict(game_id=gid,team=team,before=old,after=new,source=url))
    assert not lb["2022_15_KC_HOU","HOU"]["qb_id"]
    assert not lb["2026_04_NYJ_CHI","CHI"]["qb_id"]
    assert lb["2025_18_NYJ_BUF","BUF"]["qb_id"]=="00-0034857"
    P.write(data/"starter_labels.csv",list(labs[0]),labs)
    P.write(dst/"completed_starter_labels.csv",list(labs[0]),labs)
    P.write(dst/"additional_label_changes.csv",list(ll[0]),ll)
    # Refit unchanged probability model; its only use in challenge is pregame fallback.
    pred,_=S.walk_forward(S.load(data,dst))
    P.write(dst/"starter_probs.csv",["season","week","game_id","team","qb_id","prob","rule_pick","rule_confidence"],
        [dict(season=r["season"],week=r["week"][1],game_id=r["game_id"],team=r["team"],qb_id=q,prob=round(v,5),rule_pick=int(q in r["rule"]),rule_confidence=r["conf"]) for r in pred for q,v in r["blend"].items()])
    print("FINAL_DATA_PATCH",len(changes),len(ll),"unchanged_rule_hash",sha(dst/"pregame_starters.csv"),"active_hash",sha(dst/"pregame_active.csv"),"label_hash",sha(dst/"completed_starter_labels.csv"),flush=True)
if __name__=="__main__":main()
