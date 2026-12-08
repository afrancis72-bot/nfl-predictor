"""Apply the 57 documented Stitch game-book roster changes to a separate copy.
Never reads an actual starter when creating pregame inputs. Label changes are
applied to a separate completed-game answer key. Source: DATA_VERIFICATION.md,
active_list_differences.csv (suspicious size only), starter_verification.csv.
Official URLs provided by Stitch; independent reopening remains incomplete.
Usage: python apply_verified_corrections.py ORIGINAL_OUT ORIGINAL_DATA CORRECTED_OUT CORRECTED_DATA
"""
import hashlib,sys,shutil
from pathlib import Path
from collections import Counter
import pregame_data as P

PATCH = """2021_01_GB_NO NO 00-0033929:R
2021_04_KC_PHI PHI 00-0036766:R
2021_06_ARI_CLE ARI 00-0030061:A,00-0027686:R,00-0036897:R
2021_12_SEA_WAS SEA 00-0034729:R,00-0036885:R
2022_01_SF_CHI CHI 00-0031258:R,00-0037101:R,00-0037104:R,00-0037217:R,00-0037219:R
2022_01_SF_CHI SF 00-0031297:R,00-0037523:R,00-0037528:R
2024_01_DEN_SEA DEN 00-0039574:R
2024_01_DEN_SEA SEA 00-0039166:R,00-0039303:R,00-0039307:R,00-0039308:R
2024_01_JAX_MIA JAX 00-0033064:R,00-0036674:R
2024_01_JAX_MIA MIA 00-0036471:R,00-0036558:R,00-0039482:R,00-0039804:R
2024_08_ARI_MIA MIA 00-0034177:R
2024_08_CHI_WAS CHI 00-0035099:R
2024_08_NYJ_NE NYJ 00-0033540:R
2025_01_NYG_WAS NYG 00-0031503:I,00-0039241:I,00-0037612:I,00-0036386:I,00-0040225:I,00-0040694:I
2025_01_NYG_WAS WAS 00-0026300:I,00-0038611:I,00-0040318:I,00-0040216:I,00-0034571:I,00-0032466:I,00-0039412:I
2025_02_TB_HOU HOU 00-0040211:I
2025_05_DEN_PHI DEN 00-0036879:I
2025_05_DEN_PHI PHI 00-0037077:I
2025_09_ARI_DAL DAL 00-0037109:R
2025_09_ATL_NE NE 00-0038476:I,00-0040310:A
2025_13_MIN_SEA SEA 00-0038752:I
2026_04_DET_CAR CAR 00-0040174:I
2026_05_IND_PIT IND 00-0040206:I
2026_05_IND_PIT PIT 00-0040203:I
2026_05_LV_NE NE 00-0041123:I
2026_05_MIN_NO NO 00-0037013:I
2026_05_NYG_WAS NYG 00-0038998:I
2026_11_CIN_WAS WAS 00-0041117:I
2026_12_NYG_IND IND 00-0036679:I"""
LABELS = [
 ("2022_15_KC_HOU","HOU","00-0032436",""),
 ("2026_04_NYJ_CHI","CHI","00-0038416",""),
 ("2025_18_NYJ_BUF","BUF","00-0033869","00-0034857"),
]
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main(src,data,out,dst):
    assert src.resolve()!=out.resolve() and data.resolve()!=dst.resolve()
    assert digest(src/"pregame_active.csv")=="a5fb4b200493ecc6725d751ff6a7b6c6a4be36dbf7a4a7c234bbb3cec5958c6b"
    assert digest(data/"starter_labels.csv")=="e4d5396884141a2511fc7b0c97077b40a4cf73439e5d99c76906304be1f5fff0"
    out.mkdir(parents=True,exist_ok=True);dst.mkdir(parents=True,exist_ok=True)
    for f in src.glob("*.csv"):
        if f.name not in ("starter_probs.csv",):shutil.copy2(f,out/f.name)
    for f in data.iterdir():
        if f.name!="starter_labels.csv" and not (dst/f.name).exists():(dst/f.name).symlink_to(f.resolve())
    schedules={g["game_id"]:g for g in P.read(data/"games.csv")}
    def url(gid):
        y,w=gid.split("_")[:2]
        return f"https://www.nflgsis.com/{y}/REG/{w}/{schedules[gid]['gsis']}/Gamebook.pdf"
    rows=list(P.read(src/"pregame_active.csv"))
    by={(r["game_id"],r["team"],r["gsis_id"]):dict(r) for r in rows}
    assert len(by)==len(rows)
    logs=[]
    for line in PATCH.splitlines():
        gid,team,ops=line.split();y,w=gid.split("_")[:2]
        for op in ops.split(","):
            q,action=op.split(":");k=gid,team,q
            old=by[k]["status"] if k in by else ""
            if action=="A":
                assert k not in by
                pos={"00-0030061":"TE","00-0040310":"DB"}[q]
                by[k]=dict(season=y,week=str(int(w)),game_id=gid,team=team,gsis_id=q,position=pos,status="INA",grade="B")
            else:
                assert k in by and old in ("ACT","INA"), (k,old)
                if action=="I":
                    assert old=="ACT", (k,old)
                    by[k]["status"]="INA"
                elif action=="R":del by[k]
                else:raise ValueError(op)
            logs.append(dict(game_id=gid,team=team,gsis_id=q,action=action,before=old,after=by[k]["status"] if k in by else "",official_source_url=url(gid),provenance="Stitch verified; independent reopening incomplete"))
    assert Counter(r["action"] for r in logs)=={"I":26,"R":29,"A":2}
    P.write(out/"pregame_active.csv",list(rows[0]),by.values())
    P.write(out/"active_changes.csv",list(logs[0]),logs)
    assert digest(out/"pregame_active.csv")=="82483c5d2774de326d81a99e7a151fe2e5c723ae0843af8eb584aa7c2135778e"
    # Rebuild deterministic picks solely from pregame facts.
    games=P.load_games(data);depth=list(P.read(out/"pregame_depth.csv"));inj=list(P.read(out/"pregame_injuries.csv"))
    for r in depth:r["rank"]=int(r["rank"])
    st=P.build_starters(games,depth,list(by.values()),inj)
    P.write(out/"pregame_starters.csv",list(st[0]),st)
    assert digest(out/"pregame_starters.csv")=="7f9993c0dca41e2b99356bf9006a5a0b57d93cf9db1271d4d933dbad35f05515"
    # Only after pregame construction: completed-game answer-key corrections.
    lab=list(P.read(data/"starter_labels.csv"));lb={(r["game_id"],r["team"]):r for r in lab};ll=[]
    for gid,team,old,new in LABELS:
        x=lb[gid,team];assert x["qb_id"]==old
        x["qb_id"]=new;ll.append(dict(game_id=gid,team=team,before=old,after=new,official_source_url=url(gid)))
    P.write(dst/"starter_labels.csv",list(lab[0]),lab)
    P.write(dst/"completed_label_changes.csv",list(ll[0]),ll)
    assert digest(dst/"starter_labels.csv")=="d320c302369e7ae25d9deb0a8e5cd41875ff7b9539e48b92737e3f505216dd08"
    print("VERIFIED_PATCH_HASHES",len(logs),len(ll),len(by))
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
