"""Showdown draft workspace in the unified app only."""
import hashlib
import pandas as pd
import streamlit as st
from ai2_nfl_showdown import parse_showdown, build_showdown, showdown_role_options, QUESTIONABLE, SLOTS

def render_showdown():
    st.subheader("NFL Showdown · single-game draft")
    st.caption("Same NFL stat-driven simulation as Classic, with separate Showdown lineup rules. Research draft only; validate current injuries and roles before entry.")
    upload=st.file_uploader("DraftKings Showdown salary CSV (CPT and FLEX)",type=["csv"],key="showdown_salary")
    if upload is None:
        st.info("Upload the native single-game salary file. Classic and PGA uploads are untouched.")
        return
    payload=upload.getvalue()
    try:
        s,teams=parse_showdown(payload)
    except ValueError as exc:
        st.error(str(exc));return
    digest=hashlib.sha256(payload).hexdigest()
    st.caption(str(s["Game Info"].iloc[0]))
    allow_qb=st.checkbox("Allow questionable expected starting QBs (conditional draft)",value=False,key="sd_allow_qb_"+digest)
    if allow_qb:
        st.warning("Use only for QBs expected to start. Projections assume they play; confirm official availability and starting roles before entry.")
    f=showdown_role_options(s.loc[s["Roster Position"].eq("FLEX")],allow_questionable_qb=allow_qb)
    questionable=set(f.loc[f.Status.isin(QUESTIONABLE),"Name"])
    starters=[];kickers=[]
    for team in teams:
        cols=st.columns(2)
        for col,pos,selected in [(cols[0],"QB",starters),(cols[1],"K",kickers)]:
            names=f.loc[f.TeamAbbrev.eq(team)&f.Position.eq(pos),"Name"].tolist()
            role="expected starting QB" if pos=="QB" and allow_qb else f"confirmed starting {pos}"
            selected.append(col.selectbox(f"{team} {role}",["Select after checking status"]+names,
                format_func=lambda n: n+" (Q – conditional)" if n in questionable else n,
                key=f"sd_{digest}_{team}_{pos}_{allow_qb}"))
    count=st.number_input("Lineups",min_value=1,max_value=10,value=4,step=1,key="sd_count")
    exposure=st.selectbox("Maximum player exposure", [.5,.75,1.],index=1,format_func=lambda v:f"{v:.0%}",key="sd_exp")
    st.caption(f"Effective limit: {int(count*exposure+1e-9)} appearances per player. Settings are never relaxed automatically.")
    floor=st.number_input("Minimum total salary",45000,50000,45000,100,key="sd_floor")
    seed=st.number_input("Simulation seed",0,2147483647,42,1,key="sd_seed")
    excludes=st.multiselect("Exclude from lineup selection only (not football simulation)",f.Name.tolist(),key="sd_excludes_"+digest)
    st.caption("One CPT (1.5× salary and points), five FLEX, both teams, distinct captains, no repeated six-player roster. Opposing QB/DST is allowed. Kicker FG distances and PAT misses not modeled. Role defense is experimental; weather adjustment is not implemented.")
    sig=(digest,tuple(starters),tuple(kickers),count,exposure,floor,seed,tuple(excludes),allow_qb)
    if st.button("Build Showdown draft",key="sd_build",disabled="Select after checking status" in starters+kickers):
        st.session_state.pop("sd_result",None)
        try:
            with st.spinner("Collecting pregame evidence and simulating shared game worlds..."):
                result=build_showdown((upload.name,payload),starters=starters,kickers=kickers,seed=int(seed),count=int(count),exposure=exposure,floor=int(floor),excludes=excludes,allow_questionable_qb=allow_qb)
            st.session_state["sd_result"]=(sig,result)
        except Exception as exc:
            st.error("Showdown draft blocked: "+str(exc))
    saved=st.session_state.get("sd_result")
    if saved is None or saved[0]!=sig: return
    result=saved[1]; lines=result["lineups"]
    if result.get("conditional_qbs"):
        st.warning("Conditional starter forecast: "+", ".join(result["conditional_qbs"])+". Confirm active and starting before use.")
    st.dataframe(lines,hide_index=True,use_container_width=True)
    st.caption("Mean/P90/P99 use held-out simulation worlds, not actual historical validation. Role-defense strength: "+str(result["role_defense_strength"]))
    used=pd.Series(lines[SLOTS].to_numpy().ravel()).value_counts()
    st.dataframe(pd.DataFrame({"Player":used.index,"Appearances":used.values,"Exposure %":100*used.values/len(lines)}),hide_index=True)
    st.dataframe(result["projections"],hide_index=True,use_container_width=True)
    for k in ["lineups","projections","pool_audit"]:
        st.download_button("Download "+k.replace("_"," "),result[k].to_csv(index=False),f"team_ai2_showdown_{k}.csv","text/csv",key="sd_dl_"+k)
    review_label="I reviewed the lineup, injuries, starting roles and salary restrictions"
    if result.get("conditional_qbs"):
        review_label+=" and verified that each conditional QB is active and starting"
    if st.checkbox(review_label,key="sd_review_"+hashlib.sha256(repr(sig).encode()).hexdigest()):
        ids=result["ids"][SLOTS].copy()
        ids.columns=["CPT"]+["FLEX"]*5
        st.download_button("Download reviewed DraftKings slot IDs",ids.to_csv(index=False),"team_ai2_showdown_dk.csv","text/csv",key="sd_ids")
