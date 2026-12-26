"""TEAM AI² Pro unified platform prototype.

Run: streamlit run unified_app.py
Persistent uploads use SQLite on a durable volume configured by AI2_DATA_DIR.
This prototype does not claim any of the sport engines are validated.
"""
import os
import base64
import html
import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path
import streamlit as st
from ai2_settings import load_setting, save_setting
from ai2_local_storage import open_store, save_file, load_file, list_history
from ai2_nfl_preflight import validate_pool
from ai2_nfl_inputs import inspect_saved_nfl_inputs
from ai2_nfl_eligibility import eligible_nfl_rows
from ai2_nfl_feasibility import find_classic_lineup
from ai2_nfl_candidate_builder import build_classic_candidates
from ai2_nfl_portfolio_store import slate_fingerprint, save_portfolio, load_latest_portfolio
from ai2_nfl_export import export_classic_candidates
from ai2_market_challenge import freeze_simulation, compare_frozen_to_props
from ai2_market_identity import parse_identity_csv
from ai2_market_provider import retrieve_market_props
from ai2_build_identity import deployed_build_identity
from ai2_nfl_correlation_guard import (correlation_audit_rows,
                                       opposing_dst_lineup_budget)
from ai2_nfl_portfolio_audit import portfolio_audit_csv

SPORTS = {
    "PGA": {"icon": "⛳", "description": "Classic · Showdown · 3-ball matchups"},
    "NFL": {"icon": "🏈", "description": "Classic · Showdown · Player props"},
    "NASCAR": {"icon": "🏁", "description": "Race simulations · DFS"},
    "NBA": {"icon": "🏀", "description": "DFS · Player props · Parlays"},
}
DATA_DIR = Path(os.environ.get("AI2_DATA_DIR", str(Path.home() / "TEAM_AI2_Pro_Data"))).expanduser()
DB = DATA_DIR / "slates.sqlite3"

def connect():
    return open_store(DATA_DIR)

def save_upload(sport, kind, file):
    save_file(DATA_DIR, sport, kind, file.name, file.getvalue())

def get_upload(sport, kind):
    return load_file(DATA_DIR, sport, kind)

st.set_page_config(page_title="TEAM AI² Pro", page_icon="🎯", layout="wide", initial_sidebar_state="collapsed")
_LIVE_BUILD = deployed_build_identity()
# Unified preview: suppress legacy multipage links without deleting their files.
# Legacy pages remain available in the repository for migration and audit.
st.markdown("""<style>
[data-testid="stSidebarNav"], [data-testid="stSidebarNavItems"] {display:none !important;}
</style>""", unsafe_allow_html=True)

# Force a coherent dark palette at Streamlit's theme-token layer, rather
# than relying only on text selectors that miss dynamically rendered widgets.
st.markdown("""<style>
:root, [data-theme="dark"], [data-testid="stAppViewContainer"] {
  --primary-color: #4db8ff;
  --text-color: #f1f5ff;
  --background-color: #080b12;
  --secondary-background-color: #18263b;
}
html, body, .stApp, [data-testid="stAppViewContainer"],
[data-testid="stMain"], [data-testid="stMainBlockContainer"] {
  color: #f1f5ff !important;
}
.stApp :is(h1,h2,h3,h4,h5,h6,p,small,label),
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stWidgetLabel"],
.stApp [data-baseweb="tab"] {
  color: #f1f5ff !important;
}
.stApp [data-testid="stCaptionContainer"] {opacity: 1 !important;}
.stApp [data-testid="stCaptionContainer"] p {color: #c3d1e8 !important;}
.stApp [data-baseweb="tab"][aria-selected="false"] {color: #d0ddf2 !important;}
.stApp [data-testid="stAlert"] p {color: inherit !important;}
</style>""", unsafe_allow_html=True)
st.markdown("""<style>
.stApp {background: #080b12; color: #f1f5ff;}
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] h1,
.stApp [data-testid="stMarkdownContainer"] h2,
.stApp [data-testid="stMarkdownContainer"] h3,
.stApp [data-testid="stMarkdownContainer"] h4,
.stApp [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stCaptionContainer"] *,
.stApp [data-testid="stTabs"] button,
.stApp label {color: #f1f5ff !important;}
.stApp [data-testid="stCaptionContainer"] * {color: #b8c6df !important;}
.stApp [data-testid="stAlert"] * {color: inherit;}
.stApp [data-testid="stButton"] button {min-height: 3rem; background: #173459; color: #f8fbff; border: 1px solid #427bb0;}
.stApp [data-testid="stButton"] button:disabled {color: #b1baca; background: #293241;}
.stApp [data-testid="stTabs"] button[aria-selected="true"] {color: #76c8ff !important;}
</style>""", unsafe_allow_html=True)
# A clickable image panel changes URL query parameters. Synchronize on
# every rerun, not just the first load of a Streamlit session.
requested = str(st.query_params.get("sport", "")).upper()
if requested in SPORTS:
    st.session_state.sport = requested
elif "sport" not in st.session_state:
    st.session_state.sport = None

def go_home():
    st.session_state.sport = None
    if "sport" in st.query_params:
        del st.query_params["sport"]

if st.session_state.sport is None:
    st.title("TEAM AI² PRO")
    st.caption(f"Build fingerprint: {_LIVE_BUILD['fingerprint']} · expected source: "
               f"{_LIVE_BUILD['repo']} / {_LIVE_BUILD['branch']} / {_LIVE_BUILD['entrypoint']}")
    # New wide photo dashboard is preferred when installed; keep the
    # original four-sport emblem as a safe fallback.
    banner = Path(__file__).parent / "assets" / "team_ai2_sports_dashboard.jpg"
    logo = Path(__file__).parent / "assets" / "team_ai2_sports_emblem.png"
    if banner.exists():
        encoded = base64.b64encode(banner.read_bytes()).decode("ascii")
        # Image order is NFL, PGA, NASCAR, NBA, left to right.
        # The top brand masthead is not clickable; sport panels are.
        st.markdown(f"""<div style="position:relative;max-width:1100px;margin:auto">
          <img src="data:image/jpeg;base64,{encoded}" alt="TEAM AI² Pro photo dashboard: NFL, PGA, NASCAR and NBA"
               style="width:100%;height:auto;display:block">
          <a href="?sport=NFL" target="_self" aria-label="Open NFL"
             style="position:absolute;left:0%;top:25%;width:25%;height:75%"></a>
          <a href="?sport=PGA" target="_self" aria-label="Open PGA"
             style="position:absolute;left:25%;top:25%;width:25%;height:75%"></a>
          <a href="?sport=NASCAR" target="_self" aria-label="Open NASCAR"
             style="position:absolute;left:50%;top:25%;width:25%;height:75%"></a>
          <a href="?sport=NBA" target="_self" aria-label="Open NBA"
             style="position:absolute;left:75%;top:25%;width:25%;height:75%"></a>
        </div>""", unsafe_allow_html=True)
    elif logo.exists():
        encoded = base64.b64encode(logo.read_bytes()).decode("ascii")
        st.markdown(f"""<div style="position:relative;max-width:640px;margin:auto">
          <img src="data:image/png;base64,{encoded}" alt="TEAM AI² Pro four-sport emblem"
               style="width:100%;height:auto;display:block">
          <a href="?sport=PGA" target="_self" aria-label="Open PGA"
             style="position:absolute;left:0;top:0;width:50%;height:50%"></a>
          <a href="?sport=NFL" target="_self" aria-label="Open NFL"
             style="position:absolute;left:50%;top:0;width:50%;height:50%"></a>
          <a href="?sport=NASCAR" target="_self" aria-label="Open NASCAR"
             style="position:absolute;left:0;top:50%;width:50%;height:50%"></a>
          <a href="?sport=NBA" target="_self" aria-label="Open NBA"
             style="position:absolute;left:50%;top:50%;width:50%;height:50%"></a>
        </div>""", unsafe_allow_html=True)
    else:
        st.warning("The existing TEAM AI² logo asset is missing.")
    st.caption("Click a sport panel above to enter. Your saved slate remains until you replace it.")
else:
    sport = st.session_state.sport
    if st.button("← All sports"):
        go_home()
        st.rerun()
    st.title(f"{SPORTS[sport]['icon']} {sport}")
    st.caption(f"Build: {_LIVE_BUILD['fingerprint']} · Git commit: {_LIVE_BUILD['git_commit']} · "
               f"{_LIVE_BUILD['branch']} / {_LIVE_BUILD['entrypoint']}")
    st.caption("TEAM AI² Pro · NFL portfolio builder and NBA player-prop research engine. Models remain experimental.")
    if sport == "NFL":
        nfl_format = st.radio("NFL contest format", ["Classic", "Showdown"], horizontal=True, key="ai2_nfl_contest_format")
        if nfl_format == "Showdown":
            from ai2_nfl_showdown_workspace import render_showdown
            render_showdown()
            st.stop()
        from hashlib import sha256 as _ai2_sha256
        from ai2_nfl_oneclick import build_oneclick_portfolio
        from ai2_nfl_availability_auto import (
            select_nfl_engine_from_sources,report_nfl_availability_effect)
        from ai2_nfl_release_gate import (
            nfl_classic_release_status,
            assert_nfl_classic_ready_for_entries,
        )
        from ai2_nfl_portfolio_diversity import portfolio_overlap_audit
        from ai2_nfl_review import (review_tables, named_csv, named_excel,
                                    roster_id_csv, swap_contest_tiers,
                                    snapshot_approved, load_approved,
                                    snapshot_draft, load_draft)
        from ai2_local_storage import save_file as _ai2_save_file
        import pandas as _ai2_pd

        release_gate=nfl_classic_release_status()
        release_ready=release_gate["ready_for_entries"]
        if not release_ready:
            st.caption(
                "NFL Classic · Draft lineup builder with experimental projections. "
                "Review injuries and player choices before entering.")
            with st.expander("Optional: Bentley model validation status",expanded=False):
                st.dataframe(
                    _ai2_pd.DataFrame([{
                        "Required release check":x["criterion"],
                        "Current status":x["status"],
                        "Why it is blocked":x["evidence"],
                        "Evidence required to clear":x["pass_proof"],
                    } for x in release_gate["blockers"]]),
                    use_container_width=True,hide_index=True)
            st.caption(
                "Bentley forecasting validation continues separately. "
                "NFL Showdown has not been cleared for certified recommendations.")
        st.caption("NFL Classic · Upload DraftKings salaries, then select 1–150 lineups. No projections upload required.")
        st.caption("NFL prebuild intelligence • repeated carry/target consistency gate before simulation • risk and stack evaluation • human approval required")
        upload_one = st.file_uploader("DraftKings salary CSV", type=["csv"], key="nfl_one_upload")
        saved_one = get_upload("NFL", "DraftKings salaries")
        if saved_one:
            st.caption(f"Saved salary file: {saved_one[0]}")
        saved_audit = get_upload("NFL", "Simulation audit")
        if saved_audit:
            st.download_button(
                "Download most recently saved NFL simulation audit (no rebuild)",
                data=saved_audit[1], file_name=saved_audit[0], mime="text/csv",
                key="ai2_nfl_saved_audit_download", on_click="ignore")
            st.caption("This is the last saved build audit, not necessarily the current "
                       "slate or any subsequent manual lineup changes.")
        seed_one = st.number_input("Simulation seed (optional)", min_value=0,
                                   max_value=2147483647, value=42, step=1,
                                   key="nfl_one_seed")
        requested_count = st.number_input("Number of lineups", min_value=1, max_value=150, value=15, step=1, key="nfl_one_count_v2")
        from ai2_nfl_configurable_portfolio import PortfolioSettings
        from dataclasses import asdict as _portfolio_asdict
        custom_controls = st.checkbox("Customize Classic portfolio restrictions",
            value=True, key="nfl_customize_portfolio", disabled=requested_count==40,
            help="The existing 40-entry multi-seed contest plan keeps its original rules.")
        custom_controls = bool(custom_controls and requested_count!=40)
        portfolio_settings = None
        small_slate_exposure_ui = 50
        exclude_questionable_ui = st.checkbox("Exclude questionable players from lineups", value=False, key="nfl_exclude_questionable")
        def _set_portfolio_controls(settings):
            values = _portfolio_asdict(settings) if isinstance(settings,PortfolioSettings) else settings
            for name,value in values.items():
                if name in {"max_exposure","mean_floor"}:
                    value = int(round(value*100))
                st.session_state["nfl_portfolio_"+name] = value
        def _apply_portfolio_preset():
            name = st.session_state["nfl_portfolio_preset"]
            _set_portfolio_controls(PortfolioSettings(max_exposure=.60,max_shared=7,
                salary_floor=47500,mean_floor=.85,limit_combinations=False)
                if name=="Small slate (1–3 games)" else PortfolioSettings())
        if custom_controls:
            st.selectbox("Portfolio preset",["Main slate","Small slate (1–3 games)"],
                key="nfl_portfolio_preset", on_change=_apply_portfolio_preset)
            with st.expander("Portfolio controls", expanded=True):
                ca,cb=st.columns(2)
                with ca:
                    max_exposure_ui=st.slider("Maximum player exposure (%)",10,100,35,5,key="nfl_portfolio_max_exposure")
                    overlap_ui=st.slider("Maximum shared players",4,8,4,1,key="nfl_portfolio_max_shared")
                    salary_ui=st.slider("Minimum lineup salary ($)",47500,50000,49600,100,key="nfl_portfolio_salary_floor")
                    mean_floor_ui=st.slider("Lineup mean floor (% of best candidate)",70,100,88,1,key="nfl_portfolio_mean_floor")
                with cb:
                    min_projected_points_ui=st.slider("Minimum projected DK points (offense only)",0.,30.,0.,.5,key="nfl_portfolio_min_player_points")
                    stack_ui=st.selectbox("Minimum QB receiving teammates",[1,2],key="nfl_portfolio_min_receivers")
                    combos_ui=st.checkbox("Limit repeated offensive pairs/triples",value=True,key="nfl_portfolio_limit_combinations")
                    style_ui=st.selectbox("Build style",["Balanced","Mean","Ceiling"],key="nfl_portfolio_style")
                portfolio_settings=PortfolioSettings(max_exposure=max_exposure_ui/100,
                    max_shared=overlap_ui,salary_floor=salary_ui,mean_floor=mean_floor_ui/100,
                    min_player_points=min_projected_points_ui,min_receivers=stack_ui,
                    limit_combinations=combos_ui,style=style_ui)
                st.caption(f"At {requested_count} entries: up to {max(1,int(requested_count*max_exposure_ui/100))} appearances per player; minimum {9-overlap_ui} different players per lineup pair. Stricter RB role-risk caps remain active. A single appearance is permitted when the cap rounds below one.")
                st.caption("Ownership is not independently available in this engine, so no misleading ownership filters are shown. Custom builds use a uniform review tier; choose contest assignments manually.")
        else:
            small_slate_exposure_ui = st.selectbox("Small-slate maximum exposure (1–2 games only)", [50, 60, 75, 100], index=0, format_func=lambda x: f"{x}%", key="nfl_small_exposure")
            min_projected_points_ui = st.slider("Minimum projected DK points (offense only)", 0.0, 30.0, 0.0, 0.5, key="nfl_min_projected_points", help="Filters lineup candidates by simulated mean; does not change simulations or DST eligibility.")
        # One button / one engine. Official game-day data are automatically
        # added only when independently verified for THIS slate.
        # With no additional evidence the original engine runs unchanged.
        nfl_engine_mode=st.session_state.get(
            "ai2_oneclick_engine_mode","existing")
        st.caption(
            "The NFL engine automatically checks verified game-day availability "
            "when building. If no relevant additional status is found, the "
            "original lineup calculations are used. No mode selection needed.")
        if requested_count==14 and not custom_controls:
            st.caption("14 additional drafts: each player may appear in at most four generated entries, leaving one appearance for your existing manual entry within the 35% total cap. Compare the final 15 for duplicates and overlap.")
        role_strength=0.0
        if not release_ready:
            matchup_mode=st.radio("Draft defensive intelligence",["Role-specific matchup adjusted (experimental)","Neutral benchmark"],horizontal=True,key="nfl_draft_matchup_mode")
            role_strength=1.0 if matchup_mode.startswith("Role-specific") else 0.0
            if role_strength:
                role_strength=st.selectbox("Experimental matchup strength",[1.0,.5,.25],index=0,key="nfl_draft_role_strength")
            st.caption("1.00 applies the full reliability-adjusted current-season role effect once at final stat allocation. 0.25/0.50 are legacy rate-adjustment comparisons. Same-seed neutral forecasts are saved for postgame validation. Not certified.")
        if requested_count == 40:
            st.caption("40-entry contest plan: four $3, sixteen $0.50, twenty $0.10. "
                       "Automatically simulates three different seeds and selects "
                       "independent offensive cores with a stricter premium risk filter. "
                       "A real current-week news and ownership feed is still unavailable.")
        visible_salary_payload = (upload_one.getvalue() if upload_one is not None
                                  else saved_one[1] if saved_one else None)
        visible_salary_digest = (_ai2_sha256(visible_salary_payload).hexdigest()
                                 if visible_salary_payload is not None else "")
        saved_sim = st.session_state.get("ai2_nfl_custom_sim_snapshot") or {}
        sim_key = saved_sim.get("key", ())
        can_reuse = bool(custom_controls and saved_sim.get("inputs") is not None
            and sim_key and sim_key[0]==visible_salary_digest and sim_key[1]==int(seed_one)
            and sim_key[3]==bool(not release_ready) and sim_key[4]==float(role_strength))
        st.caption("Build My Lineups refreshes injury and market sources and runs the player simulation.")
        fresh_build=st.button(f"BUILD MY {requested_count} LINEUPS",
            type="primary",key="nfl_one_build",use_container_width=True)
        rebuild=st.button("Rebuild portfolio using saved simulations",key="nfl_one_rebuild",
            disabled=not can_reuse, use_container_width=True)
        if can_reuse:
            st.caption("Rebuild reuses the existing simulation and injury snapshot. Use Refresh sources for new injuries, news or pricing.")
        if fresh_build or rebuild:
            try:
                # The user can build and review drafts without any forced
                # acknowledgment. This does not change the nine release
                # criteria for an independently validated recommendation.
                if release_ready:
                    assert_nfl_classic_ready_for_entries()
                if upload_one is not None:
                    from ai2_nfl_inputs import parse_csv_payload
                    parse_csv_payload(upload_one.getvalue())
                    save_upload("NFL", "DraftKings salaries", upload_one)
                salaries_one = get_upload("NFL", "DraftKings salaries")
                if not salaries_one:
                    raise ValueError("Upload your DraftKings salary CSV first.")
                with st.spinner(f"Checking NFL injuries and generating {requested_count} review-ready entries..."):
                    if rebuild:
                        new_source_context = saved_sim["source_context"]
                        nfl_engine_mode,auto_reason = saved_sim["engine_mode"],saved_sim["auto_reason"]
                    else:
                        # Only one official game-day source pass for all seeds.
                        # A missing game-day article means EXISTING scoring, not
                        # a second mislabeled engine doing identical work.
                        from ai2_nfl_oneclick import _slate_week
                        from ai2_nfl_unified_availability import prepare_unified_nfl_availability
                        year,slate_week=_slate_week(salaries_one)
                        try:
                            new_source_context=prepare_unified_nfl_availability(
                                salaries_one,season=year,week=slate_week,
                                data_dir=DATA_DIR)
                        except (OSError,ValueError,TimeoutError) as source_exc:
                            new_source_context={
                                "snapshots_by_game":{},
                                "report":{
                                    "game_snapshot_count":0,
                                    "source_coverage":[],
                                    "source_urls":[],
                                    "errors":["Automated additional status check unavailable: "
                                              +str(source_exc)[:200]],
                                    "as_of_utc":datetime.now(timezone.utc).isoformat(),
                                },
                            }
                        nfl_engine_mode,auto_reason=select_nfl_engine_from_sources(
                            new_source_context)
                        if custom_controls:
                            saved_sim = {"source_context":new_source_context,
                                "engine_mode":nfl_engine_mode,"auto_reason":auto_reason}
                            st.session_state["ai2_nfl_custom_sim_snapshot"] = saved_sim
                    if int(requested_count) == 40:
                        from ai2_nfl_core_diversifier import diversify_40_from_stat_simulation
                        source_seeds = list(dict.fromkeys((int(seed_one),47,89)))
                        while len(source_seeds)<3:
                            source_seeds.append((source_seeds[-1]+101)%2147483647)
                        sources=[build_oneclick_portfolio(
                            salaries_one,seed=seed,count=50,
                            simulation_mode=nfl_engine_mode,
                            availability_context=new_source_context,
                            require_current_qb_starters=True,
                            draft_manual_review=not release_ready,
                            draft_role_defense_strength=role_strength,
                            small_slate_exposure=small_slate_exposure_ui / 100,
                            exclude_questionable=exclude_questionable_ui,
                            min_projected_points=min_projected_points_ui)
                            for seed in source_seeds]
                        roles={
                            str(row.get("Player",""))
                            for source in sources
                            for row in source.get("role_projection_anomalies",[])
                            if row.get("Player")
                        }
                        diversified,coverage=diversify_40_from_stat_simulation(
                            [source["ranked"] for source in sources],
                            role_anomalies=roles)
                        output_one=dict(sources[0])
                        output_one["paired_matchup_projections"]=[row for source in sources for row in source.get("paired_matchup_projections",[])]
                        output_one["ranked"]=diversified
                        output_one["core_diversification_diagnostics"]=coverage
                        output_one["core_diversification_seeds"]=source_seeds
                        output_one["research_warning"]=(
                            str(output_one.get("research_warning","")) +
                            " Four $3 / sixteen $0.50 / twenty $0.10 lineups were selected "
                            "from three independent simulation seeds. Role-limited RBs "
                            "are blocked from $3 entries, high-salary offensive cores "
                            "are diversified, and real ownership/current-week news "
                            "remain UNVERIFIED.")
                        # QB final-selection counts from any individual 50-entry
                        # source are not counts for the NEW 40-entry portfolio.
                        output_one["qb_selection_audit"]=[]
                        output_one["qb_selection_diagnostics"]={
                            "source":"Three independently simulated 50-entry candidate pools",
                            "final_stacked_lineups":sum(
                                bool(__import__("ai2_nfl_qb_audit",fromlist=["qb_and_partners"])
                                     .qb_and_partners(item["candidate"]["players"])[1])
                                for item in diversified),
                            "independent_scenario_audit":{
                                "note":"Per-seed holdout statistics apply to their respective 50-entry sources, not this 40-entry recombination."
                            },
                            "core_diversified":coverage
                        }
                    else:
                        output_one = build_oneclick_portfolio(
                            salaries_one,seed=int(seed_one),count=int(requested_count),
                            simulation_mode=nfl_engine_mode,
                            availability_context=new_source_context,
                            require_current_qb_starters=True,
                            draft_manual_review=not release_ready,
                            draft_role_defense_strength=role_strength,
                            retain_review_worlds=True,
                            portfolio_settings=portfolio_settings,
                            simulation_snapshot=saved_sim if custom_controls else None,
                            small_slate_exposure=small_slate_exposure_ui / 100,
                            exclude_questionable=exclude_questionable_ui,
                            min_projected_points=min_projected_points_ui)
                # Explicitly describe which current-slate source facts
                # actually changed player availability / internal receivers.
                # No changes means no separate engine advantage to claim.
                source_result=dict(output_one.get(
                    "availability_intelligence") or {})
                if nfl_engine_mode=="existing":
                    checked=new_source_context.get("report") or {}
                    for field in ("as_of_utc","game_snapshot_count",
                                  "source_coverage","source_urls","errors",
                                  "collector_result"):
                        if field in checked:
                            source_result[field]=checked[field]
                source_result.update(report_nfl_availability_effect(
                    source_result,nfl_engine_mode))
                source_result["auto_selection_reason"]=auto_reason
                output_one["availability_intelligence"]=source_result
                # Persist audit bytes independently of Streamlit's temporary
                # browser download URL. SQLite history can restore the last
                # generated audit if a UI session or download expires.
                audit_name = (
                    f"team_ai2_nfl_simulation_audit_seed_{int(seed_one)}_"
                    f"{nfl_engine_mode}.csv")
                audit_bytes = portfolio_audit_csv(output_one["ranked"], seed=int(seed_one)) if output_one["ranked"] else b""
                st.session_state["ai2_nfl_audit_filename"] = audit_name
                st.session_state["ai2_nfl_audit_bytes"] = audit_bytes
                try:
                    if audit_bytes:
                        _ai2_save_file(DATA_DIR, "NFL", "Simulation audit",
                                       audit_name, audit_bytes)
                    st.session_state.pop("ai2_nfl_audit_storage_warning", None)
                except (OSError, sqlite3.Error) as audit_exc:
                    st.session_state["ai2_nfl_audit_storage_warning"] = str(audit_exc)
                # Archive the EXACT intelligence and engine selection with
                # these lineup results. A later injury refresh or model
                # version cannot silently rewrite this build's history.
                build_manifest={
                    "generated_utc":datetime.now(timezone.utc).isoformat(),
                    "app_build":{
                        "branch":_LIVE_BUILD.get("branch"),
                        "git_commit":_LIVE_BUILD.get("git_commit"),
                        "entrypoint":_LIVE_BUILD.get("entrypoint"),
                        "fingerprint":_LIVE_BUILD.get("fingerprint"),
                    },
                    "nfl_engine_mode":nfl_engine_mode,
                    "statistical_engine_version":output_one.get(
                        "statistical_engine_version","UNKNOWN"),
                    "dk_slate_sha256":_ai2_sha256(salaries_one[1]).hexdigest(),
                    "lineup_count":len(output_one["ranked"]),
                    "requested_lineup_count":int(requested_count),
                    "portfolio_settings":_portfolio_asdict(portfolio_settings) if portfolio_settings else None,
                    "portfolio_diagnostics":output_one.get("configurable_portfolio"),
                    "simulation_reused":bool(rebuild),
                    "seeds":output_one.get("core_diversification_seeds",
                                           [int(seed_one)]),
                    "existing_official_injury_feed":output_one.get(
                        "pregame_report",{}).get("official_injury_url"),
                    "existing_injury_feed_checked_utc":output_one.get(
                        "pregame_report",{}).get("checked_utc"),
                    "experimental_status_intelligence":output_one.get(
                        "availability_intelligence",{}),
                    "player_universe_accuracy_independently_validated":False,
                    "draft_role_defense_strength":output_one.get("draft_role_defense_strength",0.),
                    "draft_role_first":output_one.get("draft_role_first",False),
                    "draft_personnel_report":output_one.get("draft_personnel_report",[]),
                    "draft_rush_efficiency_report":output_one.get("draft_rush_efficiency_report",[]),
                    "draft_individual_salary_floors":output_one.get("draft_individual_salary_floors",{}),
                    "claude_mip_candidate_report":output_one.get("claude_mip_candidate_report",{}),
                    "player_pool_coverage":output_one.get("audit",{}).get("player_pool_coverage",[]),
                    "redzone_intelligence":output_one.get("redzone_intelligence",{}),
                    "paired_matchup_projections":output_one.get("paired_matchup_projections",[]),
                    "market_scoring_report":output_one.get("market_scoring_report",{}),
                    "paired_market_projections":output_one.get("paired_market_projections",[]),
                    "portfolio_injury_stress":output_one.get("portfolio_injury_stress",[]),
                    "approved_lineups_untouched":True,
                    "portfolio_mode":(
                        "BENTLEY_CERTIFIED" if release_ready
                        else "DRAFT_MANUAL_REVIEW_ONLY"),
                    "bentley_certified":bool(release_ready),
                    "human_review_required":True,
                    "auto_draftkings_submission":False,
                }
                manifest_name=(f"team_ai2_nfl_build_manifest_seed_{int(seed_one)}_"
                               f"{nfl_engine_mode}.json")
                manifest_bytes=json.dumps(
                    build_manifest,sort_keys=True,indent=2,
                    default=str,allow_nan=False).encode("utf-8")
                st.session_state["ai2_nfl_build_manifest_filename"]=manifest_name
                st.session_state["ai2_nfl_build_manifest_bytes"]=manifest_bytes
                try:
                    _ai2_save_file(DATA_DIR, "NFL", "Build manifest",
                                   manifest_name, manifest_bytes)
                    st.session_state.pop("ai2_nfl_manifest_storage_warning",None)
                except (OSError, sqlite3.Error) as exc:
                    st.session_state["ai2_nfl_manifest_storage_warning"]=str(exc)
                output_one["draft_manual_review_only"] = bool(not release_ready)
                output_one["bentley_certified"] = bool(release_ready)
                st.session_state["ai2_oneclick_result"] = output_one
                st.session_state["ai2_oneclick_seed"] = int(seed_one)
                st.session_state["ai2_oneclick_role_strength"] = float(role_strength)
                st.session_state["ai2_oneclick_count"] = int(requested_count)
                st.session_state["ai2_oneclick_portfolio_settings"] = (_portfolio_asdict(portfolio_settings) if portfolio_settings else None, bool(exclude_questionable_ui), float(min_projected_points_ui), small_slate_exposure_ui)
                st.session_state["ai2_oneclick_engine_mode"] = nfl_engine_mode
                st.session_state["ai2_oneclick_digest"] = _ai2_sha256(salaries_one[1]).hexdigest()
                # A new build starts a new review, never overwrites approvals.
                st.session_state["ai2_oneclick_review_ranked"] = output_one["ranked"]
                st.session_state["ai2_oneclick_core_40_meta"] = output_one.get("core_diversification_diagnostics")
            except (ValueError, KeyError, TypeError, ImportError, OSError) as exc:
                st.session_state.pop("ai2_oneclick_result", None)
                st.session_state.pop("ai2_oneclick_review_ranked", None)
                st.error(f"Build not completed: {exc}")

        # The human-review draft stays visible for inspection and export.
        # It never becomes certified merely because a draft was generated.
        # Previously user-approved backups remain preserved independently.
        output_one = st.session_state.get("ai2_oneclick_result")
        visible_payload = (upload_one.getvalue() if upload_one is not None
                           else saved_one[1] if saved_one else None)
        current_digest = (_ai2_sha256(visible_payload).hexdigest()
                          if visible_payload is not None else "")
        if (not current_digest or
                st.session_state.get("ai2_oneclick_seed") != int(seed_one) or
                st.session_state.get("ai2_oneclick_count") != int(requested_count) or
                st.session_state.get("ai2_oneclick_portfolio_settings") != (_portfolio_asdict(portfolio_settings) if portfolio_settings else None, bool(exclude_questionable_ui), float(min_projected_points_ui), small_slate_exposure_ui) or
                st.session_state.get("ai2_oneclick_role_strength") != float(role_strength) or
                st.session_state.get("ai2_oneclick_engine_mode") != nfl_engine_mode or
                st.session_state.get("ai2_oneclick_digest") != current_digest):
            output_one = None

        if output_one and output_one.get("configurable_portfolio") is not None:
            report=output_one["configurable_portfolio"]
            issued=report["generated"]
            requested=report["requested"]
            if issued==requested:
                st.success(f"Complete portfolio: {issued} of {requested} lineups.")
            else:
                st.warning(f"Partial portfolio: {issued} of {requested} lineups. Your restrictions have NOT been relaxed.")
            st.caption(f"{report['qualifying_candidates']} qualifying of {report['generated_candidates']} generated candidates · {report['status']}. Solver time limits are not proof of infeasibility.")
            search=report.get("portfolio_aware_search")
            if search:
                st.caption(f"Portfolio-aware search: {search['added_candidates']} additional legal candidates; {search['elapsed_seconds']:.1f}s. An incomplete search does not establish infeasibility.")
            if report["candidate_rejections"]:
                st.write("Candidate rejection counts (a lineup can fail more than one filter):",report["candidate_rejections"])
            if report["tests"]:
                st.dataframe(_ai2_pd.DataFrame([{"Test":t["adjustment"],"Validated lineups":t["generated"],
                    "Qualifying candidates":t["qualifying_candidates"],"Solver status":t["status"]}
                    for t in report["tests"]]),hide_index=True,use_container_width=True)
            suggestion=report.get("suggestion")
            if suggestion:
                st.info("Verified full-portfolio adjustment within the generated pool: "+suggestion["adjustment"])
                st.write("Proposed settings",suggestion["changes"])
                st.button("Apply tested settings (then click Rebuild)",key="nfl_apply_tested_settings",
                    on_click=_set_portfolio_controls,args=(suggestion["changes"],))
            elif report.get("diagnostics_deferred"):
                st.info("The solver was interrupted. Any returned lineups passed your original restrictions. No tested full-portfolio alternative is available; a timeout is not proof that a complete portfolio is impossible.")
            elif issued<requested:
                st.info("No tested single or combined adjustment produced the full count in the allotted solver time. Try a smaller request or adjust the sliders. The candidate search is finite.")
            if not issued:
                st.warning("No qualifying lineups to download. Saved simulations are retained; adjust restrictions and rebuild.")
                # A failed portfolio does not invalidate the existing individual simulations.
                props=output_one.get("player_prop_forecasts") or []
                sims=output_one.get("player_simulation_audit") or []
                if props:
                    st.download_button("Download player prop forecasts",data=_ai2_pd.DataFrame(props).to_csv(index=False).encode(),
                        file_name="team_ai2_nfl_player_prop_forecasts.csv",mime="text/csv",key="nfl_zero_lineup_props",on_click="ignore")
                if sims:
                    st.download_button("Download player simulation projections",data=_ai2_pd.DataFrame(sims).to_csv(index=False).encode(),
                        file_name="team_ai2_nfl_player_simulation_audit.csv",mime="text/csv",key="nfl_zero_lineup_sims",on_click="ignore")
                output_one=None
        if output_one:
            if output_one.get("draft_manual_review_only",not release_ready):
                st.warning(
                    "DRAFT LINEUPS — NOT BENTLEY-CERTIFIED. Treat these as "
                    "starting points, not recommendations. Manually review "
                    "all nine players per lineup, verify game-day status, "
                    "and change picks as needed in DraftKings or your "
                    "downloaded review spreadsheet. No automatic entry occurs.")
            manifest_bytes=st.session_state.get("ai2_nfl_build_manifest_bytes")
            if manifest_bytes:
                st.download_button(
                    "Download exact NFL engine + intelligence manifest (JSON)",
                    data=manifest_bytes,
                    file_name=st.session_state.get(
                        "ai2_nfl_build_manifest_filename","nfl_manifest.json"),
                    mime="application/json", key="ai2_nfl_manifest_download",
                    on_click="ignore")
            if st.session_state.get("ai2_nfl_manifest_storage_warning"):
                st.warning("The current manifest is downloadable, but permanent "
                           "storage needs attention: "+
                           st.session_state["ai2_nfl_manifest_storage_warning"])
            st.subheader("NFL engine and intelligence used for THIS build")
            starter_report=output_one.get("qb_starter_intelligence") or []
            if starter_report:
                with st.expander("Current starting quarterback sources and rate provenance", expanded=False):
                    st.dataframe(_ai2_pd.DataFrame(starter_report),use_container_width=True)
                    st.caption("Expected starters, not final inactives. Empirical rate priors are not individual history.")
            status_report=output_one.get("availability_intelligence") or {}
            st.write("**Engine:** "+
                     ("Existing game engine + verified game-day statuses"
                      if output_one.get("simulation_mode")=="availability_aware"
                      else "Existing NFL game engine (no new game-day evidence)"))
            st.info(status_report.get(
                "engine_input_effect_explanation",
                "No extra source effect report for this historic build."))
            if output_one.get("simulation_mode")=="availability_aware":
                st.write("**Verified official NFL.com active claims:** "+
                         str(status_report.get("verified_active_players",0))+
                         "  |  **Verified inactive claims:** "+
                         str(status_report.get("verified_out_players",0))+
                         "  |  **Extra football-only simulated teammates:** "+
                         str(status_report.get("football_only_players_added",0)))
                st.caption("Source checked as of: "+
                           str(status_report.get("as_of_utc","unknown"))+
                           "  |  Model status: EXPERIMENTAL, not independently "
                           "validated for predictive improvement.")
                if status_report.get("game_snapshot_count",0)==0:
                    st.warning("No verified current-slate pregame article was available. "
                               "No new official game-day statuses or additional teammates "
                               "were applied. Existing historical injury intelligence "
                               "remains in the build.")
                if status_report.get("source_coverage"):
                    with st.expander("Official evidence coverage by matchup"):
                        st.dataframe(_ai2_pd.DataFrame(
                            status_report["source_coverage"]),
                            use_container_width=True,hide_index=True)
                if status_report.get("source_urls"):
                    with st.expander("Exact verified official NFL article URLs"):
                        for link in status_report["source_urls"]:
                            st.write(link)
                if status_report.get("errors"):
                    with st.expander("Unavailable sources and rejected evidence"):
                        for issue in status_report["errors"][:20]:
                            st.write(str(issue))
            else:
                st.caption(
                    "Automatic additional official status check completed "
                    "without new verified game-day player information. "
                    "The existing injury report and historical opportunity "
                    "information remain in use.")
                if status_report.get("errors"):
                    with st.expander("Unavailable or rejected game-day sources"):
                        for issue in status_report["errors"][:20]:
                            st.write(str(issue))
            with st.expander("Salary Construction Lab — simulate existing lineup CSVs", expanded=False):
                st.caption("Upload the construction experiment and prior review CSVs together. "
                           "Exact fixed rosters are scored against the same game worlds; no players "
                           "are replaced and no approved portfolio is changed. Use a single-seed "
                           "build (not the 40-entry multi-seed plan).")
                review_worlds=output_one.get("fixed_roster_review_worlds")
                if review_worlds is None:
                    st.info("Run a fresh 15- or 20-lineup single-seed build to retain the scenario matrix.")
                else:
                    fixed_uploads=st.file_uploader("Fixed roster review CSVs",type=["csv"],
                        accept_multiple_files=True,key="nfl_fixed_roster_uploads")
                    if fixed_uploads:
                        try:
                            from ai2_nfl_fixed_roster_review import evaluate_fixed_files, summarize_groups
                            fixed_rows=evaluate_fixed_files([(f.name,f.getvalue()) for f in fixed_uploads],review_worlds)
                            st.caption(f"Seed {review_worlds['seed']} · {review_worlds['season']} Week {review_worlds['week']} · "
                                       "7,000 selection worlds and 3,000 untouched-by-optimizer holdout worlds. "
                                       "These are model estimates, not actual contest outcomes. "
                                       "Do not repeatedly tune rosters to the holdout scores.")
                            st.dataframe(_ai2_pd.DataFrame(summarize_groups(fixed_rows)),hide_index=True,use_container_width=True)
                            fixed_df=_ai2_pd.DataFrame(fixed_rows)
                            st.dataframe(fixed_df,hide_index=True,use_container_width=True)
                            st.download_button("Download fixed roster simulation comparison",
                                data=fixed_df.to_csv(index=False).encode("utf-8-sig"),
                                file_name=f"team_ai2_nfl_fixed_roster_review_seed_{review_worlds['seed']}.csv",
                                mime="text/csv",key="nfl_fixed_roster_review_download",on_click="ignore")
                        except (ValueError,TypeError,KeyError,UnicodeError) as exc:
                            st.error(f"Fixed roster review could not be evaluated: {exc}")
            ranked = st.session_state.get("ai2_oneclick_review_ranked") or output_one["ranked"]
            if len(ranked)==40 and not custom_controls:
                cover=output_one.get("core_diversification_diagnostics") or {}
                st.info("40-core portfolio REVIEW: 4 premium, 16 balanced, 20 small. "
                        f"Candidate diversity: {cover.get('unique_candidate_count','n/a')} "
                        "unique legal rosters across three seeds. "
                        f"Maximum premium pair overlap: {cover.get('premium_max_shared','n/a')}. "
                        "No ownership prediction or verified Sunday injury clearance; "
                        "the user must approve all entries.")
            overview, details, exposures = review_tables(ranked)
            st.subheader("Pregame opportunity intelligence — evaluated BEFORE lineup construction")
            prebuild_rows = output_one.get("pregame_role_evidence") or []
            if prebuild_rows:
                prebuild_df = _ai2_pd.DataFrame(prebuild_rows)
                blocked = int((prebuild_df["Role gate"] == "BLOCK").sum())
                qualified = int((prebuild_df["Role gate"] == "PASS").sum())
                emerging = int((prebuild_df["Role gate"] == "EMERGING_LIMITED").sum())
                st.info(f"{qualified} stable low-priced players with repeated opportunity "
                        f"evidence; {emerging} emerging two-game roles admitted with "
                        f"strict risk caps; {blocked} blocked before the simulator. "
                        "Full-price players are not certified by the low-price gate.")
                st.caption(output_one.get("pregame_role_review_method",""))
                with st.expander("See player-by-player pregame eligibility and last five games"):
                    display = prebuild_df.copy()
                    display["Recent individual opportunities"] = display[
                        "Recent individual opportunities"].map(str)
                    display["Recent individual weeks"] = display[
                        "Recent individual weeks"].map(str)
                    st.dataframe(display, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download PREBUILD player intelligence (CSV)",
                        data=display.to_csv(index=False).encode("utf-8-sig"),
                        file_name="team_ai2_nfl_prebuild_opportunity_audit.csv",
                        mime="text/csv", key="nfl_prebuild_consistency_export",
                        on_click="ignore")
            else:
                st.error("Pregame player-role evidence missing; do not trust this build.")
            st.caption("No current-week coach/interview/news integration is certified by "
                       "this consistency report. Missing injury/role evidence must "
                       "remain a separate uncertainty, not an assumed playing-time boost.")
            prop_rows = output_one.get("player_prop_forecasts") or []
            st.subheader("Stat-by-stat player predictions — before lineup selection")
            if prop_rows:
                st.caption(output_one.get("prop_model_method", ""))
                st.info("Model-only NFL prop-style forecasts: NO sportsbook line upload "
                        "required. Yardage, receptions, touchdown expectation and bonuses "
                        "reconcile to the same simulated fantasy points. These probabilities "
                        "are not independently calibrated betting recommendations.")
                st.caption("Total scrimmage yards = rushing + receiving yards. It is "
                           "a cross-check, NEVER a third scoring component. Non-TD "
                           "DK includes yards, receptions and applicable bonuses; "
                           "expected TD DK is added exactly once. Compare our model "
                           "forecasts with any real sportsbook line outside the app.")
                forecast_df = _ai2_pd.DataFrame(prop_rows)
                preferred_columns = [
                    "Player", "Team", "Position", "Salary", "Historical role validation",
                    "Model mean DK", "Model median DK", "Model P10 DK", "Model P90 DK",
                    "Model non-TD DK", "Model expected TD DK",
                    "Model chance 1+ TD involvement %",
                    "Model chance 10+ DK without TD %",
                    "Model chance 10+ DK %", "Model chance 15+ DK %",
                    "Model chance <=5 DK %",
                    "Model mean DK / $1K",
                    "Carries projection", "Rushing yards projection",
                    "Targets projection", "Receptions projection",
                    "Receiving yards projection", "Total scrimmage yards projection",
                    "Passing yards projection", "Passing TDs projection",
                ]
                st.dataframe(forecast_df[[c for c in preferred_columns
                                          if c in forecast_df.columns]],
                             use_container_width=True, hide_index=True)
                st.download_button(
                    "Download player-by-player stat forecasts and model ranges",
                    data=forecast_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="team_ai2_nfl_player_prop_forecasts.csv",
                    mime="text/csv", key="nfl_stat_first_forecasts",
                    on_click="ignore")
            else:
                st.error("No verified model stat forecasts available for the current slate.")
            st.subheader(f"Your {len(ranked)} lineups — player names")
            st.warning(output_one.get("research_warning",
                       "Experimental projections. Review current injuries before entry."))
            st.dataframe(overview, use_container_width=True, hide_index=True)
            st.download_button("Download readable Excel review",
                               data=named_excel(ranked),
                               file_name=f"team_ai2_nfl_{len(ranked)}_lineups_NAMED.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               key="nfl_named_xlsx")
            st.download_button("Download readable CSV review",
                               data=named_csv(ranked),
                               file_name=f"team_ai2_nfl_{len(ranked)}_lineups_NAMED.csv",
                               mime="text/csv", key="nfl_named_csv")
            st.download_button(
                ("Download DraftKings roster-ID CSV (UNVERIFIED DRAFT)"
                 if not release_ready else "Download DraftKings roster-ID CSV"),
                               data=roster_id_csv(ranked),
                               file_name=f"team_ai2_nfl_{len(ranked)}_lineups_DK_ids.csv",
                               mime="text/csv", key="nfl_dk_ids")
            st.caption("Roster-ID CSV contains player IDs, not an official contest-entry template. "
                       "You must verify DraftKings format, every player and game-day availability.")

            st.subheader("Reports & diagnostics")
            st.caption("NFL Classic portfolio risk: see the build audit for effective exposure and overlap limits. "
                       "Stricter role-risk caps apply to emerging, uncertain and returning-starter RBs. "
                       "The optional 40-entry plan additionally diversifies high-salary "
                       "offensive cores and avoids role-risk RBs in $3 entries. "
                       "Neither ownership nor contest ROI is independently calibrated.")
            returning_watch = output_one.get("returning_rb_watch") or []
            with st.expander("Possible returning RBs — source and availability review",
                             expanded=bool(returning_watch)):
                if returning_watch:
                    st.warning("Possible return is NOT confirmation. Historical "
                               "usage and the current injury designation create "
                               "a review flag; report dates and active game status "
                               "must be independently verified before entry.")
                    st.dataframe(_ai2_pd.DataFrame(returning_watch),
                                 hide_index=True, use_container_width=True)
                    st.download_button(
                        "Download returning RB competition audit",
                        data=_ai2_pd.DataFrame(returning_watch).to_csv(index=False).encode("utf-8-sig"),
                        file_name="team_ai2_nfl_returning_rb_watch.csv",
                        mime="text/csv",key="ai2_nfl_returning_rb_watch",
                        on_click="ignore")
                else:
                    st.info("No high-volume returning RB candidate was verified "
                            "from the uploaded slate and current observed data. "
                            "This does not certify that no injury-driven role "
                            "changes exist.")
            role_limits = (output_one.get("qb_selection_diagnostics") or {}).get(
                "uncertain_running_back_exposures") or {}
            if role_limits:
                st.subheader("Limited-role running back exposure review")
                st.dataframe(_ai2_pd.DataFrame([
                    {"Player": name, "Actual lineups": info["lineups"],
                     "Exposure cap": info["cap"], "Reason": info["reason"]}
                    for name,info in sorted(role_limits.items())
                ]), hide_index=True, use_container_width=True)
            st.caption("Official NFL builds use the same deployed source shown above; "
                       "the code fingerprint changes with the live optimizer.")
            audit_bytes = portfolio_audit_csv(ranked, seed=int(seed_one))
            st.download_button(
                "Download full lineup simulation audit (CSV)",
                data=audit_bytes,
                file_name=f"team_ai2_nfl_simulation_audit_seed_{int(seed_one)}.csv",
                mime="text/csv", key="ai2_nfl_live_sim_audit_download",
                on_click="ignore")
            if st.session_state.get("ai2_nfl_audit_storage_warning"):
                st.warning("The audit is downloadable now, but storage backup failed: " +
                           st.session_state["ai2_nfl_audit_storage_warning"])
            correlations = correlation_audit_rows(ranked)
            conflict_count = sum(int(row["Conflicted"]) for row in correlations)
            correlation_cap = opposing_dst_lineup_budget(len(ranked))
            st.info(f"Opposing QB/RB/WR/TE against rostered defense: "
                    f"{conflict_count} of {len(ranked)} lineups; "
                    f"portfolio maximum {correlation_cap}. "
                    "This applies to Classic only; Showdown is unchanged.")
            with st.expander("Defense versus opposing offense audit"):
                st.dataframe(_ai2_pd.DataFrame(correlations), hide_index=True,
                             use_container_width=True)
                st.download_button(
                    "Download DST correlation checks",
                    data=_ai2_pd.DataFrame(correlations).to_csv(index=False).encode("utf-8-sig"),
                    file_name="team_ai2_nfl_defense_correlation_audit.csv",
                    mime="text/csv", key="ai2_nfl_correlation_audit_download",
                    on_click="ignore")
            with st.expander("Full salary slate eligibility and optimizer audit", expanded=False):
                coverage=_ai2_pd.DataFrame(output_one.get("audit",{}).get("player_pool_coverage",[]))
                if not coverage.empty:
                    st.dataframe(coverage,hide_index=True,use_container_width=True)
                    st.download_button("Download every player eligibility and selection reason",coverage.to_csv(index=False).encode("utf-8-sig"),file_name="team_ai2_nfl_full_player_pool_audit.csv",mime="text/csv",key="nfl_full_pool_download")
                st.write(output_one.get("claude_mip_candidate_report",{}))
                st.write(output_one.get("redzone_intelligence",{}))
            with st.expander("Model inputs & workload plausibility reports", expanded=False):
                st.caption("SCORED = changes the forecast; OPTIMIZER_ONLY = changes selection; "
                           "ELIGIBILITY_ONLY = roster gate; RESEARCH_ONLY = collected but NOT scored; "
                           "NOT_CONNECTED = missing. A 'verified' historical rate is NOT a verified Sunday role.")
                lineage_rows = output_one.get("input_lineage") or []
                if lineage_rows:
                    st.dataframe(_ai2_pd.DataFrame(lineage_rows), hide_index=True,
                                 use_container_width=True)
                else:
                    st.warning("Prediction-input lineage is unavailable for this build.")
                scored_teams = output_one.get("team_environment") or {}
                if scored_teams:
                    st.markdown("**New in scoring: measured team play and passing volume**")
                    st.dataframe(_ai2_pd.DataFrame([
                        {"Team": team,
                         "Projected team plays": round(profile["expected_plays"], 1),
                         "Projected pass attempts": round(profile["expected_pass_attempts"], 1),
                         "Observed prior team-games": profile["observed_games"],
                         "Latest source game": str(profile["last_observed_season"]) + " W" +
                             str(profile["last_observed_week"])}
                        for team, profile in sorted(scored_teams.items())
                    ]), hide_index=True, use_container_width=True)
                    st.caption("These are nflverse pregame box-score estimates used in the simulated "
                               "team plays and passing mix. Not verified snaps or game odds. "
                               "Teams without enough history retain existing conservative priors.")
                else:
                    st.warning("Measured team-specific pace was not available; "
                               "the original historical-QB/generic-pace model is being used.")
                snap_rows = output_one.get("snap_role_report") or []
                if snap_rows:
                    st.markdown("**Measured offensive snaps → scored target/carry estimates**")
                    snap_df = _ai2_pd.DataFrame(snap_rows)
                    st.dataframe(snap_df, hide_index=True, use_container_width=True)
                    st.download_button(
                        "Download measured snap opportunity estimates",
                        data=snap_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name="team_ai2_nfl_snap_opportunity.csv",
                        mime="text/csv", key="nfl_scored_snap_opportunity_export")
                    st.caption("Only prior completed games are used. Receiving routes are NOT "
                               "available from this source; snaps are not interchangeable with routes.")
                else:
                    st.warning("No measured snap roles were applied. "
                               "The model used historical target/carry rates instead.")
                if output_one.get("snap_feed_issue"):
                    st.warning("Snap feed unavailable or incomplete: " +
                               str(output_one["snap_feed_issue"]))
                market=output_one.get("market_scoring_report") or {}
                if market.get("games_with_market"):
                    st.markdown("**Market-informed scoring and game script (experimental)**")
                    st.caption(f"Coverage: {market['games_with_market']}/{market['simulated_games']} games; "
                               f"provisional market weight {market['weight']:.0%}. Not independently calibrated.")
                    st.dataframe(_ai2_pd.DataFrame([
                        {"Away":row["away"],"Home":row["home"],"Game total":row["total_points"],
                         "Home margin":row["home_margin"],"Away implied points":row["team_points"][row["away"]],
                         "Home implied points":row["team_points"][row["home"]],
                         "Retrieved UTC":row["retrieved_utc"]} for row in market["records"]
                    ]),hide_index=True,use_container_width=True)
                if market.get("source_issue") or market.get("missing_games"):
                    st.warning("Market coverage incomplete: "+str(market.get("source_issue") or "")+
                               " Missing games: "+", ".join(market.get("missing_games",[]))+
                               ". These games use historical scoring, not fabricated lines.")
                st.caption("Weather, route running and projected ownership remain unconnected to scoring. "
                           "Opponent-role scoring and market forecasts require independent validation.")
                injury_rows = output_one.get("injury_context_report") or []
                if injury_rows:
                    st.markdown("**Injury adjustment · already reflected versus newly available opportunity**")
                    context_df = _ai2_pd.DataFrame(injury_rows)
                    st.dataframe(context_df, hide_index=True, use_container_width=True)
                    st.download_button(
                        "Download injury opportunity accounting",
                        data=context_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name="team_ai2_nfl_injury_opportunity.csv",
                        mime="text/csv", key="nfl_injury_context_export")
                    st.caption("An unavailable teammate's historical conditional targets/carries "
                               "are now scaled by the share of recent team games where he played. "
                               "This avoids assigning his full workload again when teammates' "
                               "recent results already reflect his absence.")
                else:
                    st.caption("No sourced OUT-player history available to adjust this slate. "
                               "No speculative injury opportunity boosts were applied.")
                off_slate_out = output_one.get("off_slate_confirmed_out") or []
                if off_slate_out:
                    st.info("Players unavailable in official injury or published weekly reserve "
                            "records but missing DraftKings salaries: " + ", ".join(
                                str(x["player"])+" ("+str(x["team"])+")"
                                for x in off_slate_out))
                priced_reserve = output_one.get("priced_confirmed_reserve_out") or []
                if priced_reserve:
                    st.warning("Verified same-week RES/IR status; excluded from DraftKings "
                               "simulation despite appearing in uploaded salaries: " +
                               ", ".join(str(x["player"])+" ("+str(x["team"])+")"
                                         for x in priced_reserve))
                if output_one.get("reserve_status_issue"):
                    st.caption("Reserve roster source unavailable: "+
                               str(output_one["reserve_status_issue"]) +
                               ". No unreported injured-reserve absences were assumed.")
                review_flags = output_one.get("projection_review_flags") or []
                if review_flags:
                    st.warning("High-mean projection review required: these simulations "
                               "need statistical-component verification before entry.")
                    st.dataframe(_ai2_pd.DataFrame(review_flags),
                                 hide_index=True, use_container_width=True)
                role_outliers = output_one.get("role_projection_anomalies") or []
                if role_outliers:
                    st.warning("NFL simulated workload review: these target, carry, touchdown, or "
                               "yards-per-opportunity forecasts materially exceed prior observed usage. "
                               "They are warnings, NOT player bans or score caps.")
                    role_outlier_df = _ai2_pd.DataFrame(role_outliers)
                    st.dataframe(role_outlier_df, hide_index=True,
                                 use_container_width=True)
                    st.download_button(
                        "Download simulated-vs-observed NFL workload checks",
                        data=role_outlier_df.to_csv(index=False).encode("utf-8-sig"),
                        file_name="team_ai2_nfl_workload_plausibility.csv",
                        mime="text/csv", key="nfl_role_plausibility")
                risky = output_one.get("role_risk_exposure") or []
                if risky:
                    severe = [x for x in risky if str(x.get("Review priority","")).startswith("HIGH")]
                    if severe:
                        st.warning(
                            f"{len(severe)} heavily used player(s) have simulated workloads "
                            "substantially above observed history. The model has NOT "
                            "proved that the increase is justified. Do not approve "
                            "the lineup portfolio without checking these players.")
                    st.markdown("**Workload assumption exposure in selected lineups**")
                    st.dataframe(_ai2_pd.DataFrame(risky),
                                 use_container_width=True,hide_index=True)
                    st.download_button(
                        "Download flagged-workload portfolio exposure",
                        _ai2_pd.DataFrame(risky).to_csv(index=False).encode("utf-8-sig"),
                        file_name="team_ai2_nfl_workload_exposure_review.csv",
                        mime="text/csv",key="nfl_workload_exposure_review")
                role_flags = output_one.get("lineup_role_warnings") or []
                if role_flags:
                    st.subheader("Selected players whose observed opportunity changed")
                    st.dataframe(_ai2_pd.DataFrame(role_flags), hide_index=True,
                                 use_container_width=True)
                    st.caption("A role change requires human review, not an automatic veto. "
                               "Last three observed appearances versus earlier same-team games; "
                               "no week-of-game stats are used.")
                else:
                    st.caption("No selected-player role-trend warnings were returned. "
                               "This is NOT proof that snaps, routes, or current roles were verified.")
                all_role_rows = output_one.get("role_trends") or []
                if all_role_rows:
                    st.download_button(
                        "Download all pregame NFL role trends",
                        data=_ai2_pd.DataFrame(all_role_rows).to_csv(index=False).encode("utf-8-sig"),
                        file_name="team_ai2_nfl_role_trends.csv",
                        mime="text/csv", key="nfl_input_integrity_role_export")


            with st.expander("Player simulation audit · explain projected DK points"):
                sim_rows = output_one.get("player_simulation_audit") or []
                if not sim_rows:
                    st.warning("Detailed player component audit is not available for this build. "
                               "Run BUILD again to generate it from the same 10,000 football scenarios.")
                    if output_one.get("player_simulation_audit_error"):
                        st.caption("Diagnostic issue: " + str(output_one["player_simulation_audit_error"]))
                else:
                    sim_table = _ai2_pd.DataFrame(sim_rows)
                    available = sim_table[sim_table["Audit status"].astype(str).str.startswith("Verified")].copy()
                    if available.empty:
                        st.info("No verified player-level scoring breakdown is available.")
                    else:
                        available["Selector"] = available["Player"] + " (" + available["Team"] + ", " + available["Position"] + ")"
                        labels = available["Selector"].tolist()
                        choice = st.selectbox("Player to inspect", sorted(labels),
                                              key="nfl_sim_player_inspect")
                        record = available.loc[available["Selector"] == choice].iloc[0]
                        cmean, crebuild = st.columns(2)
                        cmean.metric("Simulated mean DK points", f"{record['Sim mean DK']:.2f}")
                        crebuild.metric("Rebuilt from football stats", f"{record['Rebuilt mean DK']:.2f}")
                        stat_names = ["Mean targets", "Mean receptions", "Mean receiving yards",
                                      "Mean receiving TD", "Chance 1+ receiving TD %",
                                      "Chance 2+ receiving TD %", "Chance 100+ receiving yards %",
                                      "Mean carries", "Mean rushing yards", "Mean rushing TD",
                                      "Mean passing yards", "Mean passing TD", "Mean interceptions",
                                      "Target allocation prior / game", "Target allocation share %",
                                      "Team pass attempts prior", "Team offensive TD prior"]
                        metric_rows = [{"Simulation metric": name, "Average / percentage": record[name]}
                                       for name in stat_names if name in record and _ai2_pd.notna(record[name])]
                        if metric_rows:
                            st.dataframe(_ai2_pd.DataFrame(metric_rows), hide_index=True, use_container_width=True)
                        scoring_rows = [{"DraftKings scoring component": name.replace("Points: ", ""),
                                         "Average DK points": record[name]}
                                        for name in record.index if name.startswith("Points: ")
                                        and _ai2_pd.notna(record[name])]
                        if scoring_rows:
                            st.markdown("**Where the projected fantasy points come from**")
                            st.dataframe(_ai2_pd.DataFrame(scoring_rows), hide_index=True, use_container_width=True)
                        st.caption("This is the component-average explanation from the actual seeded simulation. "
                                   "It is NOT a single 33-point game or a sportsbook-line estimate. "
                                   "Each player's component sums are checked against every simulated DK score.")
                    st.download_button(
                        "Download full player simulation audit (CSV)",
                        data=sim_table.to_csv(index=False).encode("utf-8-sig"),
                        file_name=f"team_ai2_nfl_simulation_audit_seed_{int(seed_one)}.csv",
                        mime="text/csv", key="nfl_player_simulation_audit_export")


            with st.expander("NFL injuries and news status", expanded=False):
                report = output_one.get("pregame_report") or {}
                checked = report.get("checked_utc") or "not available"
                source = report.get("official_injury_url") or "unknown source"
                st.caption(f"Official injury source: {source} · Retrieved UTC: {checked}")
                st.caption("Game designations and practice participation are distinct. Limited or full practice does NOT guarantee a full game workload.")
                rows = report.get("injuries") or []
                if rows:
                    st.dataframe(_ai2_pd.DataFrame(rows),
                                 use_container_width=True, hide_index=True, height=270)
                else:
                    st.info("No player-level injury details were returned in this build.")
                st.warning(report.get("news_feed",
                           "Breaking injury and depth-chart news are not independently verified."))
                st.caption("Refresh by pressing BUILD again with the latest salary slate. Recheck official Sunday inactives before locking entries.")

            with st.expander("Opposing defensive injuries and matchup intelligence"):
                matchup_rows = output_one.get("opponent_matchup_report") or []
                matchup_summary = output_one.get("opponent_matchup_summary") or {}
                st.caption("Opposing defensive injuries, recent position-by-position allowance and potential game-script implications. Historical opponent observations exclude the current game.")
                st.info(matchup_summary.get("game_script_status",
                        "Hypotheses only — not a calibrated fantasy-point adjustment."))
                st.caption(matchup_summary.get("yards_only_warning",
                        "No verified opponent-position yardage adjustment was applied."))
                stat_role = output_one.get("opponent_role_stat_scoring_audit") or {}
                st.markdown("**Role-specific defensive evidence (EXPERIMENTAL; manual review required)**")
                st.caption("Historical opponents' PREgame WR1/WR2/WR3, RB1/RB2, "
                           "QB1 and TE1/TE2 roles versus their OWN usual "
                           "targets, carries, catch rate and per-opportunity "
                           "yardage. Sourced, shrunk input STAT adjustments, "
                           "not a fantasy-point bonus.")
                st.caption(
                    f"Scoring-path status: {stat_role.get('mode','NOT VERIFIED')} · "
                    f"Strength: {stat_role.get('strength',0)} · "
                    f"Players with applied role evidence: "
                    f"{stat_role.get('adjusted_players',0)}. "
                    "This has NOT passed independent predictive validation.")
                if stat_role.get("source_issue"):
                    st.warning("Role stat history unavailable: " +
                               str(stat_role["source_issue"]))
                changed=stat_role.get("player_channel_adjustments") or []
                if changed:
                    st.dataframe(_ai2_pd.DataFrame(changed),hide_index=True,
                                 use_container_width=True)
                paired=output_one.get("paired_matchup_projections") or []
                if paired:
                    st.markdown("**Same-seed neutral versus role-adjusted forecasts**")
                    st.caption("Differences show simulator sensitivity, not predictive accuracy. Actuals are not available before kickoff.")
                    paired_frame=_ai2_pd.DataFrame(paired)
                    st.dataframe(paired_frame,hide_index=True,use_container_width=True)
                    st.download_button("Download paired forecasts for postgame audit",paired_frame.to_csv(index=False).encode("utf-8-sig"),"ai2_nfl_paired_matchup_forecasts.csv","text/csv",key="nfl_paired_matchup_forecast_csv")
                market_pairs=output_one.get("paired_market_projections") or []
                if market_pairs:
                    st.markdown("**Same-seed market versus no-market forecasts**")
                    market_frame=_ai2_pd.DataFrame(market_pairs)
                    st.dataframe(market_frame,hide_index=True,use_container_width=True)
                    st.download_button("Download paired market forecasts",market_frame.to_csv(index=False).encode("utf-8-sig"),"ai2_nfl_paired_market_forecasts.csv","text/csv",key="nfl_paired_market_forecast_csv")
                stats_profiles=output_one.get("opponent_role_stat_profiles") or []
                if stats_profiles:
                    with st.expander("Underlying defense x role x stat evidence"):
                        st.dataframe(_ai2_pd.DataFrame(stats_profiles),
                                     hide_index=True,use_container_width=True)
                        st.download_button(
                            "Download role-specific stat factors CSV",
                            data=_ai2_pd.DataFrame(stats_profiles).to_csv(
                                index=False).encode("utf-8-sig"),
                            file_name="ai2_nfl_role_stat_defense_factors.csv",
                            mime="text/csv",key="nfl_role_stat_factor_csv")
                if matchup_summary.get("relative_evidence_note"):
                    st.info(matchup_summary["relative_evidence_note"])
                if matchup_summary.get("relative_evidence_issue"):
                    st.warning("Opponent-relative baseline unavailable: " +
                               str(matchup_summary["relative_evidence_issue"]))
                if matchup_rows:
                    st.dataframe(_ai2_pd.DataFrame(matchup_rows),
                                 use_container_width=True, hide_index=True, height=400)
                    st.download_button("Download opponent matchup research CSV",
                                       data=_ai2_pd.DataFrame(matchup_rows).to_csv(index=False).encode("utf-8-sig"),
                                       file_name="ai2_nfl_opponent_matchups.csv",
                                       mime="text/csv", key="nfl_opponent_research_download")
                else:
                    st.warning("Opponent defensive coverage evidence not available for this slate.")
                if matchup_summary.get("historical_data_issue"):
                    st.warning("Historical opponent data unavailable: " +
                               str(matchup_summary["historical_data_issue"]))
                st.markdown("**How prior QB1 / RB1-RB2 / WR1-WR3 / TE1-TE2 performed versus each defense**")
                st.caption(matchup_summary.get("role_matchup_note",
                    "Average partial DraftKings points ABOVE each previous opponent's own pregame average; research only."))
                role_rows = output_one.get("opponent_role_player_report") or []
                role_profiles = output_one.get("opponent_role_defense_report") or []
                role_games = output_one.get("opponent_role_prior_opponents") or []
                if role_rows:
                    role_teams = sorted({
                        str(r["Team"]) + " vs " + str(r["Opponent"])
                        for r in role_rows if r.get("Opponent")})
                    role_selection = st.selectbox(
                        "Filter player matchup report by offense",
                        ["All slate players"] + role_teams, key="nfl_role_matchup_team")
                    role_positions = st.selectbox(
                        "Position group", ["All positions", "QB", "RB", "WR", "TE"],
                        key="nfl_role_matchup_position")
                    role_filtered = role_rows
                    if role_selection != "All slate players":
                        role_filtered = [
                            r for r in role_filtered
                            if str(r["Team"]) + " vs " + str(r["Opponent"]) == role_selection]
                    if role_positions != "All positions":
                        role_filtered = [
                            r for r in role_filtered if r["Position"] == role_positions]
                    st.dataframe(_ai2_pd.DataFrame(role_filtered),
                                 use_container_width=True, hide_index=True, height=360)
                    st.download_button(
                        "Download every player vs same-role defense averages",
                        data=_ai2_pd.DataFrame(role_rows).to_csv(
                            index=False).encode("utf-8-sig"),
                        file_name="ai2_nfl_all_players_vs_defensive_roles.csv",
                        mime="text/csv", key="nfl_role_player_csv")
                if role_profiles:
                    st.markdown("**Historical defense-by-role averages (raw and sample-shrunk)**")
                    st.dataframe(_ai2_pd.DataFrame(role_profiles),
                                 use_container_width=True, hide_index=True, height=260)
                    st.download_button(
                        "Download defense vs WR1/WR2/TE1/QB1/RB1 summary",
                        data=_ai2_pd.DataFrame(role_profiles).to_csv(
                            index=False).encode("utf-8-sig"),
                        file_name="ai2_nfl_defense_role_residual_summary.csv",
                        mime="text/csv", key="nfl_role_defense_csv")
                if role_games:
                    st.markdown("**Every prior opponent behind those averages**")
                    st.dataframe(_ai2_pd.DataFrame(role_games),
                                 use_container_width=True, hide_index=True, height=260)
                    st.download_button(
                        "Download prior opponent game-by-game evidence",
                        data=_ai2_pd.DataFrame(role_games).to_csv(
                            index=False).encode("utf-8-sig"),
                        file_name="ai2_nfl_defense_roles_prior_games.csv",
                        mime="text/csv", key="nfl_role_opponent_game_csv")
                if matchup_summary.get("role_matchup_issue"):
                    st.warning("Role matchup evidence unavailable: " +
                               str(matchup_summary["role_matchup_issue"]))
                elif not role_rows:
                    st.caption("Insufficient sourced role evidence for this slate. No defensive advantage inferred.")
                st.markdown("**Opponent quality-adjusted football efficiency (research only)**")
                st.caption(matchup_summary.get("component_note",
                    "Past opponents are compared against their own prior pass, rush and reception efficiency. No scoring adjustment."))
                component_rows = output_one.get("opponent_component_report") or []
                if component_rows:
                    st.dataframe(_ai2_pd.DataFrame(component_rows),
                                 use_container_width=True, hide_index=True, height=330)
                    st.download_button(
                        "Download opponent efficiency by QB/RB/WR/TE CSV",
                        data=_ai2_pd.DataFrame(component_rows).to_csv(index=False).encode("utf-8-sig"),
                        file_name="ai2_nfl_opponent_stat_efficiency_research.csv",
                        mime="text/csv", key="nfl_opponent_stat_efficiency_csv")
                elif matchup_summary.get("component_data_issue"):
                    st.warning("Opponent efficiency source not available: " +
                               str(matchup_summary["component_data_issue"]))
                else:
                    st.caption("No sufficiently sampled opponent rate evidence for this slate.")
                st.caption(matchup_summary.get("coverage_matchup_status",
                    "Exact receiver-cornerback routes and shadow coverages not verified."))
                st.caption("A listed OUT defender does not prove a receiver matchup. Defensive injuries and WR-CB shadow assignments are NOT credited as simulation boosts. Position-level opponent factors are currently neutral (1.0) after the experimental yardage adjustment failed its independent historical comparison.")

            with st.expander("Portfolio overlap and distinct winning paths", expanded=False):
                diversity = portfolio_overlap_audit(ranked)
                summary = diversity["summary"]
                st.caption(
                    f"{summary['distinct_qbs']} distinct quarterbacks across {summary['lineups']} lineups · "
                    f"{summary['pairs_at_least_alert']} of {summary['pairs']} lineup pairs share at least seven players."
                )
                st.info(summary["concentration_policy"])
                if diversity["near_duplicate_pairs"]:
                    st.subheader("Highly similar lineup pairs")
                    st.dataframe(_ai2_pd.DataFrame(diversity["near_duplicate_pairs"]),
                                 hide_index=True, use_container_width=True)
                else:
                    st.success("No lineup pairs share seven or more players.")
                st.subheader("Quarterback exposure and stack scripts")
                st.dataframe(_ai2_pd.DataFrame(diversity["lineup_scripts"]),
                             hide_index=True, use_container_width=True)
                st.caption("High overlap is a risk/return decision, not automatically a defect. Game totals may inform simulated scoring; market ownership and receiver coverage matchups are not validated inputs.")
                st.markdown("**QB candidate-to-final decision audit**")
                qb_report = output_one.get("qb_selection_audit") or []
                qb_stats = output_one.get("qb_selection_diagnostics") or {}
                if qb_report:
                    holdout=output_one.get("counterfactual_holdout") or {}
                    if holdout:
                        st.info(
                            "Lineup candidates and selections use the first 7,000 "
                            "game simulations. QB counterfactuals and the final "
                            "portfolio are evaluated on the last "
                            f"{holdout.get('holdout_worlds',0):,} game simulations "
                            "that were NOT used for lineup selection. "
                            "This tests sensitivity to simulated outcomes, "
                            "not accuracy against actual NFL games."
                        )
                        st.caption(
                            "Selected lineup average modeled mean: "
                            f"{holdout.get('selected_training_avg_mean','n/a')} DK (selection), "
                            f"{holdout.get('selected_holdout_avg_mean','n/a')} DK (held-out). "
                            "See each QB's best legal stack receivers, salary, "
                            "held-out P90/P99 and gap versus the selected portfolio below."
                        )
                    st.caption(
                        f"{qb_stats.get('final_stacked_lineups', 0)} of {len(ranked)} "
                        "final lineups feature a direct QB/WR-or-TE stack; "
                        f"{qb_stats.get('rescued_stacked_candidates', 0)} "
                        "efficient QB stack candidates rescued from the global "
                        "P90/$1K filter. The report identifies eligible QBs "
                        "and where they were excluded rather than choosing them "
                        "by name or postgame results."
                    )
                    st.dataframe(_ai2_pd.DataFrame(qb_report),hide_index=True,
                                 use_container_width=True)
                    st.download_button(
                        "Download QB stack coverage / exclusion explanations",
                        _ai2_pd.DataFrame(qb_report).to_csv(index=False).encode("utf-8-sig"),
                        file_name="team_ai2_nfl_qb_stack_selection_audit.csv",
                        mime="text/csv",key="ai2_nfl_qb_stack_selection_audit")
                    if qb_stats.get("qb_with_verified_receiver_but_no_candidate_stack"):
                        st.warning(
                            f"{qb_stats['qb_with_verified_receiver_but_no_candidate_stack']} "
                            "QB(s) had an eligible passing teammate but no legal "
                            "stacked candidate under current salary and role rules. "
                            "Inspect their individual explanations; missing legal "
                            "stack combinations are NOT treated as zero upside.")
                else:
                    st.warning("QB selection audit unavailable; do not interpret a missing QB as low projected upside.")

            with st.expander("Player exposure and lineup explanations"):
                st.dataframe(exposures, hide_index=True, use_container_width=True)
                for line_no, entry in enumerate(ranked, 1):
                    st.write(f"Lineup {line_no} · {entry['contest_tier']} · "
                             f"Mean {entry['simulated_mean']:.1f} · "
                             f"P90 {entry['simulated_p90']:.1f} · P99 {entry['simulated_p99']:.1f}")
                    explanation = entry.get("selection_explanation")
                    if explanation:
                        st.write(explanation)

            if len(ranked) == 20 and not custom_controls:
                with st.expander("Review contest assignments · no roster changes"):
                    st.caption("Swap a $3 and a $0.50 lineup without changing any of the nine players. All five $3 entries remain subject to premium-risk and current-slate exclusion rules.")
                    premium_numbers = [i for i, row in enumerate(ranked, 1)
                                       if row["contest_tier"] == "$3"]
                    regular_numbers = [i for i, row in enumerate(ranked, 1)
                                       if row["contest_tier"] != "$3"]
                    premium_one = st.selectbox("Existing $3 lineup", premium_numbers,
                                                key="nfl_premium_swap_from")
                    regular_one = st.selectbox("Existing $0.50 lineup", regular_numbers,
                                                key="nfl_premium_swap_to")
                    if st.button("Swap contest assignments", key="nfl_confirm_tier_swap"):
                        try:
                            st.session_state["ai2_oneclick_review_ranked"] = swap_contest_tiers(
                                ranked, premium_one, regular_one,
                                premium_excluded_names=output_one["audit"].get(
                                    "premium_only_exclusions", ()))
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

                if st.button(
                    ("SAVE MY MANUALLY REVIEWED 20-LINEUP DRAFT"
                     if not release_ready else "APPROVE AND SAVE THESE 20 LINEUPS"),
                    key="nfl_approve_20"):
                    try:
                        if release_ready:
                            payload = snapshot_approved(ranked, current_digest, int(seed_one))
                            folder = "Approved 20-lineup portfolio"
                            filename = "ai2_nfl_approved_20.json"
                        else:
                            payload = snapshot_draft(ranked, current_digest, int(seed_one))
                            folder = "Draft 20-lineup portfolio"
                            filename = "ai2_nfl_unvalidated_draft_20.json"
                        _ai2_save_file(DATA_DIR, "NFL", folder, filename, payload)
                        st.success(
                            "Saved separately as " + ("an approved portfolio"
                            if release_ready else "an UNVALIDATED DRAFT") +
                            ". Previous approved lineups remain untouched.")
                    except (ValueError, OSError, sqlite3.Error) as exc:
                        st.error(f"Could not save approval: {exc}")

            if len(ranked)==40 and not custom_controls:
                if st.button(
                    ("SAVE MY MANUALLY REVIEWED 40-LINEUP DRAFT"
                     if not release_ready else "APPROVE AND SAVE THESE 40 LINEUPS"),
                    key="nfl_approve_core_40"):
                    try:
                        if release_ready:
                            payload = snapshot_approved(ranked, current_digest, int(seed_one))
                            folder = "Approved 40-lineup portfolio"
                            filename = "ai2_nfl_approved_40.json"
                        else:
                            payload = snapshot_draft(ranked, current_digest, int(seed_one))
                            folder = "Draft 40-lineup portfolio"
                            filename = "ai2_nfl_unvalidated_draft_40.json"
                        _ai2_save_file(DATA_DIR, "NFL", folder, filename, payload)
                        st.success(
                            "Saved 40 lineups separately as " +
                            ("a user-approved portfolio" if release_ready
                             else "an UNVALIDATED DRAFT") +
                            ". Protected prior approvals remain unchanged.")
                    except (ValueError,OSError,sqlite3.Error) as exc:
                        st.error(f"Could not save 40-entry approval: {exc}")

        with st.expander("Protected approved lineups, draft backups and previous entries"):
            st.caption("User-approved portfolios and unvalidated drafts use SEPARATE storage keys. A new draft cannot replace an earlier approval. Save portable backups because Streamlit local storage may be temporary.")
            draft_file=(get_upload("NFL","Draft 40-lineup portfolio")
                        or get_upload("NFL","Draft 20-lineup portfolio"))
            if draft_file:
                try:
                    draft=load_draft(draft_file[1])
                    st.info("Unvalidated NFL draft saved: "+draft["saved_utc"])
                    draft_overview,_,_=review_tables(draft["lineups"])
                    st.dataframe(draft_overview,hide_index=True,use_container_width=True)
                    st.download_button(
                        "Download saved NFL manual-review draft (JSON)",
                        data=draft_file[1],
                        file_name="team_ai2_NFL_MANUAL_REVIEW_DRAFT.json",
                        mime="application/json",key="nfl_saved_review_draft")
                except (ValueError,KeyError,TypeError) as exc:
                    st.warning("Saved NFL draft needs inspection: "+str(exc))
            approved_file = (get_upload("NFL", "Approved 40-lineup portfolio")
                             or get_upload("NFL", "Approved 20-lineup portfolio"))
            if approved_file:
                try:
                    snapshot = load_approved(approved_file[1])
                    st.success(f"Saved approval: {snapshot['approved_utc']}")
                    approved_table, _, _ = review_tables(snapshot["lineups"])
                    st.dataframe(approved_table, hide_index=True, use_container_width=True)
                    st.download_button("Download protected approved lineup snapshot",
                                       data=approved_file[1],
                                       file_name="team_ai2_APPROVED_portfolio.json",
                                       mime="application/json", key="nfl_saved_approval")
                except (ValueError, KeyError, TypeError) as exc:
                    st.error(f"Existing approval needs review: {exc}")
            else:
                st.caption("No 20- or 40-entry portfolio has been approved and saved in this app.")
            restore_approval = st.file_uploader(
                "Restore a previously downloaded approved portfolio JSON (optional)",
                type=["json"], key="nfl_restore_approved_json")
            if st.button("Restore approved portfolio", key="nfl_restore_approval",
                         disabled=restore_approval is None):
                try:
                    original = restore_approval.getvalue()
                    restored = load_approved(original)
                    restored_count=len(restored["lineups"])
                    if restored_count not in (20,40):
                        raise ValueError("Approved portfolio backup must contain 20 or 40 lineups")
                    _ai2_save_file(DATA_DIR, "NFL",
                                   f"Approved {restored_count}-lineup portfolio",
                                   restore_approval.name, original)
                    st.success("Saved approved lineups restored separately from automatic builds.")
                    st.rerun()
                except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
                    st.error(f"Could not restore approval: {exc}")
            prior_entries = st.file_uploader(
                "Import your already-approved DraftKings entries (optional; stored separately)",
                type=["csv"], key="nfl_existing_approved_entries")
            if st.button("Protect imported entries", key="nfl_save_existing",
                         disabled=prior_entries is None):
                try:
                    _ai2_save_file(DATA_DIR, "NFL", "Previously approved DraftKings entries",
                                   prior_entries.name, prior_entries.getvalue())
                    st.success("Your earlier entries are saved separately and were not modified.")
                except (ValueError, OSError, sqlite3.Error) as exc:
                    st.error(str(exc))
            old = get_upload("NFL", "Previously approved DraftKings entries")
            if old:
                st.download_button("Download preserved previous entries",
                                   old[1], file_name=old[0], mime="text/csv",
                                   key="nfl_preserved_previous_entries")

        st.caption("One click automatically fetches available NFL research. No lineup is exported when core source or roster checks fail. News reporting and prediction accuracy remain experimental.")
        st.stop()

    if sport == "PGA":
        # Same app, one native V11 PGA workspace (DFS, round 3-balls, Showdown).
        import runpy as _ai2_pga_runpy
        _ai2_pga_runpy.run_path(str(Path(__file__).parent / "ai2_pga_workspace.py"), run_name="__main__")
        st.stop()

    if sport == "NASCAR":
        # NASCAR uses the V2.14 race engine on one consolidated surface.
        # NFL and NBA routing remains unchanged.
        import runpy as _ai2_nascar_runpy
        _ai2_nascar_runpy.run_path(str(Path(__file__).parent / "ai2_nascar_workspace.py"), run_name="__main__")
        st.stop()

    if sport == "NBA":
        # NBA is a native one-click props / parlay engine in the existing unified UI.
        # Preserve the working NFL and other sport routes verbatim.
        import runpy as _ai2_runpy
        _ai2_runpy.run_path(str(Path(__file__).parent / "ai2_nba_workspace.py"), run_name="__main__")
        st.stop()

    tab_data,tab_build,tab_market,tab_results,tab_health = st.tabs(
        ["My Slate", "Build / Simulate", "Market Intelligence", "My Results", "Engine Health"]
    )
    with tab_data:
        st.subheader("Persistent slate files")
        st.info("Files are saved in SQLite. Configure AI2_DATA_DIR to a durable disk before deployment; ephemeral hosting storage will not survive a rebuild.")
        kind = st.selectbox("File type",["DraftKings salaries","Contest entries","Projections","Props / odds"],key=f"kind_{sport}")
        saved = get_upload(sport,kind)
        if saved:
            filename,payload,when = saved
            st.success(f"Saved: {filename} · {len(payload):,} bytes · {when}")
            st.download_button("Download saved file",payload,file_name=filename,key=f"download_{sport}_{kind}")
        else:
            st.warning("No saved file for this category.")
        upload = st.file_uploader("Choose a file to replace the saved version",type=["csv","xlsx","json"],key=f"upload_{sport}_{kind}")
        if st.button("Save / replace file",disabled=upload is None,key=f"save_{sport}_{kind}"):
            try:
                save_upload(sport,kind,upload)
                if sport == "NFL" and kind in ("DraftKings salaries", "Projections"):
                    st.session_state.pop("nfl_candidates", None)
                    st.session_state.pop("nfl_sim_ranked_candidates", None)
                    st.session_state.pop("nfl_research_draws", None)
                    st.session_state.pop("nfl_research_players", None)
                    st.success("File saved. Previous NFL candidate results were cleared if the slate changed.")
                st.rerun()
            except (OSError,sqlite3.Error,ValueError) as exc:
                st.error(f"Could not save file: {exc}")
        st.caption(f"Local data folder: {DATA_DIR}. Files remain after app restarts as long as this folder is retained and writable.")
        if saved:
            with st.expander("Previous versions of this file"):
                history = list_history(DATA_DIR, sport, kind)
                if not history:
                    st.caption("No earlier versions saved.")
                for version_id, old_name, old_bytes, old_time in history:
                    st.download_button(f"Archived: {old_name} · {old_time}", old_bytes,
                                       file_name=f"archive_{version_id}_{old_name}", key=f"archive_{sport}_{kind}_{version_id}")
        st.divider()
        st.subheader("Saved build preferences")
        current_mode = load_setting(DB, sport, "portfolio_mode", "Balanced")
        mode = st.selectbox("Portfolio approach", ["Balanced", "Tournament upside", "Cash-oriented"],
                            index=["Balanced", "Tournament upside", "Cash-oriented"].index(current_mode)
                            if current_mode in ["Balanced", "Tournament upside", "Cash-oriented"] else 0,
                            key=f"mode_{sport}")
        if st.button("Save preferences", key=f"prefs_{sport}"):
            save_setting(DB, sport, "portfolio_mode", mode)
            st.success("Preferences saved on the configured data volume.")
    with tab_build:
        if sport != "NFL":
            st.info("Coming next: this sport's simulation engine is not connected.")
        else:
            salary_saved = get_upload("NFL", "DraftKings salaries")
            projection_saved = get_upload("NFL", "Projections")
            st.subheader("NFL Classic eligibility limits")
            st.caption("Applied before optimization; RB/WR filters include FLEX. Low-salary exposure caps apply during correlated portfolio selection.")
            wr_floor = st.number_input("Minimum WR salary ($)", min_value=3000, max_value=10000, value=int(load_setting(DB, "NFL", "min_wr_salary", 4000)), step=100, key="nfl_wr_salary_floor")
            rb_floor = st.number_input("Minimum RB salary ($)", min_value=3000, max_value=10000, value=int(load_setting(DB, "NFL", "min_rb_salary", 4500)), step=100, key="nfl_rb_salary_floor")
            verify_role = st.checkbox("Require verified weekly opportunity", value=bool(load_setting(DB, "NFL", "require_opportunity", True)), key="nfl_require_opportunity")
            value_ceiling = st.number_input("Low-salary WR/RB band: below ($)", min_value=4000, max_value=10000, value=int(load_setting(DB, "NFL", "value_salary_ceiling", 5000)), step=100, key="nfl_value_salary_ceiling")
            value_max = st.number_input("Max low-salary player appearances, all contests", min_value=1, max_value=20, value=int(load_setting(DB, "NFL", "value_max_appearances", 2)), key="nfl_value_max")
            premium_value_max = st.number_input("Max low-salary player appearances in $3 contest", min_value=1, max_value=int(value_max), value=min(int(value_max), int(load_setting(DB, "NFL", "premium_value_max_appearances", 1))), key="nfl_premium_value_max")
            if st.button("Save NFL eligibility limits", key="nfl_save_eligibility"):
                for key, val in dict(min_wr_salary=int(wr_floor), min_rb_salary=int(rb_floor), require_opportunity=bool(verify_role), value_salary_ceiling=int(value_ceiling), value_max_appearances=int(value_max), premium_value_max_appearances=int(premium_value_max), p90_efficiency_retention=0.95).items():
                    save_setting(DB, "NFL", key, val)
                st.success("NFL limits saved; rerun optimizer and simulations for updated P90/$1,000.")
            nfl_eligibility_kwargs = dict(min_wr_salary=int(wr_floor), min_rb_salary=int(rb_floor), require_opportunity=bool(verify_role))
            nfl_portfolio_kwargs = dict(**nfl_eligibility_kwargs, value_salary_ceiling=int(value_ceiling), value_max_appearances=int(value_max), premium_value_max_appearances=int(premium_value_max))
            st.subheader("Saved slate readiness")
            status_cols = st.columns(2)
            with status_cols[0]:
                if salary_saved:
                    st.success(f"Salaries ready: {salary_saved[0]}")
                    st.caption(f"Saved {salary_saved[2]}")
                else:
                    st.warning("No saved DraftKings salaries")
            with status_cols[1]:
                if projection_saved:
                    st.success(f"Projections saved: {projection_saved[0]}")
                    st.caption(f"Saved {projection_saved[2]}")
                else:
                    st.warning("No saved independent projections")
            if salary_saved and projection_saved:
                try:
                    saved_rows, saved_issues = inspect_saved_nfl_inputs(salary_saved, projection_saved)
                    if saved_issues:
                        st.error("Slate data issues: " + "; ".join(saved_issues))
                    else:
                        verified_rows = eligible_nfl_rows(saved_rows, **nfl_eligibility_kwargs)
                        st.caption(f"{len(saved_rows)} matched projection rows · {len(verified_rows)} pass player eligibility checks. Flags are supplied by the data and are not independent certification.")
                        if len(verified_rows) < 9:
                            st.warning("Current saved projections cannot produce a valid nine-player NFL Classic lineup.")
                except (ValueError, KeyError, TypeError) as exc:
                    st.error(f"Saved slate needs attention: {exc}")
            st.subheader("Auto-build historical player baselines")
            st.caption("Fetches real NFL weekly statistics, matches them to your saved DraftKings player IDs, and estimates pregame partial fantasy-point baselines. This is NOT yet an injury-adjusted, independently verified weekly projection.")
            if st.button("Fetch real stats and calculate baselines", key="nfl_auto_baselines"):
                try:
                    from ai2_nfl_inputs import parse_csv_payload
                    from props_data import fetch_weekly
                    from ai2_nfl_auto_baselines import build_historical_baselines
                    saved_salary = get_upload("NFL", "DraftKings salaries")
                    if not saved_salary:
                        raise ValueError("Save DraftKings salaries in My Slate first.")
                    history = fetch_weekly([2025, 2026])
                    result = build_historical_baselines(
                        parse_csv_payload(saved_salary[1]), history, 2026, 7)
                    try:
                        from ai2_nfl_matchup_diagnostics import defensive_allowance, apply_matchup_diagnostics
                        allowance = defensive_allowance(history, 2026, 7)
                        result = apply_matchup_diagnostics(result, allowance)
                        st.session_state["nfl_matchup_allowance_csv"] = allowance.to_csv(index=False)
                        st.session_state.pop("nfl_matchup_allowance_error", None)
                    except (ValueError, KeyError, TypeError) as matchup_exc:
                        st.session_state.pop("nfl_matchup_allowance_csv", None)
                        st.session_state["nfl_matchup_allowance_error"] = str(matchup_exc)
                    try:
                        from ai2_nfl_injury_diagnostics import opportunity_redistribution
                        result, injury_audit = opportunity_redistribution(result)
                        st.session_state["nfl_injury_opportunity_audit_csv"] = injury_audit.to_csv(index=False)
                        st.session_state["nfl_injury_opportunity_audit_count"] = len(injury_audit)
                        st.session_state.pop("nfl_injury_opportunity_error", None)
                    except (ValueError, KeyError, TypeError) as injury_exc:
                        st.session_state.pop("nfl_injury_opportunity_audit_csv", None)
                        st.session_state["nfl_injury_opportunity_error"] = str(injury_exc)
                    try:
                        from ai2_nfl_dst_diagnostics import historical_dst_indicators, attach_dst_indicators
                        dst_indicators = historical_dst_indicators(history, 2026, 7)
                        result = attach_dst_indicators(result, dst_indicators)
                        st.session_state["nfl_dst_indicators_csv"] = dst_indicators.to_csv(index=False)
                        st.session_state.pop("nfl_dst_indicators_error", None)
                    except (ValueError, KeyError, TypeError) as dst_exc:
                        st.session_state.pop("nfl_dst_indicators_csv", None)
                        st.session_state["nfl_dst_indicators_error"] = str(dst_exc)
                    matched = int(result["match_status"].eq("matched").sum())
                    st.session_state["nfl_auto_baselines_csv"] = result.to_csv(index=False)
                    st.session_state["nfl_auto_baselines_summary"] = (matched, len(result))
                    st.session_state["nfl_auto_baselines_reasons"] = result["readiness_reason"].value_counts().to_dict()
                    # Walk-forward uses only games before each evaluated week;
                    # never treat these diagnostics as future-week certification.
                    from props_data import walkforward_dk_offense
                    try:
                        backtest = walkforward_dk_offense(history, 2026, first_week=4, last_week=6)
                    except (ValueError, KeyError, TypeError) as audit_exc:
                        import pandas as pd
                        backtest = pd.DataFrame()
                        st.session_state["nfl_auto_baselines_backtest_error"] = str(audit_exc)
                    else:
                        st.session_state.pop("nfl_auto_baselines_backtest_error", None)
                    st.session_state["nfl_auto_baselines_backtest_csv"] = backtest.to_csv(index=False)
                    if backtest.empty:
                        st.session_state["nfl_auto_baselines_backtest_summary"] = None
                    else:
                        st.session_state["nfl_auto_baselines_backtest_summary"] = {
                            "observations": len(backtest),
                            "mae": float(backtest["absolute_error"].mean()),
                            "bias": float(backtest["error"].mean()),
                        }
                    st.session_state["nfl_public_history"] = history
                    from props_data import make_rates
                    st.session_state["nfl_public_rates"] = make_rates(history, 2026, 7)
                    st.session_state["nfl_public_rates_key"] = (2026, 7)
                    st.session_state["nfl_public_rates_meta"] = {
                        "target": "2026 Week 7",
                        "fetched_utc": datetime.now(timezone.utc).isoformat(),
                        "players": len(st.session_state["nfl_public_rates"]),
                    }
                except (ValueError, KeyError, TypeError, ImportError, OSError) as exc:
                    st.session_state.pop("nfl_auto_baselines_csv", None)
                    st.error(f"Automatic historical baseline failed: {exc}")
            if st.session_state.get("nfl_auto_baselines_csv"):
                matched, total = st.session_state["nfl_auto_baselines_summary"]
                st.success(f"Historical baselines prepared: {matched} of {total} salary rows matched with complete partial scoring data.")
                st.download_button("Download historical baseline review CSV",
                    st.session_state["nfl_auto_baselines_csv"],
                    file_name="nfl_week7_historical_baselines_review.csv",
                    mime="text/csv", key="nfl_auto_baselines_download")
                diagnostics = st.session_state.get("nfl_auto_baselines_backtest_summary")
                if diagnostics:
                    st.info(
                        f"Historical walk-forward check (2026 Weeks 4–6): "
                        f"{diagnostics['observations']} player-week comparisons · "
                        f"mean absolute error {diagnostics['mae']:.2f} partial DK points · "
                        f"average prediction minus actual {diagnostics['bias']:+.2f}. "
                        "This evaluates the naive historical baseline, not the full weekly simulator."
                    )
                    st.download_button(
                        "Download historical backtest audit CSV",
                        st.session_state["nfl_auto_baselines_backtest_csv"],
                        file_name="nfl_week7_historical_walkforward_audit.csv",
                        mime="text/csv", key="nfl_auto_baselines_backtest_download")
                else:
                    st.caption("Historical walk-forward validation has no complete observations for Weeks 4–6.")
                if st.session_state.get("nfl_matchup_allowance_csv"):
                    st.download_button(
                        "Download observed opponent allowance audit CSV",
                        st.session_state["nfl_matchup_allowance_csv"],
                        file_name="nfl_week7_opponent_allowance_audit.csv",
                        mime="text/csv", key="nfl_matchup_allowance_download")
                    st.caption("Matchup-adjusted partial scores appear in the baseline review CSV. Opponent factors are shrunk toward league averages and capped to limit sparse-sample effects; they are exploratory, not verified projections.")
                elif st.session_state.get("nfl_matchup_allowance_error"):
                    st.caption("Matchup adjustment unavailable: " + st.session_state["nfl_matchup_allowance_error"])
                if st.session_state.get("nfl_injury_opportunity_audit_count"):
                    st.download_button(
                        "Download provisional injury opportunity conservation audit",
                        st.session_state["nfl_injury_opportunity_audit_csv"],
                        file_name="nfl_week7_injury_opportunity_audit.csv",
                        mime="text/csv", key="nfl_injury_opportunity_audit_download")
                    st.caption("Adjusted carries and targets appear in the baseline review CSV. They reflect DraftKings OUT/IR designations, not independently confirmed official injuries; no player is certified.")
                elif st.session_state.get("nfl_injury_opportunity_error"):
                    st.caption("Injury opportunity diagnostic unavailable: " + st.session_state["nfl_injury_opportunity_error"])
                if st.session_state.get("nfl_dst_indicators_csv"):
                    st.download_button(
                        "Download historical DST opponent indicators",
                        st.session_state["nfl_dst_indicators_csv"],
                        file_name="nfl_week7_dst_indicators.csv",
                        mime="text/csv", key="nfl_dst_indicators_download")
                    st.caption("DST indicators include opponent passing interceptions and offensive TDs; sacks, fumble recoveries, return TDs, and official points allowed are not yet covered. No DST is marked verified.")
                elif st.session_state.get("nfl_dst_indicators_error"):
                    st.caption("DST historical indicators unavailable: " + st.session_state["nfl_dst_indicators_error"])
                st.caption("Unresolved reasons across the complete DraftKings salary pool:")
                for reason, count in st.session_state.get("nfl_auto_baselines_reasons", {}).items():
                    st.write(f"• {count} — {reason}")
                st.warning("Provisional projections are calculated from historical football statistics, not DK fantasy-point averages. They are NOT independently verified current-week projections; DST and player roles still require additional modeling and checks. No lineup export is authorized.")
            st.divider()
            st.subheader("Real-player historical simulation preview")
            st.caption("Uses your saved DraftKings player IDs, real salaries and nflverse historical statistics. Current-week opportunity is NOT verified. This is a provisional review, not a contest-ready portfolio.")
            if st.button("Run 10,000 football-stat scenarios with REAL players", key="nfl_real_preview"):
                try:
                    import pandas as pd
                    from ai2_nfl_inputs import parse_csv_payload
                    from ai2_nfl_real_slate_preview import prepare_real_slate_preview
                    from props_data import fetch_weekly
                    from dfs_stats_engine import simulate_stat_driven_dfs
                    from ai2_nfl_sim_portfolio import select_simulated_portfolio
                    salaries = get_upload("NFL", "DraftKings salaries")
                    if not salaries:
                        raise ValueError("Save your real DraftKings salary CSV in My Slate first.")
                    history = st.session_state.get("nfl_public_history")
                    if history is None or history.empty:
                        history = fetch_weekly([2025, 2026])
                    from ai2_nfl_official_injuries import (
                        fetch_official_injury_statuses, match_injury_statuses)
                    salary_rows = parse_csv_payload(salaries[1])
                    official_overrides = {}
                    try:
                        official_statuses, injury_meta = fetch_official_injury_statuses()
                        official_overrides = match_injury_statuses(salary_rows, official_statuses)
                        st.caption(
                            f"Official NFL injury report checked {injury_meta['checked_utc']} UTC; "
                            f"{len(official_overrides)} explicit game designations matched to DK IDs. "
                            "Missing designation does not establish availability.")
                    except (ValueError, OSError, TimeoutError) as injury_exc:
                        st.warning(
                            f"Official injury status unavailable ({injury_exc}). "
                            "Continuing historical PREVIEW using saved DK statuses only; "
                            "do not use as final contest entries.")
                    pool, rates = prepare_real_slate_preview(
                        salary_rows, history, 2026, 7, current_statuses=official_overrides)
                    st.info(f"Matched {len(pool)} real eligible historical-baseline players. Running actual football-statistics engine.")
                    players, draws, stat_draws = simulate_stat_driven_dfs(
                        pool, rates, n_sims=10000, allow_role_proxies=False)
                    # Scenario: exclude Hurst and questionable Nacua; retain Tucker with reduced exposure.
                    excluded_names = {"ted hurst iii", "puka nacua"}
                    build_pool = pool[~pool["Name"].astype(str).str.casefold().isin(excluded_names)].copy()
                    st.caption("Scenario exclusions: Ted Hurst III and Puka Nacua. Tre Tucker remains eligible.")
                    candidates = build_classic_candidates(
                        build_pool.to_dict("records"), count=1200, attempts=120000, max_exposure=1.0,
                        salary_floor=49600, **nfl_eligibility_kwargs)
                    if len(candidates) < 20:
                        raise ValueError(f"Only {len(candidates)} legal real-player candidates; need at least 20.")
                    ranked = select_simulated_portfolio(
                        candidates, players, draws, count=20, max_exposure=0.65,
                        upside_share=0.25, **nfl_portfolio_kwargs)
                    st.session_state["nfl_real_preview_players"] = players
                    st.session_state["nfl_real_preview_draws"] = draws
                    st.session_state["nfl_real_preview_stat_draws"] = stat_draws
                    st.session_state["nfl_real_preview_ranked"] = ranked
                    # Injury uncertainty remains visible for human review;
                    # questionable players are not automatically declared out.
                    flagged = {}
                    for item in ranked:
                        for player in item["candidate"]["players"]:
                            status = str(player.get("dk_status", "")).upper().strip()
                            if status in {"Q", "QUESTIONABLE", "LIMITED"}:
                                key = (str(player["ID"]), str(player["Name"]), status)
                                flagged[key] = flagged.get(key, 0) + 1
                    st.session_state["nfl_real_preview_injury_flags"] = pd.DataFrame(
                        [{"ID": key[0], "Player": key[1], "DK status": key[2],
                          "Lineups": n, "Exposure": f"{n * 5}%"}
                         for key, n in sorted(flagged.items(), key=lambda entry: -entry[1])])
                    st.session_state["nfl_real_preview_table"] = pd.DataFrame([
                        {"Lineup": i + 1, "Type": item["portfolio_role"],
                         "Players": ", ".join(p["Name"] for p in item["candidate"]["players"]),
                         "Salary": item["candidate"]["salary"],
                         "Simulated mean": round(item["simulated_mean"], 1)}
                        for i, item in enumerate(ranked)])
                    st.session_state["nfl_real_preview_csv"] = export_classic_candidates(
                        [item["candidate"] for item in ranked])
                    st.success("20 real-player lineups produced from historical-stat scenarios. NOT independently verified for current-week entry.")
                except (ValueError, KeyError, TypeError, IndexError, ImportError, OSError) as exc:
                    st.session_state.pop("nfl_real_preview_csv", None)
                    st.error(f"Real-player preview could not finish: {exc}")
            if st.session_state.get("nfl_real_preview_ranked") and st.session_state.get("nfl_real_preview_players") is not None:
                import numpy as np
                import pandas as pd
                sim_players = st.session_state["nfl_real_preview_players"]
                sim_draws = st.session_state["nfl_real_preview_draws"]
                player_report = sim_players[[x for x in ["ID", "Name", "Position", "TeamAbbrev", "Salary"] if x in sim_players.columns]].copy()
                player_report["sim_mean"] = np.mean(sim_draws, axis=0).round(2)
                player_report["sim_median"] = np.median(sim_draws, axis=0).round(2)
                player_report["sim_p10"] = np.percentile(sim_draws, 10, axis=0).round(2)
                player_report["sim_p90"] = np.percentile(sim_draws, 90, axis=0).round(2)
                if "Salary" in player_report:
                    player_report["points_per_1000"] = (player_report["sim_mean"] / (pd.to_numeric(player_report["Salary"], errors="coerce") / 1000)).round(2)
                lineup_report = pd.DataFrame([{
                    "lineup": i + 1,
                    "role": item.get("portfolio_role", ""),
                    "players": ", ".join(str(x.get("Name", x.get("ID"))) for x in item["candidate"]["players"]),
                    "salary": item["candidate"]["salary"],
                    "sim_mean": round(item["simulated_mean"], 2),
                    "sim_p90": round(item["simulated_p90"], 2),
                } for i, item in enumerate(st.session_state["nfl_real_preview_ranked"])])
                from ai2_nfl_historical_replay import audit_simulation_outputs
                integrity = audit_simulation_outputs(sim_players, sim_draws,
                    st.session_state["nfl_real_preview_ranked"], expected_sims=10000,
                    max_exposure=0.65)
                with st.expander("Model integrity audit (technical details)", expanded=False):
                    if integrity["status"] == "PASS":
                        st.success("Simulation matrix, lineup scoring, roster rules and exposure passed structural checks.")
                    else:
                        st.error("Simulation integrity FAILED. Do not enter these lineups.")
                        for issue in integrity["issues"]:
                            st.write("• " + issue)
                    st.caption("This does not validate player projections, historical calibration or expected ROI.")
                with st.expander("Evaluate our hand-built Stroud / CMC lineup", expanded=True):
                    st.caption("Scores this exact nine-player roster against the SAME 10,000 correlated scenarios already in memory. Does not add individual P90 scores.")
                    if st.button("Evaluate hand-built lineup", key="nfl_handbuilt_eval"):
                        try:
                            from ai2_nfl_lineup import check_classic_lineup
                            wanted = [
                                ("QB", "C.J. Stroud"), ("RB", "Christian McCaffrey"),
                                ("RB", "Chuba Hubbard"), ("WR", "Puka Nacua"),
                                ("WR", "Ja'Marr Chase"), ("WR", "Jaylin Noel"),
                                ("TE", "Tyler Higbee"), ("TE", "Michael Mayer"),
                                ("DST", "Colts")]
                            roster = []
                            indexes = []
                            for pos, name in wanted:
                                matched = sim_players.index[
                                    sim_players["Name"].astype(str).str.casefold().eq(name.casefold())
                                    & sim_players["Position"].astype(str).str.upper().eq(pos)
                                ].tolist()
                                if len(matched) != 1:
                                    raise ValueError(f"Expected one simulated {pos} named {name}; found {len(matched)}.")
                                idx = matched[0]
                                indexes.append(sim_players.index.get_loc(idx))
                                roster.append(sim_players.loc[idx].to_dict())
                            errors = check_classic_lineup(roster, salary_floor=49600, salary_cap=50000)
                            if errors:
                                raise ValueError("; ".join(errors))
                            totals = np.asarray(sim_draws)[:, indexes].sum(axis=1)
                            summary = {
                                "Salary": int(sum(float(p["Salary"]) for p in roster)),
                                "Mean": round(float(totals.mean()), 2),
                                "Median": round(float(np.median(totals)), 2),
                                "P90": round(float(np.percentile(totals, 90)), 2),
                                "P99": round(float(np.percentile(totals, 99)), 2),
                                "Chance 142+": round(float(np.mean(totals >= 142) * 100), 2),
                                "Chance 160+": round(float(np.mean(totals >= 160) * 100), 2),
                                "Chance 180+": round(float(np.mean(totals >= 180) * 100), 2),
                                "Chance 200+": round(float(np.mean(totals >= 200) * 100), 2),
                                "Chance 214+": round(float(np.mean(totals >= 214) * 100), 2),
                            }
                            st.session_state["nfl_handbuilt_result"] = summary
                            st.session_state["nfl_handbuilt_scenarios"] = pd.DataFrame({
                                "scenario": np.arange(1, len(totals) + 1), "dk_points": totals})
                        except (ValueError, KeyError, IndexError, TypeError) as exc:
                            st.error(f"Could not score hand-built lineup: {exc}")
                    if st.session_state.get("nfl_handbuilt_result"):
                        st.dataframe(pd.DataFrame([st.session_state["nfl_handbuilt_result"]]), hide_index=True)
                        st.download_button("Download hand-built lineup scenario scores (CSV)",
                            st.session_state["nfl_handbuilt_scenarios"].to_csv(index=False),
                            file_name="TEAM_AI2_HANDBUILT_SCENARIOS.csv", mime="text/csv",
                            key="nfl_handbuilt_scenarios_download")
                        st.warning("Provisional historical-baseline simulation only; current player availability and forecast calibration remain unverified.")
                st.subheader("Simulation statistics")
                st.caption("10,000 shared historical-stat scenarios; model estimates, not validated current-week forecasts.")
                st.dataframe(lineup_report, hide_index=True)
                from ai2_nfl_export import slot_classic_lineup
                import csv
                import io
                named_buffer = io.StringIO()
                named_writer = csv.writer(named_buffer)
                named_writer.writerow(["Lineup", "QB", "RB1", "RB2", "WR1", "WR2", "WR3", "TE", "FLEX", "DST", "Salary", "Sim mean", "Sim P90"])
                for i, item in enumerate(st.session_state["nfl_real_preview_ranked"], 1):
                    named_writer.writerow([i] + [
                        str(p.get("Name") or "UNKNOWN") for p in slot_classic_lineup(item["candidate"]["players"])
                    ] + [item["candidate"]["salary"], round(item["simulated_mean"], 2), round(item["simulated_p90"], 2)])
                st.download_button("Download named lineup review (CSV)", named_buffer.getvalue(),
                    file_name="TEAM_AI2_NAMED_LINEUP_REVIEW.csv", mime="text/csv", key="nfl_named_lineup_download")
                st.download_button("Download player simulation stats (CSV)", player_report.to_csv(index=False),
                    file_name="TEAM_AI2_PLAYER_SIM_STATS.csv", mime="text/csv", key="nfl_player_sim_stats_download")
                st.download_button("Download lineup simulation stats (CSV)", lineup_report.to_csv(index=False),
                    file_name="TEAM_AI2_LINEUP_SIM_STATS.csv", mime="text/csv", key="nfl_lineup_sim_stats_download")
            # Sportsbook prop integration paused; prioritize DFS simulation and lineup validation.
            if st.session_state.get("nfl_real_preview_csv"):
                st.dataframe(st.session_state["nfl_real_preview_table"], hide_index=True)
                st.warning("PROVISIONAL: Historical inputs, unverified roles/injuries, incomplete DST prior. Review every player; do not enter these as finalized contest lineups.")
                flags = st.session_state.get("nfl_real_preview_injury_flags")
                if flags is not None and not flags.empty:
                    st.warning(f"{len(flags)} questionable/limited players appear in this portfolio. Confirm official status before entry.")
                    st.dataframe(flags, hide_index=True)

                st.download_button("Download REAL-player provisional portfolio (review only)",
                                   st.session_state["nfl_real_preview_csv"],
                                   file_name="TEAM_AI2_REAL_PLAYERS_PROVISIONAL.csv",
                                   mime="text/csv", key="nfl_real_preview_download")
            st.divider()
            st.subheader("Build NFL Classic Portfolio")
            st.caption("One-button target: upload a DraftKings salary slate, then build. Automated verified current-week projections are not yet available, so the engine will stop rather than create misleading picks.")
            st.caption("Uses saved DraftKings salaries, independently verified weekly projections, and observed historical player rates. Simulates football statistics before DraftKings scoring; no sportsbook inputs.")
            st.caption("Uses eligible weekly projections when available; historical rates alone do not verify current roles or injuries.")
            if st.button("Build lineups · run 10,000 simulations", key="nfl_run_full_sim"):
                try:
                    import pandas as pd
                    import numpy as np
                    from ai2_nfl_simulation_adapter import run_verified_stat_simulation
                    from ai2_nfl_sim_portfolio import select_simulated_portfolio
                    salaries = get_upload("NFL", "DraftKings salaries")
                    projections = get_upload("NFL", "Projections")
                    if not salaries or not projections:
                        raise ValueError("Save both DraftKings salaries and independently verified weekly projections in My Slate first.")
                    rates = st.session_state.get("nfl_public_rates")
                    # Cached rates from another target week can leak later results.
                    if st.session_state.get("nfl_public_rates_key") != (2026, 7):
                        rates = None
                    if rates is None or rates.empty:
                        # A Streamlit reboot clears session state. Restore historical
                        # rates from the public source when a verified slate is run,
                        # rather than forcing a separate research-button click.
                        from props_data import fetch_weekly, make_rates
                        history = fetch_weekly([2025, 2026])
                        rates = make_rates(history, 2026, 7)
                        if rates.empty:
                            raise ValueError("No pregame historical player rates were available.")
                        st.session_state["nfl_public_rates"] = rates
                        st.session_state["nfl_public_rates_key"] = (2026, 7)
                        st.session_state["nfl_public_rates_meta"] = {
                            "source": "nflverse weekly stats",
                            "target_season": 2026,
                            "target_week": 7,
                            "latest_observed_season": int(rates["latest_observed_season"].max()),
                            "latest_observed_week": int(rates.loc[
                                rates["latest_observed_season"].eq(2026),
                                "latest_observed_week"].max()) if rates["latest_observed_season"].eq(2026).any() else None,
                        }

                    rows, issues = inspect_saved_nfl_inputs(salaries, projections)
                    if issues:
                        raise ValueError("; ".join(issues))
                    eligible = eligible_nfl_rows(rows, **nfl_eligibility_kwargs)
                    if len(eligible) < 9:
                        raise ValueError("Too few independently verified, eligible players for a legal lineup.")
                    pool = pd.DataFrame(eligible)
                    if "optimizer_eligible" not in pool.columns:
                        pool["optimizer_eligible"] = True
                    players, draws, stat_draws = run_verified_stat_simulation(
                        pool, rates, n_sims=10000)
                    if draws.shape != (10000, len(players)) or not np.isfinite(draws).all():
                        raise ValueError("Simulation results are incomplete or nonfinite.")
                    candidates = build_classic_candidates(eligible, count=600, attempts=120000, max_exposure=1.0,
                        salary_floor=49600, **nfl_eligibility_kwargs)
                    if len(candidates) < 20:
                        raise ValueError(f"Only {len(candidates)} legal candidate lineups were found; 20 required.")
                    ranked = select_simulated_portfolio(
                        candidates, players, draws, count=20,
                        max_exposure=0.35, upside_share=0.25, **nfl_portfolio_kwargs)
                    if len(ranked) != 20:
                        raise ValueError("Simulation did not produce a complete 20-lineup portfolio.")
                    csv_data = export_classic_candidates([entry["candidate"] for entry in ranked])
                    st.session_state["nfl_research_players"] = players.copy()
                    st.session_state["nfl_research_draws"] = draws
                    st.session_state["nfl_candidates"] = candidates
                    st.session_state["nfl_sim_ranked_candidates"] = ranked
                    st.session_state["nfl_full_sim_export"] = csv_data
                    st.success("Completed 10,000 correlated football-stat scenarios and selected 20 simulation-ranked lineups.")
                except (ValueError, KeyError, TypeError, ImportError, IndexError) as exc:
                    st.session_state.pop("nfl_full_sim_export", None)
                    st.error(f"Build blocked (no unverified fallback): {exc}")
            if st.session_state.get("nfl_full_sim_export"):
                st.download_button(
                    "Download 20-lineup DraftKings roster CSV (review required)",
                    st.session_state["nfl_full_sim_export"],
                    file_name="team_ai2_nfl_simulated_20_review.csv",
                    mime="text/csv", key="nfl_full_sim_download")
                st.warning("Review current official player statuses, projections, contest slate, and entry IDs before using this experimental portfolio. Simulated results do not establish profitability.")
            st.divider()
            st.caption("Advanced research tools · historical-rate fetch, diagnostics, and manual simulations")

            with st.expander("Research lab · observed-stat simulation (not lineup export)", expanded=False):
                st.caption("Experimental game-level football simulation. Requires a verified pool CSV and observed historical-rate CSV. No betting-market fields are used, and this does not certify a slate.")
                lab_pool = st.file_uploader("Verified simulation pool CSV", type=["csv"], key="nfl_lab_pool")
                if lab_pool is not None:
                    with st.expander("Current-week availability screen · advisory only", expanded=False):
                        try:
                            import pandas as pd
                            from ai2_nfl_availability import availability_report
                            preview_pool = pd.read_csv(lab_pool)
                            screening = availability_report(preview_pool)
                            counts = screening["availability_reason"].value_counts()
                            st.caption("DK statuses are not official active-roster verification. All players still require current-week participation and opportunity checks.")
                            st.dataframe(screening[["Name", "TeamAbbrev", "Position", "availability_status", "availability_reason"]], hide_index=True)
                            st.caption(f"Rows screened: {len(screening)} · Reported unavailable: {int(screening['availability_gate'].eq('BLOCK').sum())}")
                        except (ValueError, KeyError, pd.errors.ParserError) as exc:
                            st.warning(f"Availability screening unavailable: {exc}")
                st.caption("Optional public-data helper: generate historical player rates automatically from nflverse. This does not verify the current-week roster, injuries, or opportunity.")
                with st.expander("Fetch public NFL historical rates", expanded=False):
                    history_season = st.number_input("Target season", min_value=2020, max_value=2030, value=2026, step=1, key="nfl_history_season")
                    history_week = st.number_input("Target week", min_value=1, max_value=22, value=7, step=1, key="nfl_history_week")
                    # Never silently reuse an earlier week when the controls change.
                    requested_history_key = (int(history_season), int(history_week))
                    if st.session_state.get("nfl_public_rates_key") != requested_history_key:
                        st.session_state.pop("nfl_public_rates", None)
                        st.session_state.pop("nfl_public_history", None)
                        st.session_state.pop("nfl_baseline_audit", None)
                        st.session_state.pop("nfl_baseline_audit_rows", None)
                        st.session_state.pop("nfl_dk_audit_rows", None)
                        st.session_state.pop("nfl_public_rates_meta", None)
                    if st.button("Fetch and build historical rates", key="nfl_fetch_rates"):
                        # Import pandas before the guarded fetch: the exception
                        # tuple references pd.errors.ParserError even if the
                        # optional props_data import fails.
                        import pandas as pd
                        try:
                            from props_data import fetch_weekly, make_rates
                            from datetime import datetime, timezone
                            history = fetch_weekly([int(history_season)-1, int(history_season)])
                            rate_frame = make_rates(history, int(history_season), int(history_week))
                            if rate_frame.empty:
                                raise ValueError("No observed player histories returned")
                            st.session_state["nfl_public_history"] = history.copy()
                            st.session_state["nfl_public_rates"] = rate_frame
                            st.session_state["nfl_public_rates_key"] = requested_history_key
                            st.session_state["nfl_public_rates_meta"] = {
                                "target": f"{history_season} Week {history_week}",
                                "fetched_utc": datetime.now(timezone.utc).isoformat(),
                                "players": len(rate_frame),
                            }
                        except (ValueError, KeyError, OSError, ImportError, pd.errors.ParserError) as exc:
                            st.session_state.pop("nfl_public_rates", None)
                            st.session_state.pop("nfl_public_history", None)
                            st.session_state.pop("nfl_public_rates_meta", None)
                            st.error(f"Public data retrieval failed: {exc}")
                    if "nfl_public_rates" in st.session_state:
                        meta = st.session_state.get("nfl_public_rates_meta") or {"target": f"{history_season} Week {history_week}", "fetched_utc": "not recorded", "players": len(st.session_state["nfl_public_rates"])}
                        st.success(f"Fetched {meta['players']} player baselines for {meta['target']} at {meta['fetched_utc']}")
                        st.caption("Source: nflverse stats_player public release; excludes target week and later. This is historical data, not certified projections.")
                        st.caption("Changing the target season or week invalidates previously fetched rates.")
                        st.download_button("Download observed rates CSV",
                                           st.session_state["nfl_public_rates"].to_csv(index=False).encode("utf-8"),
                                           file_name="nfl_observed_rates.csv", mime="text/csv")
                with st.expander("Historical walk-forward accuracy · observed statistics", expanded=False):
                    st.caption("Evaluate pregame weighted stat baselines against later observed games. This is NOT a DFS simulation backtest or proof of lineup profitability.")
                    if "nfl_public_history" not in st.session_state:
                        st.info("Fetch public historical rates above to enable this audit.")
                    elif int(history_week) <= 4:
                        st.info("Select target Week 5 or later for an observed Week 4+ backtest.")
                    elif st.button("Run historical baseline backtest", key="nfl_backtest_baselines"):
                        try:
                            from props_data import walkforward, walkforward_dk_offense
                            import pandas as pd
                            results = walkforward(
                                st.session_state["nfl_public_history"],
                                season=int(history_season),
                                first_week=4,
                                last_week=max(4, int(history_week) - 1),
                                window=8,
                            )
                            if results.empty:
                                st.warning("No eligible observed comparisons were available.")
                            else:
                                metrics = (results.groupby("stat", as_index=False)
                                           .agg(observations=("absolute_error", "size"),
                                                mean_absolute_error=("absolute_error", "mean"),
                                                mean_signed_error=("error", "mean")))
                                st.session_state["nfl_baseline_audit"] = metrics
                                st.session_state["nfl_baseline_audit_rows"] = results
                                dk_rows = walkforward_dk_offense(
                                    st.session_state["nfl_public_history"],
                                    season=int(history_season),
                                    first_week=4,
                                    last_week=int(history_week) - 1,
                                    window=8,
                                )
                                st.session_state["nfl_dk_audit_rows"] = dk_rows
                                from ai2_nfl_empirical_benchmark import walkforward_empirical_distribution
                                empirical = walkforward_empirical_distribution(
                                    st.session_state["nfl_public_history"],
                                    season=int(history_season),
                                    first_week=4,
                                    last_week=int(history_week) - 1,
                                    window=8, min_history=3)
                                st.session_state["nfl_empirical_audit_rows"] = empirical
                        except (ValueError, KeyError, TypeError) as exc:
                            st.error(f"Historical audit unavailable: {exc}")
                    if "nfl_baseline_audit" in st.session_state:
                        st.dataframe(st.session_state["nfl_baseline_audit"], use_container_width=True, hide_index=True)
                        dk_rows = st.session_state.get("nfl_dk_audit_rows")
                        if dk_rows is not None and not dk_rows.empty:
                            st.caption("Partial DraftKings offensive scoring only: no fumbles lost, return TDs or DST. Mean-stat bonus thresholds are a baseline, not simulation expectations.")
                            st.metric("Partial DK offensive mean absolute error",
                                      f"{dk_rows['absolute_error'].mean():.2f} points")
                            by_position = (dk_rows.groupby("position", as_index=False)
                                           .agg(player_games=("absolute_error", "size"),
                                                mean_absolute_error=("absolute_error", "mean"),
                                                signed_bias=("error", "mean")))
                            st.caption("Error by position; signed bias above zero means the baseline overpredicted.")
                            st.dataframe(by_position, use_container_width=True, hide_index=True)
                            st.caption(f"Evaluated {len(dk_rows):,} historical player-games")
                            st.download_button("Download partial DK scoring audit",
                                               dk_rows.to_csv(index=False).encode("utf-8"),
                                               file_name="nfl_partial_dk_walkforward.csv",
                                               mime="text/csv", key="nfl_download_dk_audit")
                        empirical = st.session_state.get("nfl_empirical_audit_rows")
                        if empirical is not None and not empirical.empty:
                            st.caption("Historical player-score distribution benchmark (minimum three previous games). This is an empirical benchmark, not the correlated simulator.")
                            st.metric("Empirical benchmark mean absolute error",
                                      f"{empirical['absolute_error'].mean():.2f} DK")
                            st.caption(f"Central 50% coverage: {empirical['covered_50'].mean():.1%} (target ~50%); central 80% coverage: {empirical['covered_80'].mean():.1%} (target ~80%); {len(empirical):,} player-games")
                            st.dataframe(
                                empirical.groupby("position", as_index=False)
                                .agg(player_games=("absolute_error", "size"),
                                     mean_absolute_error=("absolute_error", "mean"),
                                     central_80_coverage=("covered_80", "mean")),
                                use_container_width=True, hide_index=True)
                            st.download_button("Download empirical distribution benchmark",
                                               empirical.to_csv(index=False).encode("utf-8"),
                                               file_name="nfl_empirical_distribution_walkforward.csv",
                                               mime="text/csv", key="nfl_download_empirical_audit")
                        st.download_button("Download historical comparison rows",
                                           st.session_state["nfl_baseline_audit_rows"].to_csv(index=False).encode("utf-8"),
                                           file_name="nfl_baseline_walkforward.csv", mime="text/csv",
                                           key="nfl_download_baseline_audit")
                lab_rates = st.file_uploader("Observed player-rate CSV (optional when public rates fetched)", type=["csv"], key="nfl_lab_rates")
                lab_sims = st.selectbox("Simulation draws", [100, 1000, 10000], index=1, key="nfl_lab_sims")
                if st.button("Run research simulation", disabled=not (lab_pool and (lab_rates or "nfl_public_rates" in st.session_state)), key="nfl_lab_run"):
                    try:
                        import pandas as pd
                        from ai2_nfl_simulation_adapter import run_verified_stat_simulation
                        sim_pool = pd.read_csv(lab_pool)
                        sim_rates = pd.read_csv(lab_rates) if lab_rates else st.session_state["nfl_public_rates"].copy()
                        players, draws, metadata = run_verified_stat_simulation(
                            sim_pool, sim_rates, n_sims=int(lab_sims))
                        if draws.shape != (lab_sims, len(players)):
                            raise ValueError("Unexpected simulation matrix shape")
                        import numpy as np
                        if not np.isfinite(draws).all():
                            raise ValueError("Simulation contains nonfinite fantasy scores")
                        report = pd.DataFrame({
                            "Player": players["Name"].astype(str),
                            "Team": players["TeamAbbrev"].astype(str),
                            "Position": players["Position"].astype(str),
                            "Mean DK": draws.mean(axis=0).round(2),
                            "P90 DK": np.percentile(draws, 90, axis=0).round(2),
                        }).sort_values("Mean DK", ascending=False)
                        st.session_state.pop("nfl_distribution_diagnostics", None)
                        st.session_state.pop("nfl_distribution_summary", None)
                        st.session_state.pop("nfl_sim_ranked_candidates", None)
                        st.session_state["nfl_research_draws"] = draws
                        st.session_state["nfl_research_players"] = players.copy()
                        from datetime import datetime, timezone
                        st.session_state["nfl_research_run_utc"] = datetime.now(timezone.utc).isoformat()
                        st.session_state["nfl_research_report"] = report
                        st.success(f"Completed {lab_sims:,} experimental game-level draws. Not calibrated or authorized for contest entry.")
                    except (ValueError, KeyError, TypeError, ImportError, IndexError) as exc:
                        st.session_state.pop("nfl_research_report", None)
                        st.session_state.pop("nfl_research_draws", None)
                        st.session_state.pop("nfl_research_players", None)
                        st.error(f"Research simulation blocked: {exc}")
                if "nfl_research_draws" in st.session_state and st.session_state.get("nfl_candidates"):
                    with st.expander("Simulation-ranked NFL Classic portfolio · experimental", expanded=False):
                        st.caption("Ranks existing legal candidate lineups using shared correlated game draws. Requires simulated outcomes for every roster member including DST. This is not projected contest ROI.")
                        if st.button("Rank candidate portfolio by simulation", key="nfl_rank_sim_portfolio"):
                            try:
                                from ai2_nfl_sim_portfolio import select_simulated_portfolio
                                ranked = select_simulated_portfolio(
                                    st.session_state["nfl_candidates"],
                                    st.session_state["nfl_research_players"],
                                    st.session_state["nfl_research_draws"],
                                    count=st.session_state.get("nfl_candidate_count", 20),
                                    max_exposure=st.session_state.get("nfl_candidate_exposure", 35) / 100,
                                    upside_share=0.25, premium_count=min(5, st.session_state.get("nfl_candidate_count", 20)),
                                    **nfl_portfolio_kwargs)
                                st.session_state["nfl_sim_ranked_candidates"] = ranked
                            except (ValueError, KeyError, TypeError) as exc:
                                st.session_state.pop("nfl_sim_ranked_candidates", None)
                                st.error(f"Simulation ranking blocked: {exc}")
                        ranked = st.session_state.get("nfl_sim_ranked_candidates")
                        if ranked:
                            st.dataframe(pd.DataFrame([dict(contest=x["contest_tier"], p90_per_1000=x["p90_per_1000"], role=x["portfolio_role"],
                                mean=round(x["simulated_mean"], 2),
                                p90=round(x["simulated_p90"], 2),
                                p99=round(x["simulated_p99"], 2))
                                for x in ranked]), use_container_width=True, hide_index=True)
                            st.caption(f"Selected {len(ranked)} lineups under eligibility and exposure requirements.")
                            with st.expander("Why was each player selected?", expanded=False):
                                for j, item in enumerate(ranked, 1):
                                    st.write(f"Lineup {j} | {item['contest_tier']} | P90 {item['simulated_p90']:.2f} | P99 {item['simulated_p99']:.2f} | P90/$1K {item['p90_per_1000']:.2f}")
                                    st.caption(item["selection_explanation"]["contest_assignment"] + "; " + item["selection_explanation"]["qb_stack_note"])
                                    for p in item["candidate"]["players"]:
                                        evidence = item["selection_explanation"]["player_opportunity_evidence"][str(p["ID"])]
                                        st.write(f"{p.get('Position')} {p.get('Name', p['ID'])}: {evidence}")
                            st.download_button("Download simulation-ranked DraftKings CSV",
                                export_classic_candidates([x["candidate"] for x in ranked]),
                                file_name="nfl_simulation_ranked_candidates.csv",
                                mime="text/csv", key="nfl_sim_ranked_export")
                if "nfl_research_report" in st.session_state:
                    st.dataframe(st.session_state["nfl_research_report"], use_container_width=True, hide_index=True)
                    with st.expander("Postgame simulation distribution audit", expanded=False):
                        st.caption("After games finish, upload observed DraftKings points for this exact slate. CSV columns: ID, actual_dk; optional game labels are checked when provided on both sides. This does not validate an independent historical holdout unless inputs were frozen before kickoff.")
                        st.caption(f"Simulation generated (UTC): {st.session_state.get('nfl_research_run_utc', 'unknown')}. Record this timestamp with the slate and model version before kickoff.")
                        actual_upload = st.file_uploader("Observed DK scores CSV", type=["csv"], key="nfl_research_actuals")
                        if st.button("Evaluate simulated distribution", disabled=actual_upload is None, key="nfl_evaluate_distribution"):
                            try:
                                import pandas as pd
                                from ai2_nfl_distribution_audit import distribution_diagnostics, distribution_summary
                                observations = pd.read_csv(actual_upload, dtype={"ID": str})
                                diagnostics = distribution_diagnostics(
                                    st.session_state["nfl_research_players"],
                                    st.session_state["nfl_research_draws"], observations)
                                summary = distribution_summary(diagnostics)
                                st.session_state["nfl_distribution_diagnostics"] = diagnostics
                                st.session_state["nfl_distribution_summary"] = summary
                            except (ValueError, KeyError, TypeError, ImportError) as exc:
                                st.session_state.pop("nfl_distribution_diagnostics", None)
                                st.session_state.pop("nfl_distribution_summary", None)
                                st.error(f"Distribution audit blocked: {exc}")
                        if "nfl_distribution_summary" in st.session_state:
                            summary = st.session_state["nfl_distribution_summary"]
                            st.metric("Mean absolute error", f"{summary['mean_absolute_error']:.2f} DK")
                            st.caption(f"Central 50% interval coverage: {summary['central_50_coverage']:.1%} (target ~50%); central 80% coverage: {summary['central_80_coverage']:.1%} (target ~80%); {summary['players']} players")
                            st.dataframe(st.session_state["nfl_distribution_diagnostics"], use_container_width=True, hide_index=True)
                            st.download_button("Download distribution audit",
                                               st.session_state["nfl_distribution_diagnostics"].to_csv(index=False).encode("utf-8"),
                                               file_name="nfl_distribution_audit.csv", mime="text/csv",
                                               key="nfl_distribution_download")
                st.warning("Research only. No lineup construction or DraftKings entry export from these draws.")
            st.divider()
            st.subheader("Advanced · candidate diagnostics")
            st.caption("Projection-ranked legal candidates, NOT correlated simulations or validated contest-ROI predictions. No sportsbook inputs.")
            st.info("Save independent weekly projections and DK salaries. Low-cost WR/RB require verified opportunity plus numeric projected_targets/recent_targets_per_game/route_participation, or projected_touches/recent_touches_per_game/snap_share; a documented verified injury role is an alternative. Unknown evidence is rejected. All metrics must be independently verified.")
            lineup_count = st.slider("Candidate lineups", 1, 20, 15, key="nfl_candidate_count")
            exposure_limit = st.slider("Maximum player exposure", 20, 100, 35, 5, key="nfl_candidate_exposure")
            if st.button("Build NFL Classic candidates", key="nfl_build_candidates"):
                try:
                    salaries = get_upload("NFL", "DraftKings salaries")
                    projections = get_upload("NFL", "Projections")
                    rows, issues = inspect_saved_nfl_inputs(salaries, projections)
                    if issues:
                        raise ValueError("; ".join(issues))
                    eligible = eligible_nfl_rows(rows, **nfl_eligibility_kwargs)
                    if len(eligible) < 9:
                        raise ValueError("Insufficient verified eligible players. Check weekly projections, opportunity flags, and injuries.")
                    candidates = build_classic_candidates(eligible, count=120,
                                                          max_exposure=1.0)
                    st.session_state.pop("nfl_candidates", None)
                    if not candidates:
                        st.warning("No legal candidates found within the search budget. This does not prove the slate is infeasible.")
                    else:
                        st.session_state["nfl_candidates"] = candidates
                        st.session_state.pop("nfl_sim_ranked_candidates", None)
                        fingerprint = slate_fingerprint(salaries, projections)
                        save_portfolio(DATA_DIR, fingerprint, candidates)
                        st.success(f"Built {len(candidates)} legal projection-ranked candidates for portfolio selection.")
                        if len(candidates) < lineup_count:
                            st.warning(f"Only {len(candidates)} candidate lineups found; requested portfolio size is {lineup_count}.")
                except (ValueError, KeyError, TypeError) as exc:
                    st.session_state.pop("nfl_candidates", None)
                    st.error(f"Build blocked: {exc}")
            saved_salary_file = get_upload("NFL", "DraftKings salaries")
            saved_projection_file = get_upload("NFL", "Projections")
            candidates = []
            if saved_salary_file and saved_projection_file:
                current_fingerprint = slate_fingerprint(saved_salary_file, saved_projection_file)
                latest = load_latest_portfolio(DATA_DIR, current_fingerprint)
                if latest:
                    candidates = latest["candidates"]
                    st.session_state["nfl_candidates"] = candidates
                    st.caption(f"Saved candidate portfolio #{latest['id']} · {latest['created_at']} · matches current uploaded slate")
            if candidates:
                summary = [{"Lineup": i + 1, "Projected DK points": x["projected_points"],
                            "Salary": x["salary"],
                            "Players": ", ".join(str(p.get("Name", p["ID"])) for p in x["players"])}
                           for i, x in enumerate(candidates)]
                st.dataframe(summary, use_container_width=True, hide_index=True)
                st.download_button("Download candidate review JSON",
                                   json.dumps(summary, indent=2), file_name="nfl_candidate_review.json",
                                   mime="application/json")
                try:
                    candidate_csv = export_classic_candidates(candidates)
                    st.download_button("Download DraftKings roster-slot candidate CSV (review only)",
                                       candidate_csv, file_name="nfl_classic_candidates_review.csv",
                                       mime="text/csv", key="nfl_review_roster_csv")
                except (ValueError, KeyError, TypeError) as exc:
                    st.error(f"Candidate export blocked: {exc}")
                st.warning("Review only: roster-slot CSV is NOT a validated DraftKings contest-entry upload. Confirm slate, statuses, ID mapping, entry template, and model quality before any use.")
    with tab_market:
        st.subheader("Market Intelligence · post-simulation only")
        st.caption("Independent simulation first. This screen never changes projections, reruns the model, or authorizes betting.")
        if sport not in ("NFL", "NBA"):
            st.info("Player-prop comparisons are currently planned for NFL and NBA.")
        else:
            st.info("Research preview: load a frozen simulation JSON with its SHA-256 digest, then compare post-freeze props. Live provider integration is not yet certified.")
            frozen_upload = st.file_uploader("Frozen simulation JSON", type=["json"], key=f"market_frozen_{sport}")
            props_upload = st.file_uploader("Post-freeze market props JSON", type=["json"], key=f"market_props_{sport}")
            identity_upload = st.file_uploader("Verified athlete identity map (optional CSV)", type=["csv"], key=f"market_ids_{sport}")
            if identity_upload:
                try:
                    mapping = parse_identity_csv(identity_upload.getvalue())
                    st.success(f"Loaded {len(mapping)} explicit event-scoped athlete mappings.")
                    st.caption("Mappings are for provider matching only. This preview still requires normalized prop JSON.")
                except ValueError as exc:
                    st.error(f"Identity mapping rejected: {exc}")
            st.caption("Live retrieval requires PARLAY_API_KEY in Streamlit secrets or the server environment. Credentials are never entered in the app.")
            live_mode = st.checkbox("Retrieve provider props after freeze (experimental)", key=f"market_live_{sport}")
            if live_mode:
                st.warning("Experimental: the provider response schema has not been validated against a live authenticated response. Missing or invalid data will block comparison.")
            threshold = st.slider("Flag probability difference (percentage points)", 5, 50, 15, 5, key=f"market_gap_{sport}")
            if st.button("Compare frozen simulation to props", disabled=not (frozen_upload and (live_mode or props_upload) and (not live_mode or identity_upload)), key=f"market_compare_{sport}"):
                try:
                    frozen_data = json.loads(frozen_upload.getvalue().decode("utf-8"))
                    if not isinstance(frozen_data, dict):
                        raise ValueError("Expected a simulation object")
                    frozen = freeze_simulation(frozen_data["run_id"], frozen_data["observations"], frozen_data["frozen_at"])
                    supplied_digest = frozen_data.get("digest")
                    if not supplied_digest or supplied_digest != frozen.digest:
                        raise ValueError("A matching frozen simulation digest is required; arbitrary uploaded samples cannot be treated as a verified freeze")
                    if live_mode:
                        mapping = parse_identity_csv(identity_upload.getvalue())
                        api_key = os.environ.get("PARLAY_API_KEY", "")
                        if not api_key:
                            try:
                                api_key = st.secrets.get("PARLAY_API_KEY", "")
                            except FileNotFoundError:
                                api_key = ""
                        if not api_key:
                            raise ValueError("PARLAY_API_KEY is not configured on the server")
                        props_data = retrieve_market_props(frozen, sport=sport, api_key=api_key, identity_map=mapping)
                    else:
                        props_data = json.loads(props_upload.getvalue().decode("utf-8"))
                    if not isinstance(props_data, list):
                        raise ValueError("Expected a list of prop records")
                    findings = compare_frozen_to_props(frozen, props_data, min_gap=threshold / 100)
                    st.success(f"Compared frozen run {frozen.run_id} · {len(props_data)} matched prop records · {len(findings)} review flags")
                    st.caption(f"Simulation fingerprint: {frozen.digest}")
                    if findings:
                        st.dataframe(findings, use_container_width=True)
                        st.download_button("Download review flags (JSON)", json.dumps(findings, indent=2),
                                           file_name=f"{sport.lower()}_market_review.json", mime="application/json")
                    else:
                        st.info("No qualifying discrepancies. Confirm player IDs, periods, timestamps and quote freshness if matches were expected.")
                except (ValueError, KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError, OSError) as exc:
                    st.error(f"Comparison blocked: {exc}")
    with tab_results:
        st.info("Saved portfolios, bets and post-event audits will appear here.")
    with tab_health:
        st.subheader("Deployed build identity")
        st.write("Expected repository:", _LIVE_BUILD["repo"])
        st.write("Expected branch:", _LIVE_BUILD["branch"])
        st.write("Entry point:", _LIVE_BUILD["entrypoint"])
        st.code(_LIVE_BUILD["fingerprint"], language=None)
        st.caption("Git commit: " + _LIVE_BUILD["git_commit"] +
                   ". This fingerprint hashes deployed files; check Streamlit "
                   "deployment settings to verify the source branch.")
        st.error("Engine status: NOT CONNECTED")
        if sport == "NFL":
            st.subheader("NFL quality gate (diagnostic only)")
            st.caption("Fail-closed policy: legacy DK PPG fallbacks and unverified roles cannot pass. No simulation or export is enabled.")
            saved_salaries = get_upload("NFL", "DraftKings salaries")
            if saved_salaries:
                st.info("A salary slate is saved, but salaries alone do not establish current-week projections or opportunity.")
            else:
                st.warning("No NFL salary slate saved.")
            saved_projections = get_upload("NFL", "Projections")
            try:
                rows, issues = inspect_saved_nfl_inputs(saved_salaries, saved_projections)
            except ValueError as exc:
                rows, issues = [], [str(exc)]
            for issue in issues:
                st.warning(issue)
            eligible_rows = eligible_nfl_rows(rows, **nfl_eligibility_kwargs)
            feasibility = find_classic_lineup(eligible_rows)
            st.write(f"Lineup feasibility: {feasibility.reason} ({feasibility.examined:,} checked)")
            check = validate_pool(rows, source_fresh=False,
                                  historical_validation_passed=False,
                                  lineup_feasibility_passed=feasibility.feasible is True)
            st.write(f"Verified eligible players: {check.eligible_count}")
            for reason in check.reasons:
                st.write("• " + reason)
        st.write("Release policy: no real-money export until data freshness, role/opportunity checks, lineup legality, and historical validation pass.")
