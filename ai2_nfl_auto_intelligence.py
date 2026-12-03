"""Automatic pregame research from DraftKings salaries and observed NFL sources.

Collects independently sourced pregame history and explicit NFL game statuses.
Historical averages are not quietly certified as current-week forecasts.
"""
from ai2_nfl_inputs import parse_csv_payload
from ai2_nfl_auto_baselines import build_historical_baselines
from ai2_nfl_official_injuries import fetch_official_injury_statuses, match_injury_statuses
from props_data import fetch_weekly, make_rates
from ai2_nfl_workload import redistribute_opportunities
from ai2_nfl_matchup_diagnostics import defensive_allowance
from ai2_nfl_opponent_relative import opponent_relative_profiles
from ai2_nfl_defense_components import defense_component_profiles
from ai2_nfl_role_matchups import defense_role_profiles, slate_role_report
from ai2_nfl_role_defense_engine import role_channel_profiles
from ai2_nfl_input_integrity import player_role_trends
from ai2_nfl_pregame_consistency import build_pregame_role_evidence
from ai2_nfl_team_environment import predict_team_environment
from ai2_nfl_snap_roles import fetch_snap_counts, predict_snap_roles
from ai2_nfl_injury_context import official_off_slate_out, estimate_injury_presence
from ai2_nfl_roster_status import fetch_weekly_roster, reserve_players_for_slate
from ai2_nfl_auto_baselines import _norm_name
from ai2_nfl_matchups import canonical_team
import pandas as pd

UNAVAILABLE = frozenset({"OUT", "O", "IR", "INACTIVE", "SUSPENDED", "PUP", "NFI", "DOUBTFUL", "D"})

def collect_automatic_baselines(salaries, season, week, *, history=None, injury_fetcher=None,
                                snap_history=None, snap_fetcher=None,
                                roster_history=None, roster_fetcher=None, draft_redzone=False):
    salary_rows = parse_csv_payload(salaries[1])
    if not salary_rows:
        raise ValueError("Salary slate contains no players")
    history = fetch_weekly([season - 1, season]) if history is None else history
    baseline = build_historical_baselines(salary_rows, history, season, week)
    redzone_profiles=None
    redzone_issue=None
    if draft_redzone:
        try:
            from ai2_nfl_live_redzone import load_draft_redzone
            redzone_profiles=load_draft_redzone(history,season,week)
        except Exception as exc:
            redzone_issue=f"{type(exc).__name__}: {exc}"
    fetcher = injury_fetcher or fetch_official_injury_statuses
    overrides = {}
    injury_meta = {"source": "unavailable", "checked_utc": None}
    injury_issue = None
    try:
        official, injury_meta = fetcher()
        overrides = match_injury_statuses(salary_rows, official)
    except (ValueError, OSError, TimeoutError) as exc:
        injury_issue = str(exc)
    baseline = baseline.copy()
    baseline["official_game_status"] = baseline["ID"].astype(str).map(overrides).astype("string").fillna("")
    baseline["current_status"] = baseline["official_game_status"].where(
        baseline["official_game_status"].ne(""),
        baseline["DK Status"].fillna("").astype(str).str.upper().str.strip())
    baseline["excluded_for_status"] = baseline["current_status"].isin(UNAVAILABLE)
    baseline["requires_injury_review"] = baseline["current_status"].isin({"QUESTIONABLE", "Q"})
    baseline["model_candidate"] = (baseline["match_status"].eq("matched")
                                   & ~baseline["excluded_for_status"]
                                   & ~baseline["requires_injury_review"])
    rates = make_rates(history, season, week)
    context_rates, context_audit, context_issue = None, [], None
    # Only explicitly requested experimental draft mode activates context.
    if draft_redzone:
        try:
            from props_matchup import fetch_schedule
            from ai2_nfl_context_rates import contextual_rates
            context_rates, context_audit = contextual_rates(
                rates, history, fetch_schedule(), salary_rows, season, week)
            if not context_audit:
                context_issue = "No sufficiently supported venue/context player rates"
        except (OSError, ValueError, KeyError, TypeError, TimeoutError) as exc:
            context_issue = f"{type(exc).__name__}: {exc}"
    team_environment = predict_team_environment(history, season, week)
    snap_profiles = {}
    snap_issue = None
    try:
        if snap_history is None:
            fetch_snap = snap_fetcher or fetch_snap_counts
            snap_history = fetch_snap([season])
        snap_profiles = predict_snap_roles(
            history, snap_history, season, week, team_environment=team_environment)
    except (OSError, ValueError, TypeError, KeyError, TimeoutError) as exc:
        # Don't pretend historical targets were adjusted when the snap source
        # is unreachable. Keep the old scoring path, and disclose the reason.
        snap_issue = str(exc)
    # Observable pregame usage changes must be visible in the review, not
    # silently confused with independent current-week role verification.
    role_trends = player_role_trends(history, salary_rows, season, week)
    # This runs BEFORE the simulation and before any candidate-generation.
    # Only source games preceding the slate are considered; no Sunday result
    # can promote an unreliable cheap player after the fact.
    pregame_role_evidence = build_pregame_role_evidence(
        history, salary_rows, season, week)
    statuses = {(str(row["Name"]), str(row.get("Team", ""))): str(row["current_status"])
                for _, row in baseline.iterrows()}
    adjusted_rates, opportunity_changes = redistribute_opportunities(rates, statuses)
    # Official OUT reports can identify a teammate who is missing from the
    # DraftKings salary file; never infer IR or OUT merely from that absence.
    off_slate_out = official_off_slate_out(
        injury_meta.get("practice_rows") or [], salary_rows, rates)
    reserve_issue = None
    reserve_out = []
    reserve_priced = []
    try:
        if roster_history is None:
            roster_history = (roster_fetcher or fetch_weekly_roster)(season)
        if not isinstance(roster_history, pd.DataFrame) or not {
                "season","week"}.issubset(roster_history.columns):
            raise ValueError("Unverified weekly roster snapshot; no reserve exclusions assumed")
        current = roster_history[
            (pd.to_numeric(roster_history["season"], errors="coerce").eq(season)) &
            (pd.to_numeric(roster_history["week"], errors="coerce").eq(week))]
        if current.empty:
            available = pd.to_numeric(
                roster_history.loc[pd.to_numeric(roster_history["season"],
                     errors="coerce").eq(season),"week"],errors="coerce")
            latest = (int(available.max()) if not available.empty and
                      pd.notna(available.max()) else "none")
            raise ValueError(
                f"Target-week {season} W{week} roster not published; latest W{latest}. "
                "IR status for off-slate players cannot be assumed from prior weeks")
        _, reserve_priced, reserve_out = reserve_players_for_slate(
            roster_history, salary_rows, rates, season, week)
    except (OSError, ValueError, TypeError, KeyError, TimeoutError) as exc:
        reserve_issue = str(exc)
    if reserve_priced:
        priced_keys = {
            (_norm_name(row["player"]),canonical_team(row["team"])): row
            for row in reserve_priced}
        baseline["roster_reserve_status"] = [
            str(priced_keys.get((_norm_name(row["Name"]),
                                 canonical_team(row["Team"])),{}).get(
                                 "roster_status") or "")
            for _,row in baseline.iterrows()]
        is_reserve=baseline["roster_reserve_status"].ne("")
        baseline.loc[is_reserve,"current_status"]="IR"
        baseline.loc[is_reserve,"excluded_for_status"]=True
        baseline.loc[is_reserve,"requires_injury_review"]=False
        baseline.loc[is_reserve,"model_candidate"]=False
        # The research-only opportunity baseline and actual simulator
        # eligibility must see precisely the SAME injured statuses.
        statuses = {
            (str(row["Name"]),str(row["Team"])):str(row["current_status"])
            for _,row in baseline.iterrows()}
        adjusted_rates, opportunity_changes = redistribute_opportunities(rates,statuses)
    # Two real source feeds may report the SAME unavailable teammate.
    # Deduplicate before conditioning or redistributing his workload.
    out_keys = {(str(x["player"]).casefold(),str(x["team"])) for x in off_slate_out}
    for x in reserve_out:
        k = (str(x["player"]).casefold(),str(x["team"]))
        if k not in out_keys:
            off_slate_out.append(x)
            out_keys.add(k)
    recorded_out = [
        {"player": row["Name"], "team": row["Team"]}
        for _, row in baseline.iterrows()
        if bool(row["excluded_for_status"]) and
           str(row["Position"]).upper() in {"QB","RB","WR","TE"}
    ]
    injury_presence, injury_context_report = estimate_injury_presence(
        history, recorded_out + off_slate_out, season, week)
    opponent_issue = None
    try:
        # Every game used here predates the target slate week.
        opponent_allowances = defensive_allowance(history, season, week)
    except (KeyError, ValueError, TypeError) as exc:
        # Missing data must be neutral, never silently fabricated.
        opponent_allowances = pd.DataFrame(columns=[
            "defense", "position", "multiplier", "player_game_observations"])
        opponent_issue = str(exc)
    # Talent-adjusted opponent residuals are a NEW research diagnostic.
    # They use prior same-player games, not a raw points-allowed index.
    # Keep them out of the scoring simulator until independent validation.
    relative_issue = None
    try:
        relative_opponent = opponent_relative_profiles(
            history, season, week)
    except (KeyError, ValueError, TypeError) as exc:
        relative_opponent = pd.DataFrame()
        relative_issue = str(exc)
    component_issue = None
    try:
        component_profiles = defense_component_profiles(
            history, season, week)
    except (KeyError, ValueError, TypeError) as exc:
        component_profiles = pd.DataFrame()
        component_issue = str(exc)
    role_matchup_issue = None
    role_stat_issue = None
    role_stat_profiles = pd.DataFrame()
    try:
        role_stat_profiles, _ = role_channel_profiles(
            history, season, week)
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        # Explicit non-application: a failed history/role join is NOT proof
        # of a favorable defensive matchup.
        role_stat_issue = str(exc)
    try:
        # Position/usage-role matchup history, strictly prior games. Research
        # only: no automatic model boost until independent holdout improves.
        role_profiles, role_matchup_details = defense_role_profiles(
            history, season, week)
        role_matchup_slate = slate_role_report(
            salary_rows, history, season, week, role_profiles,
            official_status_by_id={
                str(x["ID"]): str(x.get("current_status", "") or "")
                for x in baseline.to_dict("records")})
    except (KeyError, ValueError, TypeError) as exc:
        role_profiles = pd.DataFrame()
        role_matchup_details = pd.DataFrame()
        role_matchup_slate = []
        role_matchup_issue = str(exc)
    missing = baseline[baseline["match_status"].ne("matched")]
    blockers = ["Workload redistribution is estimated from observed rates, not validated against current depth charts",
                "Independent DST projections not yet connected",
                "Historical rates are not a verified current-week role forecast"]
    if injury_issue:
        blockers.append("Official NFL injury feed unavailable: " + injury_issue)
    return {
        "players": baseline, "raw_rates": rates, "adjusted_rates": adjusted_rates,
        "context_rates":context_rates,"context_rate_audit":context_audit,"context_rate_issue":context_issue,
        "draft_redzone_profiles":redzone_profiles,"draft_redzone_issue":redzone_issue,
        "opponent_allowances": opponent_allowances, "opponent_history_issue": opponent_issue,
        "opponent_relative_profiles": relative_opponent,
        "opponent_relative_issue": relative_issue,
        "opponent_component_profiles": component_profiles,
        "opponent_component_issue": component_issue,
        "opponent_role_profiles": role_profiles,
        "opponent_role_details": role_matchup_details,
        "opponent_role_slate": role_matchup_slate,
        "opponent_role_issue": role_matchup_issue,
        "opponent_role_stat_profiles": role_stat_profiles,
        "opponent_role_stat_issue": role_stat_issue,
        "opportunity_changes": opportunity_changes, "role_trends": role_trends,
        "pregame_role_evidence": pregame_role_evidence,
        "team_environment": team_environment,
        "snap_profiles": snap_profiles,
        "snap_issue": snap_issue,
        "injury_presence": injury_presence,
        "injury_context_report": injury_context_report,
        "confirmed_off_slate_out": off_slate_out,
        "confirmed_priced_reserve_out": reserve_priced,
        "reserve_status_issue": reserve_issue,
        "reserve_source": "nflverse weekly roster; target-week explicit RES/IR/PUP/NFI",
        "source": "nflverse historical stats and NFL official game designations",
        "target_season": season, "target_week": week,
        "matched_count": int(baseline["match_status"].eq("matched").sum()),
        "candidate_count": int(baseline["model_candidate"].sum()),
        "excluded_count": int(baseline["excluded_for_status"].sum()),
        "questionable_count": int(baseline["requires_injury_review"].sum()),
        "missing_count": len(missing), "missing_examples": missing["Name"].astype(str).head(6).tolist(),
        "injury_meta": injury_meta, "release_ready": False, "blockers": blockers,
    }
