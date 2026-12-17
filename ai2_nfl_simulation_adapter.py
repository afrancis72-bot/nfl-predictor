"""Fail-closed adapter for the legacy stat-driven NFL simulation engine.

This adapter deliberately does not synthesize missing player rates, certify user
flags, or use sportsbook fields. It is not a complete weekly data pipeline.
"""
import pandas as pd
import numpy as np
from dfs_stats_engine import simulate_stat_driven_dfs
from ai2_nfl_role_defense_engine import apply_role_defense_to_rates

REQUIRED_POOL = {"ID", "Name", "Position", "TeamAbbrev", "Salary", "game", "proj", "optimizer_eligible"}
REQUIRED_RATES = {"player", "team", "position", "games_played", "pass_attempts_pg",
                  "carries_pg", "targets_pg"}


def run_verified_stat_simulation(pool, rates, *, n_sims=10000, seed=20261022, out_players=None,
                                 team_environment=None, snap_profiles=None, injury_presence=None,
                                 defense_profiles=None, defense_weight=0.,
                                 role_defense_profiles=None,
                                 role_defense_assignments=None,
                                 role_defense_strength=0.,
                                 role_defense_target_season=None,
                                 role_defense_target_week=None,
                                 redzone_profiles=None, redzone_strength=0.,
                                 redzone_target_season=None, redzone_target_week=None,
                                 football_only_players=None,
                                 football_universe_target_season=None,
                                 football_universe_target_week=None,
                                 football_availability_snapshots=None,
                                 football_availability_as_of_utc=None,
                                 draft_personnel=False, market_game_totals=None,
                                 market_weight=0., historical_target_profiles=None,
                                 historical_target_strength=0., historical_carry_profiles=None,
                                 historical_carry_strength=0., historical_target_season=None,
                                 historical_target_week=None, historical_target_positions=('WR',),
                                 learned_workload_factors=None, explosive_profiles=None,
                                 explosive_target_season=None, explosive_target_week=None):
    """Run the existing game-level engine only on explicitly verified inputs.

    Returns the engine's (players, points matrix, stat draws) without marking
    any lineup or prediction as calibrated, profitable, or release-ready.
    """
    if not isinstance(pool, pd.DataFrame) or not isinstance(rates, pd.DataFrame):
        raise ValueError("Pool and historical rates must be DataFrames")
    missing_pool = REQUIRED_POOL - set(pool.columns)
    missing_rates = REQUIRED_RATES - set(rates.columns)
    if missing_pool or missing_rates:
        raise ValueError(f"Missing pool columns: {sorted(missing_pool)}; "
                         f"missing rate columns: {sorted(missing_rates)}")
    if isinstance(n_sims, bool) or not isinstance(n_sims, int):
        raise ValueError("Simulation count must be an integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Random seed must be an integer")
    if not 100 <= n_sims <= 100000:
        raise ValueError("Simulation count must be 100–100,000")
    if pool.empty or rates.empty:
        raise ValueError("Verified slate and historical rates must be nonempty")
    if not {"weekly_projection_valid", "opportunity_verified"}.issubset(pool.columns):
        raise ValueError("Independent projection and opportunity verification flags are required")
    active = pool[pool["optimizer_eligible"].eq(True)].copy()
    if active.empty or not (active["weekly_projection_valid"].eq(True)
                           & active["opportunity_verified"].eq(True)).all():
        raise ValueError("Every eligible player must have independently verified weekly inputs")
    # A malformed slate must never reach the statistical engine. Its QB
    # selection and lineup ordering depend on finite, positive projections.
    salary = pd.to_numeric(active["Salary"], errors="coerce")
    projection = pd.to_numeric(active["proj"], errors="coerce")
    if (not np.isfinite(salary.to_numpy(dtype=float)).all()
            or not salary.gt(0).all()):
        raise ValueError("Every eligible player requires a positive finite DraftKings salary")
    if (not np.isfinite(projection.to_numpy(dtype=float)).all()
            or not projection.gt(0).all()):
        raise ValueError("Every eligible player requires a positive finite independent projection")
    if not active["Position"].astype(str).str.upper().isin(
            ("QB", "RB", "WR", "TE", "DST")).all():
        raise ValueError("Unsupported NFL roster position")
    if active["ID"].isna().any() or active["ID"].astype(str).str.strip().eq("").any():
        raise ValueError("Every eligible player needs a nonempty DraftKings ID")
    if active["Name"].isna().any() or active["Name"].astype(str).str.strip().eq("").any():
        raise ValueError("Every eligible player needs a nonempty name")
    if active["TeamAbbrev"].isna().any() or active["TeamAbbrev"].astype(str).str.strip().eq("").any():
        raise ValueError("Every eligible player needs a team")
    if active["ID"].astype(str).duplicated().any():
        raise ValueError("Duplicate DraftKings player IDs")
    if active["game"].isna().any() or not active["game"].astype(str).str.contains("@", regex=False).all():
        raise ValueError("Every eligible player needs an explicit scheduled matchup")
    # The legacy engine silently skips games unless both teams are represented.
    # Reject such a slate before a partial zero-point matrix reaches the UI.
    for matchup, group in active.groupby("game"):
        sides = str(matchup).split()[0].split("@")
        if len(sides) != 2 or not all(sides):
            raise ValueError(f"Invalid matchup format: {matchup}")
        from dfs_stats_engine import _team
        expected = {_team(side) for side in sides}
        observed = {_team(team) for team in group["TeamAbbrev"].astype(str)}
        if observed != expected:
            raise ValueError(f"Incomplete matchup {matchup}: expected {sorted(expected)}, "
                             f"found {sorted(observed)}")
    # A role proxy is not observed player history; reject rather than invent
    # enough opportunity to make a depth player appear playable.
    if "source" not in rates.columns:
        raise ValueError("Historical rate provenance/source is required")
    # Only explicitly observed histories can be treated as verified inputs.
    # Arbitrary labels or missing observation counts are not proof of history.
    source = rates["source"].astype("string").str.strip()
    if source.isna().any() or source.eq("").any():
        raise ValueError("Historical source provenance must be nonempty")
    games = pd.to_numeric(rates["games_played"], errors="coerce")
    if games.isna().any() or not games.between(1, 25).all():
        raise ValueError("Historical games_played must be observed and between 1 and 25")
    # nflverse leaves inapplicable opportunity columns null (for example,
    # pass attempts for wide receivers). Do not reject legitimate observations
    # or silently convert missing *applicable* opportunity into zero.
    required_by_position = {
        "QB": ("pass_attempts_pg",),
        "RB": ("carries_pg", "targets_pg"),
        "WR": ("targets_pg",),
        "TE": ("targets_pg",),
    }
    positions = rates["position"].astype(str).str.upper().str.strip()
    for field in ("pass_attempts_pg", "carries_pg", "targets_pg"):
        values = pd.to_numeric(rates[field], errors="coerce")
        applicable = positions.map(lambda pos: field in required_by_position.get(pos, ()))
        if ((applicable & values.isna()) | (values.notna() & ~values.between(0, 100))).any():
            raise ValueError(f"Invalid historical opportunity rate: {field}")
    if rates["source"].astype(str).str.contains("ROLE_PROXY", case=False).any():
        raise ValueError("Unverified role-proxy rates are not eligible for official simulation")
    if team_environment is not None:
        if not isinstance(team_environment, dict):
            raise ValueError("Team environment must be an observed source dictionary")
        for team, profile in team_environment.items():
            if not isinstance(profile, dict) or not str(profile.get("source") or "").startswith("nflverse"):
                raise ValueError("Team environment requires actual nflverse source evidence")
            plays = float(profile.get("expected_plays", float("nan")))
            attempts = float(profile.get("expected_pass_attempts", float("nan")))
            games = int(profile.get("observed_games", 0))
            if games < 3 or not (np.isfinite(plays) and 48 <= plays <= 80
                                  and np.isfinite(attempts) and 18 <= attempts <= 50):
                raise ValueError("Unverified or implausible team game environment")
            scoring=("expected_offensive_tds","expected_passing_tds","expected_rushing_tds")
            if any(k in profile for k in scoring):
                if not all(k in profile for k in scoring):
                    raise ValueError("Team touchdown prior must include passing, rushing and total")
                if not str(profile.get("team_scoring_source") or "").startswith("nflverse"):
                    raise ValueError("Team TD budget requires observed pregame team scoring source")
                td=[float(profile[k]) for k in scoring]
                if (not np.isfinite(td).all() or not .35<=td[0]<=4.8
                        or not 0<=td[1]<=4.8 or not 0<=td[2]<=4.8
                        or abs(min(4.8,td[1]+td[2])-td[0])>.02):
                    raise ValueError("Invalid team touchdown prior")
    if snap_profiles is not None:
        if not isinstance(snap_profiles, dict):
            raise ValueError("Snap opportunity profiles must be keyed observed player roles")
        for key, evidence in snap_profiles.items():
            if not (isinstance(key, tuple) and len(key) == 3
                    and isinstance(evidence, dict)):
                raise ValueError("Snap opportunity profile has invalid player identity")
            if not str(evidence.get("source") or "").startswith("nflverse PFR"):
                raise ValueError("Snap opportunity input requires actual observed nflverse evidence")
            if evidence.get("routes_verified") is not False or int(evidence.get("snap_games",0)) < 4:
                raise ValueError("Snap opportunity input must be observed, not fabricated routes")
    if injury_presence is not None:
        if not isinstance(injury_presence, dict):
            raise ValueError("Injury presence data must be observed pregame evidence")
        for k, v in injury_presence.items():
            if not isinstance(k, tuple) or len(k)!=2 or not isinstance(v, dict):
                raise ValueError("Invalid injured player identity")
            if not str(v.get("source") or "").startswith("nflverse prior-game"):
                raise ValueError("Injury presence requires real historical source")
            share=float(v.get("share",float("nan")))
            if not (np.isfinite(share) and 0 <= share <= 1):
                raise ValueError("Invalid unavailable-player historical playing share")
    # Matchup multipliers are sourced from completed pregame player-week data.
    # Never accept arbitrary multipliers or infer player-level coverage from
    # a defender injury report. This first-stage feature adjusts yardage only.
    if not np.isfinite(defense_weight) or not 0 <= defense_weight <= 1:
        raise ValueError("Defensive matchup weight must be finite and between 0 and 1")
    if defense_profiles is not None:
        if not isinstance(defense_profiles, dict):
            raise ValueError("Defensive matchup profiles must be sourced records")
        for key, profile in defense_profiles.items():
            if not (isinstance(key, tuple) and len(key) == 2
                    and isinstance(profile, dict)
                    and str(profile.get("source", "")).startswith(
                        "nflverse observed pregame opponent_team")
                    and int(profile.get("sample", 0)) >= 20):
                raise ValueError("Unverified defensive matchup profile")
            factor = float(profile.get("factor", float("nan")))
            if not np.isfinite(factor) or not .75 <= factor <= 1.25:
                raise ValueError("Invalid defensive matchup factor")
    if not np.isfinite(market_weight) or not 0<=market_weight<=1:
        raise ValueError("Invalid market scoring weight")
    if market_weight and not isinstance(market_game_totals,dict):
        raise ValueError("Market scoring requires sourced pregame market records")
    football_options={}
    if football_only_players is not None:
        if (not isinstance(football_only_players,pd.DataFrame) or
            football_universe_target_season is None or
            football_universe_target_week is None):
            raise ValueError("Availability-aware simulation needs verified dated football-only pool")
        if not isinstance(football_availability_snapshots,dict):
            raise ValueError("Availability-aware simulation needs explicit game source snapshots")
        football_options=dict(
            football_only_players=football_only_players,
            football_universe_target_season=football_universe_target_season,
            football_universe_target_week=football_universe_target_week,
            football_availability_snapshot=football_availability_snapshots,
            football_availability_as_of_utc=football_availability_as_of_utc,
        )
    # Apply role-specific opponent evidence to real stat rate components,
    # never to a free-floating DraftKings score. This changes the actual
    # scoring inputs when strength > 0, with a player/source ledger attached.
    # The consumer NFL release gate remains closed until an independently
    # tested coefficient and real-slate checks earn production approval.
    role_rates,role_ledger=apply_role_defense_to_rates(
        rates,role_defense_assignments,role_defense_profiles,
        season=role_defense_target_season,
        week=role_defense_target_week,
        strength=role_defense_strength)
    if role_defense_strength==1.:
        # Full reliability-adjusted draft: factors act once, after opportunity
        # reconciliation. Keep raw historical stat rates as the starting point.
        football_options["role_channel_ledger"]=role_ledger
        role_rates=rates
    if redzone_strength:
        football_options.update(redzone_profiles=redzone_profiles,redzone_strength=redzone_strength,
            redzone_target_season=redzone_target_season,redzone_target_week=redzone_target_week)
    if draft_personnel:
        football_options["draft_personnel"]=True
    if market_weight:
        football_options.update(market_game_totals=market_game_totals,market_weight=market_weight)
    # Research-only opt-in; neutral callers retain the existing engine behavior.
    if learned_workload_factors is not None:
        if not isinstance(learned_workload_factors,dict):
            raise ValueError("Learned workload factors must be a mapping")
        for key, channels in learned_workload_factors.items():
            if not isinstance(key,tuple) or len(key)!=2 or not isinstance(channels,dict):
                raise ValueError("Invalid learned workload player key")
            if any(k not in ("targets","carries") or not np.isfinite(v) or not .4<=v<=2.5 for k,v in channels.items()):
                raise ValueError("Invalid learned workload factor")
        football_options["learned_workload_factors"]=learned_workload_factors
    # Research-only explicit opt-in, with dated PBP validation. No one-click
    # caller enables this, and the existing release gate remains unchanged.
    if explosive_profiles is not None:
        from ai2_nfl_explosive_plays import validate
        validate(explosive_profiles,explosive_target_season,explosive_target_week)
        football_options.update(explosive_profiles=explosive_profiles,
            explosive_target_season=explosive_target_season,
            explosive_target_week=explosive_target_week)
    for strength in (historical_target_strength, historical_carry_strength):
        if not np.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("Invalid historical workload strength")
    if historical_target_strength or historical_carry_strength:
        if historical_target_season is None or historical_target_week is None:
            raise ValueError("Historical workload requires a dated forecast")
        for strength, profiles in ((historical_target_strength, historical_target_profiles),
                                   (historical_carry_strength, historical_carry_profiles)):
            if strength and not isinstance(profiles, dict):
                raise ValueError("Historical workload requires measured profiles")
        football_options.update(historical_target_profiles=historical_target_profiles,
            historical_target_strength=historical_target_strength,
            historical_carry_profiles=historical_carry_profiles,
            historical_carry_strength=historical_carry_strength,
            historical_target_season=historical_target_season,
            historical_target_week=historical_target_week,
            historical_target_positions=historical_target_positions)
    players,scores,stat_draws=simulate_stat_driven_dfs(
                                    active, role_rates, n_sims=int(n_sims),
                                    seed=int(seed), out_players=out_players,
                                    allow_role_proxies=False, team_environment=team_environment,
                                    snap_profiles=snap_profiles, injury_presence=injury_presence,
                                    defense_profiles=defense_profiles,
                                    defense_weight=float(defense_weight),
                                    # Reconcile team passing yards through actually
                                    # observed omitted receivers before uniformly
                                    # inflating every roster-eligible WR projection.
                                    other_yard_strength=0.70,
                                    **football_options)
    # Legacy adapter tests use a sentinel non-dictionary for the scorer's
    # third result. Preserve that pass-through ONLY for neutral simulations;
    # an active defensive adjustment must have a real inspectable stat ledger.
    if not isinstance(stat_draws,dict):
        if role_defense_strength:
            raise ValueError("Active role defense needs a complete stat audit ledger")
        return players,scores,stat_draws
    stat_draws["__ROLE_DEFENSE_STAT_CHANNELS__"]={
        "mode":("EXPERIMENTAL_FINAL_ALLOCATION" if role_ledger and role_defense_strength==1. else
                "EXPERIMENTAL_APPLIED" if role_ledger
                else "NEUTRAL_NO_APPLIED_ROLE_EVIDENCE"),
        "strength":float(role_defense_strength),
        "player_channel_adjustments":role_ledger,
        "adjusted_players":len(role_ledger),
        "target_season":role_defense_target_season,
        "target_week":role_defense_target_week,
        "method":"Previous opposing same-role games vs their own pregame "
                 "targets/carries/conversion/yard-per-opportunity baselines; "
                 "shrunken effects on source-observed player stat rates",
        "independent_simulator_accuracy_validated":False,
        "release_ready":False,
    }
    return players,scores,stat_draws
