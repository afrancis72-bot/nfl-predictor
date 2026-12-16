"""Stat-driven NFL DFS simulator.

Football statistics are simulated first; DraftKings points are scored from those
outcomes.  Offensive players and the opposing DST share the same game scenario.
This is intentionally a transparent game-level model, not a play-by-play engine.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import hashlib
from injury_opportunity import redistribute
from ai2_nfl_game_market import market_tds_prior, team_market_tds
from ai2_nfl_receiving_tds import receiving_td_factors
from ai2_nfl_defensive_efficiency import matchup_yard_multiplier
from ai2_nfl_sim_component_factors import validated_component_lookup, component_factor
from ai2_nfl_game_matchup import validated_game_profile_lookup, get_game_effect
from ai2_nfl_possession_engine import simulate_possession_worlds
from ai2_nfl_redzone_usage import validated_redzone_lookup, factor_for
from ai2_nfl_other_yard_reconcile import reconcile_other_yards
from ai2_nfl_role_target_share import allocate_role_target_share
from ai2_nfl_full_player_universe import validate_football_only_players
from ai2_nfl_snap_roles import apply_snap_roles_to_rates

TEAM_ALIASES={"JAC":"JAX","WAS":"WSH","LA":"LAR"}

def _team(x):
    s=str(x).upper().strip(); return TEAM_ALIASES.get(s,s)

def _clean_name(x):
    """Canonical player identity for cross-source matching."""
    s=" ".join(str(x).lower().replace(".","").replace("'","").replace("-"," ").split())
    parts=s.split()
    suffixes={"jr","sr","ii","iii","iv","v"}
    while parts and parts[-1] in suffixes:
        parts.pop()
    return " ".join(parts)

def _opp(game, team):
    g=str(game).split()[0]
    if "@" not in g: return ""
    a,h=g.split("@",1); t=_team(team)
    return _team(h if _team(a)==t else a)

def _pa_points(points):
    p=np.asarray(points)
    return np.select([p==0,p<=6,p<=13,p<=20,p<=27,p<=34],[10,7,4,1,0,-1],default=-4).astype(float)

def _safe(v, default):
    try:
        z=float(v); return z if np.isfinite(z) else float(default)
    except Exception: return float(default)

def _unmodeled_skill_opportunities(rates, team, modeled_skill, out_keys):
    """Observed recent teammates missing from the eligible DFS player pool.

    Low-priced role exclusions must not transfer their entire carry/target
    share to the remaining optimizer-eligible players. Represent their
    previously observed work in the non-rosterable OTHER bucket instead.
    A confirmed OUT teammate is handled by the separate absence
    redistribution path and must not also count as OTHER. This is a
    historical availability prior, not proof an unlisted player is active.
    """
    # Legacy direct simulator calls and minimal synthetic test fixtures do
    # not contain a dated nflverse game history. The NEW one-click pipeline
    # does. No date => no evidence of a recent omitted teammate, so leave
    # the historical behavior intact rather than attributing fake volume.
    if not {"latest_observed_season", "latest_observed_week"}.issubset(rates.columns):
        return 0.0,0.0,[]
    selected = {_clean_name(v) for v in modeled_skill}
    histories = rates[
        (rates["team"].map(_team) == _team(team))
        & rates["position"].astype(str).str.upper().isin(("RB","WR","TE"))
    ]
    season = pd.to_numeric(rates.get("latest_observed_season"), errors="coerce")
    week = pd.to_numeric(rates.get("latest_observed_week"), errors="coerce")
    latest_year = int(season.max()) if season.notna().any() else 0
    latest_week = int(week[season.eq(latest_year)].max()) if (
        season.eq(latest_year).any()) else 0
    seen=set()
    carry=target=0.
    names=[]
    for _,v in histories.iterrows():
        name=_clean_name(v["player"])
        key=(name,_team(team))
        observed_season=_safe(v.get("latest_observed_season"),0)
        observed_week=_safe(v.get("latest_observed_week"),0)
        if (key in out_keys or name in selected or name in seen
                or observed_season!=latest_year or observed_week<latest_week-3):
            continue
        seen.add(name)
        c=max(0.,_safe(v.get("carries_pg"),0))
        t=max(0.,_safe(v.get("targets_pg"),0))
        carry+=c
        target+=t
        names.append({"player":str(v["player"]),
                      "carries_pg":round(c,2),"targets_pg":round(t,2),
                      "latest_observed_week":int(observed_week)})
    return float(carry),float(target),names


def _multinomial_rows(rng, totals, probs, *, concentration=None):
    """Allocate exactly one team's real plays/attempts without inventing volume.

    Optional, experimental game-to-game role uncertainty: a single latent
    Dirichlet share vector per scenario. Low concentration = larger target/
    carry shares volatility. No future stats and no additional opportunities.
    None preserves the verified production simulation exactly.
    """
    if concentration is None:
        return np.asarray([rng.multinomial(int(max(0,n)), probs) for n in totals],
                          dtype=np.int16)
    if not np.isfinite(concentration) or not 1.0 <= float(concentration) <= 1000.:
        raise ValueError("Role-share concentration must be finite between 1 and 1000")
    shares=np.asarray(probs,dtype=float)
    if shares.ndim!=1 or (shares<0).any() or not np.isclose(shares.sum(),1.):
        raise ValueError("Invalid team role probabilities")
    # Per-scenario probabilities maintain nonzero selection eligibility only
    # for players with observed opportunity; never resurrect an OUT player.
    eligible=shares>0
    scenario_probs=np.zeros((len(totals),len(shares)),dtype=float)
    scenario_probs[:,eligible]=rng.dirichlet(
        shares[eligible]*float(concentration),size=len(totals))
    return np.asarray([
        rng.multinomial(int(max(0,n)),scenario_probs[i])
        for i,n in enumerate(totals)],dtype=np.int16)

def _team_scoring_budget(historical_pass_tds, historical_rush_tds, expected_field_goals=1.65):
    """Historical-rate-only scoring prior; no sportsbook inputs.

    This is a heuristic, not a calibrated or independently validated model.
    """
    passing = float(np.clip(_safe(historical_pass_tds, 1.45), 0.0, 5.0))
    rushing = float(np.clip(_safe(historical_rush_tds, 0.85), 0.0, 4.0))
    expected_tds = float(np.clip(passing + rushing, 0.35, 4.8))
    field_goals = float(np.clip(_safe(expected_field_goals, 1.65), 0.0, 3.5))
    return expected_tds, field_goals

def _td_allocation_with_capacity(rng, n_tds, weights, capacities):
    """Allocate TDs among players with actual eligible scoring events.

    One catch/carry cannot generate multiple touchdowns.  `weights` may
    incorporate role/goal-line evidence but never overrides event capacity.
    """
    remaining=np.asarray(capacities,dtype=np.int64).copy()
    weights=np.asarray(weights,dtype=float)
    result=np.zeros(len(remaining),dtype=np.int16)
    if n_tds>int(remaining.sum()):
        raise ValueError('More touchdowns than eligible receptions/carries')
    for _ in range(int(n_tds)):
        eligible=remaining>0
        probs=np.where(eligible,np.maximum(weights,0.),0.)
        if probs.sum()<=0:
            probs=eligible.astype(float)
        probs=probs/probs.sum()
        idx=int(rng.choice(len(probs),p=probs))
        result[idx]+=1
        remaining[idx]-=1
    return result

# Name variants are only used after exact current-team matching fails.
_FIRST_NAMES = {"matt": "matthew", "mike": "michael", "josh": "joshua", "will": "william", "rob": "robert"}

def _identity_name(name):
    parts = _clean_name(name).split()
    if parts:
        parts[0] = _FIRST_NAMES.get(parts[0], parts[0])
    return " ".join(parts)

def _volume(row, pos):
    fields = ('pass_attempts_pg', 'carries_pg') if pos == 'QB' else ('targets_pg', 'carries_pg')
    return sum(max(0., _safe(row.get(f), 0.)) for f in fields)

def _role_proxy(player):
    """Conservative explicit prior for no-history depth players, not a measured rate.

    The ceiling is deliberately small: without independent role evidence we must
    not turn a high DK projection into a large invented historical workload.
    """
    pos = str(player['Position']).upper()
    proj = max(0., _safe(player.get('proj'), 0.))
    base = dict(player=str(player['Name']), team=_team(player['TeamAbbrev']),
                position=pos, games_played=0, game='', source='ROLE_PROXY_NO_HISTORY',
                latest_observed_season=np.nan, latest_observed_week=np.nan)
    for col in ('pass_attempts_pg','completions_pg','pass_yards_pg','passing_tds_pg',
                'interceptions_pg','sacks_suffered_pg','carries_pg','rushing_yards_pg',
                'rushing_tds_pg','targets_pg','receptions_pg','receiving_yards_pg',
                'receiving_tds_pg','fumbles_lost_pg'):
        base[col] = 0.
    if pos == 'QB':
        base.update(pass_attempts_pg=18., completions_pg=11., pass_yards_pg=130.,
                    passing_tds_pg=.65, interceptions_pg=.6, sacks_suffered_pg=2.,
                    carries_pg=1.5, rushing_yards_pg=6.)
    elif pos == 'RB':
        base.update(carries_pg=min(3., max(.35, proj / 2.8)),
                    rushing_yards_pg=min(12., max(1., proj * 1.5)),
                    targets_pg=min(1.5, max(.2, proj / 4.5)),
                    receptions_pg=min(1., max(.1, proj / 6.)),
                    receiving_yards_pg=min(8., max(1., proj)))
    elif pos in ('WR', 'TE'):
        base.update(targets_pg=min(2., max(.3, proj / 3.5)),
                    receptions_pg=min(1.3, max(.2, proj / 5.)),
                    receiving_yards_pg=min(15., max(2., proj * 1.5)))
    return base

def _resolve_baselines(pool, rates):
    """Match exact-team first; uniquely identified transfers second; proxy last.

    Reject ambiguous names rather than linking the wrong athlete. Returns a
    per-player provenance report, exposed in stat_draws metadata.
    """
    r = rates.copy()
    r['team'] = r['team'].map(_team)
    r['_name'] = r['player'].map(_clean_name)
    r['_identity'] = r['player'].map(_identity_name)
    report = []
    additions = []
    transferred = set()
    replaced = set()
    eligible = pool[pool['Position'].astype(str).isin(['QB','RB','WR','TE'])]
    for _, player in eligible.iterrows():
        name = _clean_name(player['Name']); team = _team(player['TeamAbbrev'])
        pos = str(player['Position']).upper()
        current = r[(r['_name'] == name) & (r['team'] == team) & (r['position'].astype(str).str.upper() == pos)]
        if not current.empty and _volume(current.iloc[-1], pos) >= .05:
            continue
        if not current.empty:
            replaced.add((name, team))
        # Prefer uniquely identified historical player of the same position.
        key = _identity_name(player['Name'])
        candidates = r[(r['_identity'] == key) & (r['position'].astype(str).str.upper() == pos)]
        identities = candidates['_name'].dropna().unique()
        if len(identities) > 1:
            raise ValueError(f'Ambiguous historical identity for {player["Name"]} ({team}); manual player ID needed.')
        candidates = candidates[candidates.apply(lambda z: _volume(z, pos) >= .05, axis=1)]
        if not candidates.empty:
            src = candidates.sort_values('games_played', ascending=False).iloc[0].copy()
            new = src.to_dict(); old_team = str(src['team'])
            new.update(player=str(player['Name']), team=team, position=pos,
                       _name=name, _identity=key, source='HISTORICAL_TRANSFER_OR_ALIAS')
            additions.append(new)
            if old_team != team:
                transferred.add((str(src['_name']), old_team))
            report.append(dict(player=str(player['Name']), team=team, method='historical_transfer_or_alias', previous_team=old_team))
        else:
            new = _role_proxy(player)
            new.update(_name=name, _identity=key)
            additions.append(new)
            report.append(dict(player=str(player['Name']), team=team, method='conservative_role_proxy', previous_team=''))
    if transferred or replaced:
        removed = transferred | replaced
        r = r[~r.apply(lambda z: (str(z['_name']), str(z['team'])) in removed, axis=1)].copy()
    if additions:
        r = pd.concat([r, pd.DataFrame(additions)], ignore_index=True)
    return r, report

def simulate_stat_driven_dfs(pool, rates, n_sims=10000, seed=20261009, out_players=None, allow_role_proxies=True,
                             team_environment=None, snap_profiles=None, injury_presence=None,
                             role_share_concentration=None, market_game_totals=None, market_weight=0.,
                             receiving_td_weight=0.,defense_profiles=None,defense_weight=0.,
                             other_yard_strength=0., component_profiles=None,
                             component_strength=0., component_target_season=None,
                             component_target_week=None,
                             game_matchup_profiles=None,game_matchup_strength=0.,
                             game_matchup_target_season=None,
                             game_matchup_target_week=None,
                             possession_profiles=None,possession_strength=0.,
                             possession_target_season=None,
                             possession_target_week=None,
                             redzone_profiles=None,redzone_strength=0.,
                             redzone_target_season=None,redzone_target_week=None,
                             team_pass_env_weight=.5,
                             wr_role_strength=0.,wr_role_target_season=None,
                             wr_role_target_week=None,
                             wr_role_team_rng_isolated=False,
                             football_only_players=None,
                             football_universe_target_season=None,
                             football_universe_target_week=None,
                             football_availability_snapshot=None,
                             football_availability_as_of_utc=None,
                             draft_personnel=False, role_channel_ledger=None,
                             historical_target_profiles=None,historical_target_strength=0.,
                             historical_target_season=None,historical_target_week=None,
                             historical_target_positions=('WR',),historical_carry_profiles=None,
                             historical_carry_strength=0., learned_workload_factors=None,
                             learned_game_efficiency=None, receiver_volatility=None,
                             volatility_target_season=None, volatility_target_week=None,
                             explosive_profiles=None, explosive_target_season=None, explosive_target_week=None):
    """Return (sim_players, dk_points, stat_draws).

    rates is the pregame player baseline produced by props_data.make_rates().
    Sacks are explicit shared events: they reduce QB dropbacks available for pass
    attempts and score +1 for the opposing DST. Turnovers, TDs and points allowed
    are also shared between offense and DST.
    """
    out_players=out_players or []
    # Research-only residuals trained against the same baseline football engine.
    # Disabled by default. Reject unknown, duplicate or excessive adjustments.
    explosive={}
    if explosive_profiles is not None:
        if receiver_volatility is not None or possession_strength:
            raise ValueError("Explosive experiment must be isolated from volatility and possession candidates")
        from ai2_nfl_explosive_plays import validate as validate_explosive
        explosive=validate_explosive(explosive_profiles,explosive_target_season,explosive_target_week)
    volatility={}
    if receiver_volatility is not None:
        if not isinstance(receiver_volatility,dict) or volatility_target_season is None or volatility_target_week is None:
            raise ValueError("Receiver volatility requires dated pregame evidence")
        for key,row in receiver_volatility.items():
            if not isinstance(key,tuple) or len(key)!=2 or not isinstance(row,dict):
                raise ValueError("Invalid receiver volatility identity")
            sigma=float(row['sigma'])
            if (not np.isfinite(sigma) or not .08<=sigma<=.55
                or row['observed_games']<4 or row['observed_catches']<16
                or row['target_season']!=volatility_target_season
                or row['target_week']!=volatility_target_week
                or not 1<=row['latest_week']<volatility_target_week):
                raise ValueError("Invalid or future receiver volatility evidence")
            canonical=(_team(key[0]),_clean_name(key[1]))
            if canonical in volatility:
                raise ValueError("Duplicate receiver volatility identity")
            volatility[canonical]=sigma
    efficiency={}
    if learned_game_efficiency is not None:
        if not isinstance(learned_game_efficiency,dict) or possession_strength:
            raise ValueError("Invalid learned game efficiency or incompatible possession engine")
        teams_in_pool=set(pool['TeamAbbrev'].map(_team))
        for key,channels in learned_game_efficiency.items():
            team_key=_team(key)
            if team_key not in teams_in_pool or team_key in efficiency or not isinstance(channels,dict):
                raise ValueError("Invalid learned game efficiency team")
            if set(channels)-{'pass_ypa','catch_rate','rb_ypc'} or any(
                isinstance(v,bool) or not isinstance(v,(int,float,np.floating))
                or not np.isfinite(v) or not .85<=v<=1.15 for v in channels.values()):
                raise ValueError("Invalid learned game efficiency channel or factor")
            efficiency[team_key]=channels.copy()
    # Rebuild path: apply role evidence at the final stat-allocation stage,
    # not to the historical rates that snap and team reconciliation overwrite.
    role_effects={}
    for row in role_channel_ledger or []:
        key=(_clean_name(row["player"]),_team(row["team"]),_team(row["opponent"]))
        if key in role_effects:
            raise ValueError("Duplicate final-stage role defense effect")
        factors=row["factor_by_stat_channel"]
        if any(not np.isfinite(v) or not .82<=v<=1.18 for v in factors.values()):
            raise ValueError("Role defensive factor outside validated bounds")
        role_effects[key]=factors
    def role_factor(name,team,opponent,channel):
        return role_effects.get((_clean_name(name),team,opponent),{}).get(channel,1.)
    if draft_personnel:
        from ai2_nfl_draft_personnel import shrink_efficiency, personnel_factors, availability_masks, scenario_allocation
    # Research knob: exactly .5 reproduces the existing released forecast.
    # Alternate values are used only in explicitly isolated historical A/B.
    if (isinstance(team_pass_env_weight,bool) or
        not isinstance(team_pass_env_weight,(int,float,np.floating)) or
        not np.isfinite(team_pass_env_weight) or
        not 0 <= team_pass_env_weight <= 1):
        raise ValueError("Team passing-volume evidence weight must be finite in [0,1]")
    team_environment=team_environment or {}
    snap_profiles=snap_profiles or {}
    if not isinstance(wr_role_team_rng_isolated,bool):
        raise ValueError("Research team RNG isolation flag must be boolean")
    if (isinstance(wr_role_strength,bool) or
        not isinstance(wr_role_strength,(int,float,np.floating)) or
        not np.isfinite(wr_role_strength) or
        not 0<=wr_role_strength<=1):
        raise ValueError("WR role candidate strength must be finite in [0,1]")
    if (not np.isfinite(receiving_td_weight) or
            not 0. <= receiving_td_weight <= 1.):
        raise ValueError("Receiving TD propensity strength must be between 0 and 1")
    market_game_totals = market_game_totals or {}
    defense_profiles=defense_profiles or {}
    if not np.isfinite(defense_weight) or not 0.<=defense_weight<=1.:
        raise ValueError("Opponent defense scoring strength must be between 0 and 1")
    if component_strength and defense_weight:
        raise ValueError("Two experimental defensive yard models cannot be stacked")
    component_lookup = validated_component_lookup(
        component_profiles, season=component_target_season,
        week=component_target_week, strength=component_strength)
    game_matchup_lookup = validated_game_profile_lookup(
        game_matchup_profiles, season=game_matchup_target_season,
        week=game_matchup_target_week, strength=game_matchup_strength)
    if not np.isfinite(possession_strength) or not 0.<=possession_strength<=1.:
        raise ValueError("Possession strength must be finite between 0 and 1")
    if possession_strength and (game_matchup_strength or component_strength
                                or defense_weight or market_weight):
        raise ValueError("Possession experiment cannot stack other matchup or market priors")
    if possession_strength and (possession_target_season is None or
                                possession_target_week is None):
        raise ValueError("Possession worlds require dated pregame historical evidence")
    if redzone_strength and receiving_td_weight:
        raise ValueError("Experimental red-zone and historical TD conversion weights cannot stack")
    redzone_lookup=validated_redzone_lookup(
        redzone_profiles, season=redzone_target_season,
        week=redzone_target_week, strength=redzone_strength)
    # None preserves explicit legacy simulation callers. Unified NFL passes a
    # measured dict, and an unknown player's share defaults to ZERO rather
    # than silently awarding a full conditional OUT-player workload.
    legacy_injury_model = injury_presence is None
    injury_presence = injury_presence or {}
    def _missing_fraction(name, team):
        if legacy_injury_model:
            return 1.0
        context = injury_presence.get((_clean_name(name), _team(team)))
        return float(context["share"]) if context is not None else 0.0
    out_keys={(_clean_name(item['player']),_team(item['team'])) for item in out_players}
    # The actual DK pool stays separate from the full football simulation:
    # pregame-only teammates are simulated internally but NEVER exported as
    # optimizer-selectable players, regardless of their modeled fantasy score.
    x=pool[pool['optimizer_eligible']==True].copy().reset_index(drop=True)
    original_dk_columns=list(x.columns)
    if out_keys:
        x=x[[(_clean_name(row['Name']),_team(row['TeamAbbrev'])) not in out_keys
             for _,row in x.iterrows()]].copy().reset_index(drop=True)
    internal_count=0
    if football_only_players is not None:
        x['football_only']=False
        extras=validate_football_only_players(
            football_only_players,x,rates,
            availability_snapshot=football_availability_snapshot,
            season=football_universe_target_season,
            week=football_universe_target_week,
            as_of_utc=football_availability_as_of_utc)
        if not extras.empty:
            if football_universe_target_season is None or football_universe_target_week is None:
                raise ValueError("Dated pregame target season and week required for full football universe")
            season0=int(football_universe_target_season)
            week0=int(football_universe_target_week)
            for _,extra in extras.iterrows():
                date=(int(extra["latest_observed_season"]),int(extra["latest_observed_week"]))
                if date >= (season0,week0):
                    raise ValueError("Target-week or future football-only player observation")
            # Explicit known-OUT players cannot re-enter as historical teammates.
            extras=extras[[
                (_clean_name(row["Name"]),_team(row["TeamAbbrev"])) not in
                {(name,team) for name,team in out_keys}
                for _,row in extras.iterrows()
            ]].copy()
            if not extras.empty:
                internal_count=len(extras)
                # Internal eligibility only: final output is ALWAYS filtered to
                # original salary-selected players.
                extras['optimizer_eligible']=True
                x=pd.concat([x,extras],ignore_index=True,sort=False)
    r, baseline_report = _resolve_baselines(x, rates)
    # Unified verified-data path fails closed; legacy callers retain their
    # existing fallback behavior until separately migrated and tested.
    if not allow_role_proxies:
        proxy_players = [f"{entry['player']} ({entry['team']})"
                         for entry in baseline_report
                         if entry.get('method') == 'conservative_role_proxy']
        if proxy_players:
            raise ValueError('Unobserved role proxies are forbidden: '
                             + ', '.join(proxy_players[:20]))
    x['TeamAbbrev']=x['TeamAbbrev'].map(_team); x['_name']=x['Name'].map(_clean_name)
    statcols=[c for c in r.columns if c not in {'player','team','position','game','source','latest_observed_season','latest_observed_week'}]
    # Never generate zero-volume player stats and assign arbitrary TDs.
    # Such rows previously yielded 0/6/12 DK-point distributions.
    eligible=x[x['Position'].astype(str).isin(['QB','RB','WR','TE'])]
    baseline_keys=set(zip(r['_name'].astype(str),r['team'].astype(str)))
    unmatched=eligible[[ (str(row['_name']),str(row['TeamAbbrev'])) not in baseline_keys
                         for _,row in eligible.iterrows() ]]
    if not unmatched.empty:
        details=', '.join(f"{row['Name']} ({row['TeamAbbrev']})" for _,row in unmatched.head(20).iterrows())
        raise ValueError(
            f'Stat baseline identity mismatch for {len(unmatched)} eligible offensive players: '
            +details+'. Canonical name + current-team matching failed after suffix normalization; '
            'simulation aborted rather than producing TD-only fantasy scores.'
        )
    # Even matched names are unusable when their historical opportunity columns
    # are absent/empty. Reject those rows before the optimizer can trust them.
    bad_rates=[]
    for _,row in eligible.iterrows():
        matched=r[(r['_name']==str(row['_name'])) & (r['team']==str(row['TeamAbbrev']))]
        if matched.empty: continue
        z=matched.iloc[-1]
        fields=['pass_attempts_pg','carries_pg'] if str(row['Position'])=='QB' else ['targets_pg','carries_pg']
        volume=sum(max(0.,_safe(z.get(f),0.)) for f in fields)
        if volume < .05:
            bad_rates.append(f"{row['Name']} ({row['TeamAbbrev']})")
    if bad_rates:
        raise ValueError('Stat baselines have no observed opportunity for: '+', '.join(bad_rates[:20])+
                         '. Check nflverse source schema/history and active roster; cannot safely simulate.')
    # Automated feeds can contain OUT/IR depth players with no observed-stat baseline.
    # They must still be excluded from the DFS pool, but there is no historical
    # opportunity to redistribute.  Only OUT players present in `rates` can
    # contribute missing targets/carries later in the team-allocation logic.
    rate_keys=set(zip(r['_name'].astype(str),r['team'].astype(str)))
    missing_out=out_keys-rate_keys
    redistributable_out=out_keys & rate_keys
    if any((n,t) in out_keys for n,t in zip(x['_name'],x['TeamAbbrev'])):
        raise ValueError('OUT player remained in eligible simulation pool')
    rm=r.drop_duplicates(['_name','team']).set_index(['_name','team'])
    ns=int(n_sims); rng=np.random.default_rng(seed)
    out=np.zeros((ns,len(x)),dtype=np.float32); stat_draws={}
    stat_draws['__MODEL_VERSION__']='Stat-driven V3.12: absence-conditioned injury opportunity and measured pace/snaps'
    stat_draws['__ROLE_SHARE_VARIANCE__'] = {
        'scenario_role_concentration':role_share_concentration,
        'mode':'EXPERIMENTAL_MEASURED' if role_share_concentration is not None
               else 'EXISTING_FIXED_HISTORICAL_SHARES',
        'changes_live_scoring':role_share_concentration is not None,
        'warning':'Not enabled in one-click NFL scoring without independent holdout validation'
    }
    stat_draws['__BASELINE_RESOLUTION__']=baseline_report
    stat_draws['__FOOTBALL_PLAYER_UNIVERSE__']={
        'mode':('RESEARCH_FULL_PREGAME_HISTORY' if football_only_players is not None
                else 'ORIGINAL_DK_PLAYER_POOL'),
        'historical_football_only_players':int(internal_count),
        'football_only_players_exported_to_optimizer':0,
        'verified_game_day_active':False,
        'source_asserted_game_day_active':bool(football_availability_snapshot is not None),
        'source_content_independently_fetched':False,
        'status_warning':('Official source URL and published timestamp are claim fields, '
                          'not independent verification of webpage contents. '
                          'Unverified players remain in OTHER.'),
        'source':'nflverse pregame weekly player roles, no confirmed active roster',
    }
    stat_draws['__INJURY_META__']={
        'out_players':sorted([f"{t}|{n}" for n,t in out_keys]),
        'out_count':len(out_keys),
        'redistributable_out_players':sorted([f"{t}|{n}" for n,t in redistributable_out]),
        'redistributable_out_count':len(redistributable_out),
        'zero_baseline_out_players':sorted([f"{t}|{n}" for n,t in missing_out]),
        'zero_baseline_out_count':len(missing_out),
    }
    name_index={(str(row['_name']),str(row['TeamAbbrev']),str(row['Position'])):i for i,row in x.iterrows()}
    teams=sorted(x['TeamAbbrev'].dropna().astype(str).unique())
    games=sorted(x['game'].dropna().astype(str).unique())
    processed=set()

    for game in games:
        gx=x[x.game.astype(str)==game]; gteams=list(dict.fromkeys(gx.TeamAbbrev.astype(str)))
        if len(gteams)!=2: continue
        # Research-only option: generate ONE chronological drive sequence with
        # a shared clock and score for both offenses before allocating players.
        # The default production path does not call or load possession data.
        possession_worlds=None
        if possession_strength:
            baseline_pass={}
            for t in gteams:
                e=team_environment.get(t) or {}
                attempt=_safe(e.get('expected_pass_attempts'),32.)
                plays=_safe(e.get('expected_plays'),65.)
                baseline_pass[t]=float(np.clip((attempt+2.3)/max(plays,1.),.3,.79))
            possession_worlds=simulate_possession_worlds(
                game,possession_profiles,season=possession_target_season,
                week=possession_target_week,n_sims=ns,
                seed=seed+sum(ord(ch) for ch in str(game)),
                strength=possession_strength,
                offense_pass_fraction=baseline_pass)
            stat_draws[f'__POSSESSION_WORLD__|{game}']={
                'source':'nflverse pregame fixed-drive play-by-play histories',
                'strength':float(possession_strength),
                'measured_prior_drives':possession_profiles['total_drives'],
                'opponent_conditioned':True,
                'live_lineup_scoring_enabled':False,
                'game_clock_shared':True,
            }
        # Shared pace/script shock for both teams in the game.
        pace=rng.lognormal(-0.5*.10**2,.10,size=ns)
        script=rng.normal(0,1,size=ns)
        # RESEARCH-ONLY pregame scoring and pace interaction. The original
        # uniform-zero-center script is untouched unless measured opponent
        # team-game effects have been explicitly enabled.
        game_effects={}
        game_scoring_priors={}
        script_center=0.
        if game_matchup_strength and game_matchup_lookup:
            for ti0, offense in enumerate(gteams):
                opponent=gteams[1-ti0]
                defense_td, defense_plays=get_game_effect(
                    game_matchup_lookup,opponent)
                game_effects[offense]=(defense_td,defense_plays)
                own=team_environment.get(offense) or {}
                own_td=_safe(own.get('expected_offensive_tds'),2.1)
                game_scoring_priors[offense]=float(np.clip(
                    own_td+defense_td,.35,4.8))
            if any(abs(x)>0 for factors in game_effects.values()
                   for x in factors):
                # Positive script -> trailing offense throws more. Both sides
                # use opposite signs and the SAME shared simulated game shock.
                margin_td=(game_scoring_priors[gteams[1]]-
                           game_scoring_priors[gteams[0]])
                script_center=float(np.clip(.40*margin_td,-.85,.85))
                script=script+script_center
        # Source-grounded spread informs the same shared game-script shock
        # used by both teams. Positive script means more trailing-team passes.
        game_market=market_game_totals.get(tuple(sorted(gteams))) or {}
        market_team_points=game_market.get("team_points") or {}
        if market_weight and market_team_points:
            if set(market_team_points)!=set(gteams) or not str(game_market.get("source") or "").startswith("nflverse schedules sourced pregame"):
                raise ValueError("Invalid sourced market team points")
            # Experimental 0.10 script SD per spread point, capped at 1 SD.
            market_center=float(np.clip(.10*(float(market_team_points[gteams[1]])-float(market_team_points[gteams[0]])),-1.,1.))
            blended_center=(1-market_weight)*script_center+market_weight*market_center
            script=script+(blended_center-script_center)
            script_center=blended_center
        # Research-only common-random-numbers A/B: isolate team sampling so
        # changed WR target draws cannot alter the opposing team's pass volume.
        # Both baseline and candidate use this same schedule in the paired study.
        # Default False retains the exact production RNG stream/order.
        original_game_rng=rng
        for ti,team in enumerate(gteams):
            if wr_role_team_rng_isolated:
                stable=(f"{int(seed)}|{game}|{team}").encode("utf-8")
                team_seed=int.from_bytes(hashlib.sha256(stable).digest()[:8],"little")
                rng=np.random.default_rng(team_seed)
            opp=gteams[1-ti]; tx=gx[gx.TeamAbbrev==team]
            possession_world=(possession_worlds[team] if possession_worlds
                              is not None else None)
            qbrows=tx[tx.Position.astype(str)=='QB']
            # Team simulation must not disappear just because the active DK optimizer pool
            # has no eligible QB (injury/status/salary filtering can remove him).  Use the
            # best observed QB baseline for team-volume generation, while only assigning QB
            # DK points when an eligible QB is actually present in the pool.
            qbrow = None
            qname = ''
            qr = None
            if not qbrows.empty:
                qbrow=qbrows.sort_values('proj',ascending=False).iloc[0]
                qname=str(qbrow['_name'])
                qr=rm.loc[(qname,team)] if (qname,team) in rm.index else None
            if qr is None:
                team_qbs=r[(r['team'].astype(str)==team) & (r['position'].astype(str).str.upper()=='QB') & (~r['_name'].isin([n for n,t in out_keys if t==team]))].copy()
                if not team_qbs.empty:
                    team_qbs['_pa']=pd.to_numeric(team_qbs.get('pass_attempts_pg'),errors='coerce').fillna(0)
                    qr=team_qbs.sort_values(['_pa','games_played'],ascending=False).iloc[0]
                    if not qname:
                        qname=str(qr['_name'])
            # A salary file is not a complete team roster. Build team passing
            # volume from historical QB data for the TEAM, not only from the
            # highest-projected eligible DraftKings quarterback. When multiple
            # QBs have appeared, their per-game rates are weighted by starts/
            # games (not added together). This does not create a rostered QB.
            historical_qbs=r[(r['team'].astype(str)==team) &
                             (r['position'].astype(str).str.upper()=='QB')].copy()
            historical_qbs['_attempts']=pd.to_numeric(historical_qbs.get('pass_attempts_pg'),errors='coerce')
            historical_qbs['_games']=pd.to_numeric(historical_qbs.get('games_played'),errors='coerce').fillna(0).clip(lower=0)
            historical_qbs=historical_qbs[historical_qbs['_attempts'].notna() & (historical_qbs['_attempts']>0)]
            qb_eligible=not qbrows.empty
            raw_pass_pg=_safe(qr.get('pass_attempts_pg') if qr is not None else np.nan,32.0)
            if not historical_qbs.empty:
                # Game-weighting avoids treating a one-game replacement as the
                # team's full-season identity. Shrink low-sample baselines
                # toward a transparent league prior instead of hardcoding an
                # offense from one player or from the DK salary pool.
                w=historical_qbs['_games'].to_numpy(float)
                a=historical_qbs['_attempts'].to_numpy(float)
                if w.sum()>0:
                    team_pass_observed=float(np.average(a,weights=w))
                    sample_games=float(w.sum())
                else:
                    team_pass_observed=float(np.mean(a)); sample_games=0.
                reliability=sample_games/(sample_games+8.)
                team_pass_baseline=float(np.clip(reliability*team_pass_observed+(1-reliability)*32.,18.,48.))
            else:
                team_pass_observed=float('nan'); sample_games=0.
                team_pass_baseline=32.
            env=team_environment.get(team) or {}
            # The default 50:50 baseline is retained byte-for-byte at .5.
            # Research A/B may instead trust the strictly pregame team history
            # more heavily; without that evidence, fall back to QB baseline.
            if env:
                pass_pg=float(np.clip((1.-team_pass_env_weight)*team_pass_baseline
                    +team_pass_env_weight*float(env['expected_pass_attempts']),18.,48.))
            else:
                pass_pg=team_pass_baseline
            if role_effects:
                pass_pg=float(np.clip(pass_pg*role_factor(qname,team,opp,"pass_attempts"),18.,48.))
            stat_draws[f'__TEAM_PASS_BASELINE__|{team}']={
                'rostered_qb_available':qb_eligible,
                'historical_qb_count':int(len(historical_qbs)),
                'historical_qb_games':sample_games,
                'historical_qb_attempts_per_game':team_pass_observed,
                'selected_qb_attempts_per_game':raw_pass_pg,
                'team_pass_attempts_prior':32.,
                'team_pass_attempts_baseline':team_pass_baseline,
                'team_env_pass_attempts':float(env['expected_pass_attempts']) if env else None,
                'team_env_weight_effective':float(team_pass_env_weight) if env else 0.,
                'pregame_pass_attempt_forecast':pass_pg,
            }
            comp_pg=_safe(qr.get('completions_pg') if qr is not None else np.nan, pass_pg*.65)
            pass_yd_pg=_safe(qr.get('pass_yards_pg') if qr is not None else np.nan, 220.0)
            int_pg=_safe(qr.get('interceptions_pg') if qr is not None else np.nan, .65)
            sack_pg=_safe(qr.get('sacks_suffered_pg') if qr is not None else np.nan, 2.3)
            pass_td_pg=_safe(qr.get('passing_tds_pg') if qr is not None else np.nan, 1.45)

            skill=tx[tx.Position.astype(str).isin(['RB','WR','TE'])].copy()
            game_eff=efficiency.get(team,{})
            if team in efficiency:
                stat_draws[f'__LEARNED_GAME_EFFICIENCY__|{team}']=dict(game_eff)
            defense_factors=[
                matchup_yard_multiplier(
                    defense_profiles,opp,str(p["Position"]),
                    strength=defense_weight)
                for _,p in skill.iterrows()
            ]
            # Research-only channel effects. One QB pass YPA effect changes the
            # TEAM passing-yard budget; receiver-specific YPT effects only
            # redistribute that budget (no double-counted QB yard increases).
            pass_eff = component_factor(
                component_lookup, opp, 'QB', 'pass_yards_per_attempt')
            recv_eff = [component_factor(component_lookup, opp,
                        str(p['Position']), 'receive_yards_per_target')
                        for _,p in skill.iterrows()]
            rush_eff = [component_factor(component_lookup, opp,
                        str(p['Position']), 'rush_yards_per_carry')
                        if str(p['Position'])=='RB' else 1.0
                        for _,p in skill.iterrows()]
            if component_strength:
                stat_draws[f'__OPPONENT_COMPONENT_EFFICIENCY__|{team}']={
                    'opponent':opp,
                    'strength':float(component_strength),
                    'pass_ypa_factor':pass_eff,
                    'receiving_ypt_factors':dict(zip(
                        skill['Name'].astype(str),recv_eff)),
                    'rush_ypc_factors':dict(zip(
                        skill['Name'].astype(str),rush_eff)),
                    'team_pass_yards_conserved':True,
                    'notes':'Experimental per-opportunity rates; no defense TD, target or play-volume effect',
                }
            stat_draws[f'__OPPONENT_YARD_EFFICIENCY__|{team}']={
                'opponent':opp,'source':'nflverse observed pregame opponent_team position partial DK',
                'weight':float(defense_weight),
                'player_yard_factors':dict(zip(skill['Name'].astype(str),defense_factors)),
                'scored_players':sum(abs(f-1.)>.0001 for f in defense_factors)
            }
            # Join observed opportunity; missing/depth players receive zero share unless no rates exist.
            rr=[]
            for _,p in skill.iterrows():
                key=(str(p['_name']),team); rr.append(rm.loc[key] if key in rm.index else None)
            receiving_td_efficiency=receiving_td_factors(rr)
            target_rates=np.array([_safe(z.get('targets_pg') if z is not None else np.nan,0) for z in rr],float)
            carry_rates=np.array([_safe(z.get('carries_pg') if z is not None else np.nan,0) for z in rr],float)
            target_rates,carry_rates,snap_changes=apply_snap_roles_to_rates(
                target_rates,carry_rates,skill,snap_profiles)
            stat_draws[f'__SNAP_OPPORTUNITY__|{team}']={
                'observed_role_adjustments':snap_changes,
                'scored_player_count':sum(
                    (abs(d['target_after']-d['target_before'])>.0001 or
                     abs(d['carry_after']-d['carry_before'])>.0001)
                    for d in snap_changes),
                'source':'nflverse PFR actual offensive snaps; routes are unavailable',
            }
            # Historical player rates may span different depth charts and cannot
            # safely be summed into an unconstrained team rushing workload.
            # Derive a team-level play budget first, then allocate those plays.
            qb_carry_base=max(0.,_safe(qr.get('carries_pg') if qr is not None else np.nan,3.0))
            active_rush=float(np.maximum(carry_rates,0.).sum())+qb_carry_base
            # Include OUT players only to estimate the original team workload;
            # their carries will be redistributed once, not added as new plays.
            out_team=r[(r['team']==team)&(r['position'].astype(str).str.upper().isin(['RB','WR','TE']))].copy()
            out_team=out_team[[ (str(z['_name']),team) in redistributable_out for _,z in out_team.iterrows() ]] if redistributable_out else out_team.iloc[0:0]
            if len(out_team):
                out_team['_missing_fraction'] = [
                    _missing_fraction(row['player'], team)
                    for _, row in out_team.iterrows()
                ]
            else:
                out_team['_missing_fraction'] = pd.Series(dtype=float)
            historical_other_carries,historical_other_targets,unmodeled_players=(
                _unmodeled_skill_opportunities(
                    r,team,skill["Name"].astype(str),out_keys))
            stat_draws[f'__UNMODELED_TEAMMATES__|{team}']={
                "source":"nflverse pregame same-team weekly player usage",
                "unmodeled_recent_historical_carries_pg":historical_other_carries,
                "unmodeled_recent_historical_targets_pg":historical_other_targets,
                "historical_teammates":unmodeled_players,
                "note":"Other bucket models historically used players not eligible in DK optimizer; not confirmed game-day active",
            }
            missing_rush = float((
                pd.to_numeric(out_team.get('carries_pg',pd.Series(dtype=float)),
                              errors='coerce').fillna(0).clip(lower=0)
                * out_team['_missing_fraction']).sum())
            observed_rush=active_rush+missing_rush
            # A conservative team-play prior (65 plays) is used because the
            # input has no verified team-level plays/game feed. The 42-rush cap
            # prevents overlapping player samples from inventing 50+ rushes.
            inferred_rush=max(12.,65.-max(8.,pass_pg+sack_pg))
            team_rush=float(np.clip(.35*observed_rush+.65*inferred_rush,12.,42.))
            expected_dropbacks=float(np.clip(pass_pg+sack_pg,12.,55.))
            expected_plays=float(np.clip(expected_dropbacks+team_rush,48.,78.))
            if env:
                # The last-six-team-game historical volume replaces a generic
                # game-play prior, preserving the shared pass/rush budget.
                expected_plays=float(np.clip(float(env['expected_plays']),48.,78.))
                team_rush=float(np.clip(expected_plays-expected_dropbacks,12.,42.))
                expected_plays=float(np.clip(expected_dropbacks+team_rush,48.,78.))
            defense_td_delta,defense_plays_delta=game_effects.get(
                team,(0.,0.))
            if game_matchup_strength and defense_plays_delta:
                # Defensive pace impact changes the shared TEAM play budget;
                # QB dropbacks and rushing opportunities still sum to it.
                new_plays=float(np.clip(
                    expected_plays+defense_plays_delta,48.,78.))
                team_rush=float(np.clip(
                    new_plays-expected_dropbacks,12.,42.))
                expected_plays=float(np.clip(
                    expected_dropbacks+team_rush,48.,78.))
            if game_matchup_strength:
                stat_draws[f'__OPPONENT_GAME_EFFECT__|{team}']={
                    'opponent':opp,
                    'td_delta':defense_td_delta,
                    'plays_delta':defense_plays_delta,
                    'script_center_trailing_positive':(
                        script_center if ti==0 else -script_center),
                    'own_pregame_expected_tds':game_scoring_priors.get(team),
                    'opponent_pregame_expected_tds':game_scoring_priors.get(opp),
                    'scoring_model':'EXPERIMENTAL_PRIOR_OPPONENT_RELATIVE_TD_AND_PLAYS',
                    'production_enabled':False,
                }
            stat_draws[f'__TEAM_ENVIRONMENT__|{team}']={
                'scored_team_history':bool(env),
                'team_plays_prior':float(env['expected_plays']) if env else None,
                'team_pass_attempts_prior':float(env['expected_pass_attempts']) if env else None,
                'estimated_expected_plays':expected_plays,
                'estimated_pass_attempts':pass_pg,
                'historical_games':int(env['observed_games']) if env else 0,
                'source':str(env.get('source') or 'Historical QB volume; generic pace prior'),
            }

            # Script: positive means this team trails -> more passing, less rushing.
            # Sample one team play budget. Passing and rushing draw from the same
            # budget rather than independent Poissons that inflate total plays.
            team_script=script if ti==0 else -script
            # Conservative predictive bounds while a fitted team-pace feed is unavailable.
            # A Poisson/lognormal mixture previously produced 100+ offensive plays.
            # Truncation is a guardrail, NOT a historically fitted distribution.
            team_plays=np.clip(rng.poisson(expected_plays*pace),40,90)
            pass_fraction=np.clip(expected_dropbacks/max(expected_dropbacks+team_rush,1.),.28,.84)
            pass_fraction_scenario=np.clip(pass_fraction*np.exp(.12*team_script),.25,.88)
            dropbacks=rng.binomial(team_plays,pass_fraction_scenario)
            dropbacks=np.maximum(0,dropbacks)
            if possession_world is not None:
                # Actual TEAM plays/dropbacks are sums of sequential drives,
                # not re-sampled from an independent team-game Poisson prior.
                team_plays=possession_world['plays'].astype(np.int32)
                dropbacks=possession_world['dropbacks'].astype(np.int32)
                if (team_plays<dropbacks).any() or (team_plays<1).any():
                    raise ValueError("Possession model generated illegal team play counts")
                stat_draws[f'__POSSESSION_TEAM__|{team}']={
                    'simulated_drives':possession_world['drives'],
                    'simulated_plays':team_plays,
                    'simulated_dropbacks':dropbacks,
                    'simulated_pass_tds':possession_world['pass_tds'],
                    'simulated_rush_tds':possession_world['rush_tds'],
                    'simulated_field_goals':possession_world['field_goals'],
                    'simulated_interceptions':possession_world['interceptions'],
                    'simulated_fumbles_lost':possession_world['fumbles_lost'],
                    'simulated_points':possession_world['points'],
                }
            # DST pass-rush strength is conservatively inferred from its DFS baseline until
            # a dedicated team sack-rate table is available; QB sack tendency supplies offense side.
            dstrow=x[(x.TeamAbbrev==opp)&(x.Position.astype(str)=='DST')]
            dst_mean=_safe(dstrow.iloc[0].get('proj') if len(dstrow) else np.nan,6.5)
            dst_sack_mult=float(np.clip(1.0+(dst_mean-6.5)*.035,.78,1.28))
            sack_rate=np.clip((sack_pg/max(pass_pg+sack_pg,1))*dst_sack_mult,.025,.14)
            sacks=rng.binomial(dropbacks,sack_rate)
            if possession_world is not None:
                # Every possession INT and passing TD requires a surviving
                # attempted pass, not a drive that consists entirely of sacks.
                required=(possession_world['pass_tds']+
                          possession_world['interceptions']).astype(np.int32)
                if np.any(required>dropbacks):
                    raise ValueError("Passing scoring/turnover events exceed drive dropbacks")
                sacks=np.minimum(sacks,dropbacks-required)
            attempts=np.maximum(0,dropbacks-sacks)
            rushes=team_plays-dropbacks
            stat_draws[f'__TEAM_PLAYS__|{team}']={
                'expected_plays':expected_plays,
                'observed_rush_rate_sum':observed_rush,
                'inferred_rush_prior':inferred_rush,
                'expected_rushes':team_rush,
                'simulated_plays':team_plays,
                'team_plays_guardrail_min':40,
                'team_plays_guardrail_max':90,
                'simulated_dropbacks':dropbacks,
                'simulated_rushes':rushes,
                # Research diagnostics only: these record already-computed
                # pregame assumptions and simulated conservation. No new RNG
                # draws, model adjustments, or optimizer changes.
                'pregame_expected_dropbacks':expected_dropbacks,
                'pregame_pass_fraction':float(pass_fraction),
                'pregame_sack_rate':float(sack_rate),
                'pregame_pass_attempts':float(pass_pg),
                'simulated_pass_attempts':attempts,
                'simulated_sacks':sacks,
            }
            if not np.array_equal(team_plays,dropbacks+rushes):
                raise ValueError(f'V3.8 team-play conservation failed for {team}')

            # Target allocation from one team pass-attempt budget.
            # Separate confirmed-OUT historical usage from the genuine OTHER bucket.
            # OUT opportunity is redistributed exactly once.
            team_hist=r[(r['team']==team)&(r['position'].astype(str).str.upper().isin(['RB','WR','TE']))].copy()
            out_hist=out_team
            raw_missing_t=float(pd.to_numeric(out_hist.get('targets_pg',pd.Series(dtype=float)),errors='coerce').fillna(0).clip(lower=0).sum())
            raw_missing_c=float(pd.to_numeric(out_hist.get('carries_pg',pd.Series(dtype=float)),errors='coerce').fillna(0).clip(lower=0).sum())
            missing_t=float((
                pd.to_numeric(out_hist.get('targets_pg',pd.Series(dtype=float)),
                              errors='coerce').fillna(0).clip(lower=0)
                * out_hist['_missing_fraction']).sum())
            missing_c=float((
                pd.to_numeric(out_hist.get('carries_pg',pd.Series(dtype=float)),
                              errors='coerce').fillna(0).clip(lower=0)
                * out_hist['_missing_fraction']).sum())
            # A narrow value gate may leave one modeled RB and only one
            # or two WRs per team. Preserve the workload of recent non-eligible
            # teammates instead of gifting their touches to expensive starters.
            # OTHER carries are a percentage of the *same* team rush budget,
            # never additional team rushes. Confirmed OUT work is excluded
            # here so it can be redistributed exactly once below.
            leftover=max(pass_pg*.10, pass_pg-target_rates.sum()-missing_t,
                         min(historical_other_targets,pass_pg*.45),.5)
            carry_other=max(team_rush*.06,
                            min(historical_other_carries,team_rush*.45),.5)
            pre_target_budget=float(target_rates.sum()+leftover+missing_t)
            pre_carry_budget=float(carry_rates.sum()+carry_other+missing_c)
            if missing_t>0 or missing_c>0:
                # Positional suitability matters: an unavailable RB's carries
                # predominantly move to available RBs, not to WRs/TEs.
                positions=skill['Position'].astype(str).str.upper().to_numpy()
                carry_role=np.where(positions=='RB',1.0,np.where(positions=='WR',.15,.05))
                target_role=np.where(positions=='WR',1.0,np.where(positions=='TE',.85,.75))
                target_rates,leftover=redistribute(target_rates,leftover,missing_volume=missing_t,role_weights=target_role)
                carry_rates,carry_other=redistribute(carry_rates,carry_other,missing_volume=missing_c,role_weights=carry_role)
            # Redistribution moves shares within each team budget; it must
            # never create extra attempts/carries or allocate negative volume.
            post_target_budget=float(target_rates.sum()+leftover)
            post_carry_budget=float(carry_rates.sum()+carry_other)
            if (not np.isclose(pre_target_budget,post_target_budget,rtol=0,atol=1e-7)
                or not np.isclose(pre_carry_budget,post_carry_budget,rtol=0,atol=1e-7)
                or np.any(target_rates<0) or np.any(carry_rates<0)
                or leftover<0 or carry_other<0):
                raise ValueError(f"Opportunity conservation failed for {team}; refusing simulated lineup output")
            if wr_role_strength:
                target_rates,leftover,role_diag=allocate_role_target_share(
                    target_rates,leftover,skill,r,
                    team=team,team_environment=env,
                    target_season=wr_role_target_season,
                    target_week=wr_role_target_week,
                    strength=wr_role_strength,
                    unmodeled_teammate_targets=historical_other_targets)
                stat_draws[f'__WR_ROLE_ALLOCATION__|{team}']=role_diag
                if not np.isclose(target_rates.sum()+leftover,post_target_budget,
                                  rtol=0.,atol=1e-7):
                    raise ValueError("WR role candidate changed total receiving opportunity")
            if historical_target_strength and len(skill):
                from ai2_nfl_historical_target_share import historical_first_allocation
                target_rates,leftover,historical_diag=historical_first_allocation(
                    target_rates,leftover,skill,historical_target_profiles or {},team=team,
                    season=historical_target_season,week=historical_target_week,
                    strength=historical_target_strength,positions=historical_target_positions)
                stat_draws[f'__HISTORICAL_TARGET_SHARE__|{team}']=historical_diag
            if historical_carry_strength and len(skill):
                from ai2_nfl_historical_target_share import historical_first_allocation
                carry_rates,carry_other,carry_diag=historical_first_allocation(
                    carry_rates,carry_other,skill,historical_carry_profiles or {},team=team,
                    season=historical_target_season,week=historical_target_week,
                    strength=historical_carry_strength,positions=('RB',),fixed_budget=qb_carry_base)
                stat_draws[f'__HISTORICAL_CARRY_SHARE__|{team}']=carry_diag
            if learned_workload_factors and len(skill):
                from ai2_nfl_learned_workload import conserve_workload
                factors=learned_workload_factors
                tf=[factors.get((team,_clean_name(p["Name"])),{}).get("targets",1.) for _,p in skill.iterrows()]
                cf=[factors.get((team,_clean_name(p["Name"])),{}).get("carries",1.) if p["Position"]=="RB" else 1. for _,p in skill.iterrows()]
                target_rates,leftover=conserve_workload(target_rates,leftover,tf)
                carry_rates,carry_other=conserve_workload(carry_rates,carry_other,cf)
                if not np.isclose(target_rates.sum()+leftover,post_target_budget,atol=1e-7,rtol=0) or not np.isclose(carry_rates.sum()+carry_other,post_carry_budget,atol=1e-7,rtol=0):
                    raise ValueError("Learned workload changed team opportunity budget")
                stat_draws[f'__LEARNED_WORKLOAD__|{team}']={
                    'target_factors':dict(zip(skill['Name'].astype(str),tf)),
                    'carry_factors':dict(zip(skill['Name'].astype(str),cf))}
            if role_effects and len(skill):
                # Redistribute existing shares AFTER snaps, injuries and role allocation.
                # Preserve the named/OTHER total; do not manufacture plays.
                def reweight(values, other, channel):
                    old=float(values.sum())
                    adjusted=values*np.array([role_factor(p["Name"],team,opp,channel)
                                              for _,p in skill.iterrows()])
                    total=float(adjusted.sum()+other)
                    if total<=0:
                        return values,other
                    scale=(old+other)/total
                    return adjusted*scale,other*scale
                target_rates,leftover=reweight(target_rates,leftover,"targets")
                carry_rates,carry_other=reweight(carry_rates,carry_other,"carries")
                if not np.isclose(target_rates.sum()+leftover,post_target_budget,atol=1e-7,rtol=0) or not np.isclose(carry_rates.sum()+carry_other,post_carry_budget,atol=1e-7,rtol=0):
                    raise ValueError("Role defense changed team opportunity budget")
            stat_draws[f'__OPPORTUNITY__|{team}']={
                'target_budget_before':pre_target_budget,
                'target_budget_after':post_target_budget,
                'carry_budget_before':pre_carry_budget,
                'carry_budget_after':post_carry_budget,
                'removed_targets_pg':missing_t,'removed_carries_pg':missing_c,
                'historical_out_targets_if_always_active_pg':raw_missing_t,
                'historical_out_carries_if_always_active_pg':raw_missing_c,
                'out_context_method':('LEGACY_UNCONDITIONAL' if legacy_injury_model
                                      else 'PREGAME_ABSENCE_CONDITIONED'),
                'out_context_by_player':[
                    {'player':str(row['player']),
                     'present_in_history_fraction':round(float(row['_missing_fraction']),4),
                     'raw_targets_pg':max(0.,_safe(row.get('targets_pg'),0.)),
                     'raw_carries_pg':max(0.,_safe(row.get('carries_pg'),0.))}
                    for _,row in out_hist.iterrows()],
                'active_target_rates_pg':dict(zip(skill['Name'].astype(str),target_rates.tolist())),
                'active_carry_rates_pg':dict(zip(skill['Name'].astype(str),carry_rates.tolist())),
                'unmodeled_teammate_target_budget_pg':float(historical_other_targets),
                'unmodeled_teammate_carry_budget_pg':float(historical_other_carries),
                'other_target_allocation_budget_pg':float(leftover),
                'other_carry_allocation_budget_pg':float(carry_other)}

            tprob=np.append(np.maximum(target_rates,0),leftover); tprob=tprob/tprob.sum()
            if draft_personnel and len(skill):
                question=skill.get("dk_status",pd.Series("",index=skill.index)).astype(str).str.upper().isin(["Q","QUESTIONABLE"]).tolist()
                masks=availability_masks(question,ns,rng)
                targ=scenario_allocation(rng,attempts,tprob,masks,_multinomial_rows,role_share_concentration)
            else:
                masks=np.ones((ns,len(skill)),dtype=bool)
                targ=_multinomial_rows(rng,attempts,tprob,concentration=role_share_concentration)
            # Carry allocation includes QB and an unmodeled bucket.
            qb_carry=_safe(qr.get('carries_pg') if qr is not None else np.nan,3.0)
            cbase=np.append(np.maximum(carry_rates,0),[max(qb_carry,0),carry_other])
            cprob=cbase/cbase.sum()
            carr=(scenario_allocation(rng,rushes,cprob,masks,_multinomial_rows,role_share_concentration)
                  if draft_personnel and len(skill) else _multinomial_rows(rng,rushes,cprob,concentration=role_share_concentration))
            oth_carries=carr[:,-1].copy()

            personnel_y=np.ones(ns); personnel_td=np.ones(ns)
            if draft_personnel:
                def observed_receiver(z,weight=1.):
                    if z is None: return (0.,0.,0.,0.,0.)
                    return tuple(max(0.,_safe(z.get(k),0.))*weight for k in ("targets_pg","receptions_pg","receiving_yards_pg","receiving_tds_pg"))+ (max(0.,_safe(z.get("games_played"),0.)),)
                absent=[observed_receiver(row,float(row["_missing_fraction"])) for _,row in out_hist.iterrows()]
                named=[observed_receiver(z) for z in rr]
                for mask in np.unique(masks,axis=0):
                    which=np.all(masks==mask,axis=1)
                    py,pt=personnel_factors([z for z,on in zip(named,mask) if on],absent+[z for z,on in zip(named,mask) if not on])
                    personnel_y[which]=py; personnel_td[which]=pt
                stat_draws[f"__DRAFT_PERSONNEL__|{team}"]={"team":team,"questionable_worlds":[{"player":str(p["Name"]),"active_world_fraction":float(masks[:,j].mean())} for j,(_,p) in enumerate(skill.iterrows()) if not masks[:,j].all()],
                    "named_receivers":list(skill["Name"].astype(str)), "mean_ypa_factor":float(personnel_y.mean()),"mean_pass_td_factor":float(personnel_td.mean()),"ypa_factor_range":[float(personnel_y.min()),float(personnel_y.max())],"pass_td_factor_range":[float(personnel_td.min()),float(personnel_td.max())],"availability_assumption":"Equal-weight sensitivity, not calibrated injury probabilities","calibrated":False}
            team_rec_yd=np.zeros(ns); team_comp=np.zeros(ns); player_rec={}; player_rush={}
            for j,(_,p) in enumerate(skill.iterrows()):
                z=rr[j]; tt=targ[:,j]
                tr=max(_safe(z.get('targets_pg') if z is not None else np.nan,0),.1)
                recpg=_safe(z.get('receptions_pg') if z is not None else np.nan,tr*.62)
                catch_rate=float(np.clip(recpg/tr*role_factor(p['Name'],team,opp,'catch_rate')*game_eff.get('catch_rate',1.),.18,.92)); recs=rng.binomial(tt,catch_rate)
                ypr=max(2.0,_safe(z.get('receiving_yards_pg') if z is not None else np.nan,recpg*9.5)/max(recpg,.1))
                sigma=volatility.get((team,_clean_name(p['Name'])),.14)
                if receiver_volatility is not None:
                    stat_draws.setdefault(f'__RECEIVER_VOLATILITY__|{team}',{})[str(p['Name'])]=sigma
                recyd=np.where(recs>0,rng.gamma(np.maximum(recs,1)*2.2,ypr/2.2)*rng.lognormal(-.5*sigma**2,sigma,ns),0.)
                cc=carr[:,j]
                cpg=max(_safe(z.get('carries_pg') if z is not None else np.nan,0),.1)
                ypc=_safe(z.get('rushing_yards_pg') if z is not None else np.nan,cpg*4.1)/cpg
                if draft_personnel and str(p["Position"])=="RB":
                    raw_ypc=ypc
                    ypc=shrink_efficiency(_safe(z.get('rushing_yards_pg') if z is not None else np.nan,cpg*4.1),cpg,_safe(z.get('games_played') if z is not None else 0,0),4.3,40.)
                    stat_draws.setdefault("__DRAFT_RUSH_EFFICIENCY__",[]).append({"player":str(p["Name"]),"team":team,"raw_ypc":float(raw_ypc),"shrunk_ypc":float(ypc),"prior_ypc":4.3,"prior_carries":40,"calibrated":False})
                rushyd=np.where(cc>0,rng.normal(cc*ypc,np.sqrt(np.maximum(cc,1))*max(1.8,abs(ypc)*.75),ns),0.)
                if str(p["Position"])=="RB":
                    rushyd*=defense_factors[j]*rush_eff[j]*role_factor(p['Name'],team,opp,'rush_ypc')*game_eff.get('rb_ypc',1.)
                if explosive_profiles is not None:
                    from ai2_nfl_explosive_plays import draw_gains
                    from ai2_nfl_auto_baselines import _norm_name
                    import hashlib
                    # Dedicated per-player RNG so extra draws do not perturb other
                    # football outcomes; common seeds across control and candidate.
                    for channel,opportunities,mean in (('receiving',recs,ypr),('rushing',cc,ypc)):
                        record=explosive.get((team,_norm_name(p['Name']),channel))
                        if record is None:
                            continue
                        stable=int.from_bytes(hashlib.sha256(
                            f"{seed}|{team}|{p['Name']}|{channel}".encode()).digest()[:8],'little')
                        yd=draw_gains(np.random.default_rng(stable),opportunities,mean,record)
                        if channel=='receiving':
                            recyd=yd
                        else:
                            yd*=defense_factors[j]*rush_eff[j]*role_factor(p['Name'],team,opp,'rush_ypc')*game_eff.get('rb_ypc',1.)
                            rushyd=yd
                        stat_draws.setdefault(f'__EXPLOSIVE_PLAYS__|{team}',[]).append(
                            dict(player=str(p['Name']),channel=channel,
                                 observations=record['observations'],explosive_rate=record['explosive_rate']))
                player_rec[j]=(tt,recs,recyd); player_rush[j]=(cc,rushyd)
                team_rec_yd+=recyd; team_comp+=recs

            # Explicit accounting-only OTHER receiver bucket.
            oth_t=targ[:,-1]
            team_catch_rate=float(np.clip(comp_pg/max(pass_pg,1)*game_eff.get('catch_rate',1.),.35,.82))
            oth_c=rng.binomial(oth_t,team_catch_rate)
            oth_y=np.where(oth_c>0,rng.gamma(np.maximum(oth_c,1)*2.0,4.5),0.)
            team_comp+=oth_c; team_rec_yd+=oth_y
            if possession_world is not None:
                # A drive that ended in a PASS TD must have a genuine catch.
                # The player-allocation step may miss all passes by random
                # chance; convert ONLY an existing incomplete target into a
                # catch, preserving attempts, targets and pass-yard identity.
                for scenario in np.flatnonzero(
                        possession_world['pass_tds']>team_comp):
                    needed=int(possession_world['pass_tds'][scenario]-
                               team_comp[scenario])
                    for _ in range(needed):
                        available=[int(player_rec[j][0][scenario]-
                                       player_rec[j][1][scenario])
                                   for j in player_rec]
                        available.append(int(oth_t[scenario]-oth_c[scenario]))
                        best=int(np.argmax(available))
                        if available[best]<=0:
                            raise ValueError("Drive passing TD has no real target to complete")
                        # Conservative provisional reception gain; future PBP
                        # version must distribute drive terminal yardage.
                        gained=6.0
                        if best==len(player_rec):
                            oth_c[scenario]+=1
                            oth_y[scenario]+=gained
                        else:
                            player_rec[best][1][scenario]+=1
                            player_rec[best][2][scenario]+=gained
                        team_comp[scenario]+=1
                        team_rec_yd[scenario]+=gained
            # When some team's receivers are absent from the DK/player pool,
            # routing all missing QB passing yards to the modeled receivers
            # can overcredit a high-target player. An experimental OTHER-only
            # allocation first absorbs limited yards on REAL other catches.
            # This cannot create new targets, catches or touchdowns.
            hist_ypa=pass_yd_pg/max(pass_pg,1)
            desired_team_yards=hist_ypa*personnel_y*attempts
            oth_y,team_rec_yd,other_yd_shift=reconcile_other_yards(
                oth_y,oth_c,team_rec_yd,desired_team_yards,
                strength=other_yard_strength)
            generated_ypa=team_rec_yd/np.maximum(attempts,1)
            scale=np.clip(hist_ypa*personnel_y/np.maximum(generated_ypa,.1),.72,1.35)
            stat_draws[f'__YARD_RECONCILIATION__|{team}']={
                'other_receiver_yards_adjustment':other_yd_shift,
                'yards_scale_factor':scale,
                'mean_other_receiver_yards_adjustment':float(other_yd_shift.mean()),
                'mean_receiver_yard_scale_factor':float(scale.mean()),
                'fraction_receiver_yards_scaled_up_20pct':float((scale>1.2).mean()),
                'strength':float(other_yard_strength),
                'mode':('EXPERIMENTAL_OTHER_BUCKET_FIRST'
                        if other_yard_strength else 'CURRENT_UNIFORM_RECIPIENT_SCALE'),
                'warning':'Experimental: not active in one-click lineup scoring'
            }
            team_rec_yd*=scale
            oth_y*=scale
            for j in player_rec:
                # Rebalance team QB passing yardage toward actual defender
                # concessions only after the regular pregame YPA correction;
                # skill receiving yards and QB yards remain EXACTLY shared.
                old_yd=player_rec[j][2]*scale
                new_yd=old_yd*defense_factors[j]
                player_rec[j]=(player_rec[j][0],player_rec[j][1],new_yd)
                team_rec_yd+=new_yd-old_yd

            if role_effects:
                # Apply QB efficiency to the shared yard total, and receiver
                # YPT as relative shares within that budget (no double counting).
                pass_eff*=role_factor(qname,team,opp,"pass_ypa")
                recv_eff=[f*role_factor(p["Name"],team,opp,"receive_ypt")
                          for f,(_,p) in zip(recv_eff,skill.iterrows())]
            pass_eff*=game_eff.get('pass_ypa',1.)
            if (component_strength or role_effects or game_eff) and (pass_eff != 1.0 or
                                       any(f != 1.0 for f in recv_eff)):
                # Apply defense-induced QB pass YPA exactly once to the shared
                # team passing yardage total. Reweight individual receiver YPT
                # within that same passing budget; don't award the QB separate
                # bonus yards on top of his receivers' yards.
                pass_target = team_rec_yd * pass_eff
                weighted = {j:player_rec[j][2]*recv_eff[j]
                            for j in player_rec}
                weighted_sum = oth_y.copy()
                for v in weighted.values():
                    weighted_sum += v
                ratio = np.divide(pass_target, weighted_sum,
                                  out=np.ones_like(pass_target),
                                  where=weighted_sum > 0)
                oth_y = oth_y * ratio
                team_rec_yd = oth_y.copy()
                for j in player_rec:
                    old=player_rec[j]
                    rec_yd=weighted[j]*ratio
                    player_rec[j]=(old[0],old[1],rec_yd)
                    team_rec_yd += rec_yd

            # Cache each scenario's completed passes; TD catches must be actual catches.
            rec_counts=np.column_stack([player_rec[j][1] for j in player_rec] + [oth_c])
            # Shared TD/turnover scoring uses historical rates only.
            rush_td_prior=max(.3,team_rush*.035)
            expected_td,fg_mean=_team_scoring_budget(pass_td_pg,rush_td_prior)
            original_td_prior=float(expected_td)
            team_td_evidence=env.get("expected_offensive_tds")
            if team_td_evidence is not None:
                # Actual pregame team scoring matters in addition to selected
                # QB rates. Keep the combination conservative until historical
                # out-of-time calibration identifies a defensible weight.
                expected_td=float(np.clip(
                    .65*expected_td+.35*float(team_td_evidence),.35,4.8))
            if game_matchup_strength and defense_td_delta:
                # Measured excess touchdowns allowed above prior opponents'
                # OWN historical norm. No direct DK-point adjustments and no
                # doubling of passing/receiving TDs: scoring is allocated once
                # from this shared team budget below.
                expected_td=float(np.clip(
                    expected_td+defense_td_delta,.35,4.8))
            market_key=tuple(sorted((team,opp)))
            market_info=market_game_totals.get(market_key) or {}
            market_line=market_info.get("total_points")
            if market_weight and market_line is not None:
                if not str(market_info.get("source") or "").startswith(
                        "nflverse schedules sourced pregame"):
                    raise ValueError("Market weight requires actual nflverse pregame source")
                if market_team_points:
                    expected_td=team_market_tds(expected_td,fg_mean,market_team_points[team],
                                                weight=market_weight)
                else:
                    expected_td=market_tds_prior(expected_td,fg_mean,market_line,
                                                 weight=market_weight)
            # Tie touchdown opportunities to the *same simulated offensive plays*.
            # A binomial draw avoids the independent Poisson tail that previously
            # produced 10-11 offensive TDs while keeping a plausible high-scoring tail.
            # Eight is a conservative guardrail, not a claim of a fitted NFL maximum.
            td_probability=float(np.clip(expected_td/max(expected_plays,1.),.002,.095))
            if draft_personnel:
                # Change the shared team TD budget, not just the QB fantasy score.
                pass_td_fraction=float(np.clip(pass_td_pg/max(pass_td_pg+rush_td_prior,.1),.35,.78))
                td_probability=np.clip(td_probability*(1+pass_td_fraction*(personnel_td-1)),.002,.095)
            total_td=np.minimum(rng.binomial(team_plays,td_probability),8)
            fgs=rng.poisson(fg_mean,size=ns)
            if possession_world is not None:
                total_td=(possession_world['pass_tds']+
                          possession_world['rush_tds']).astype(np.int32)
                fgs=possession_world['field_goals'].astype(np.int32)
                expected_td=float(np.mean(total_td))
                fg_mean=float(np.mean(fgs))
                td_probability=float(expected_td/max(np.mean(team_plays),1.))
            stat_draws[f'__TEAM_SCORING__|{team}']={
                'scoring_source':(
                    'pregame_nflverse_possession_game_clock_drive_outcomes'
                    if possession_world is not None else
                    ('pregame_nflverse_team_scoring_plus_QB_observed_shrinkage'
                     if team_td_evidence is not None else 'historical_QB_rates_only')),
                'source_team_expected_tds':(
                    float(team_td_evidence) if team_td_evidence is not None else None),
                'prior_expected_tds_before_team_scoring':original_td_prior,
                'team_scoring_model_weight':.35 if team_td_evidence is not None else 0.,
                'team_scoring_calibrated':False,
                'opponent_relative_td_delta':defense_td_delta,
                'opponent_script_center':(
                    script_center if ti==0 else -script_center),
                'expected_offensive_tds':float(expected_td),
                'market_total_line':market_line,
                'market_implied_team_points':market_team_points.get(team),
                'market_spread_used':bool(market_weight and market_team_points),
                'market_weight':float(market_weight) if market_line is not None else 0.,
                'market_scored':bool(market_weight and market_line is not None),
                'td_probability_per_team_play':float(np.mean(td_probability)),
                'expected_field_goals':float(fg_mean),
                'simulated_offensive_tds':total_td,
                'simulated_field_goals':fgs,
                'simulated_offensive_points':7*total_td+3*fgs,
            }
            pass_share=np.clip(pass_td_pg/max(pass_td_pg+rush_td_prior,.1),.35,.78)
            if team_td_evidence is not None:
                observed_pass=float(env["expected_passing_tds"])
                observed_rush=float(env["expected_rushing_tds"])
                observed_share=observed_pass/max(observed_pass+observed_rush,.10)
                pass_share=float(np.clip(
                    .65*pass_share+.35*observed_share,.35,.78))
            if draft_personnel:
                pass_share=np.clip(pass_share*personnel_td/(1-pass_share+pass_share*personnel_td),.25,.85)
            pass_td=rng.binomial(total_td,pass_share)
            if possession_world is not None:
                pass_td=possession_world['pass_tds'].astype(np.int32)
            # A passing touchdown must be a completed pass. Preserve the team
            # touchdown budget by moving any excess to rushing opportunities.
            # A TD must be backed by an actual reception or carry. Under a
            # very low-volume simulated game, a Poisson team scoring draw can
            # exceed the number of eligible scoring events. Constrain the draw
            # before allocating it instead of raising a capacity exception.
            total_capacity=team_comp.astype(np.int64)+np.asarray(rushes,dtype=np.int64)
            if possession_world is not None:
                if np.any(total_td>total_capacity):
                    raise ValueError("Drive touchdown result exceeds target/carry capacity")
                if np.any(pass_td>team_comp) or np.any(total_td-pass_td>rushes):
                    raise ValueError("Drive terminal touchdown has no matching pass or rush")
            total_td=np.minimum(total_td,total_capacity)
            min_pass=np.maximum(0,total_td-np.asarray(rushes,dtype=np.int64))
            max_pass=np.minimum(total_td,team_comp.astype(np.int64))
            pass_td=np.clip(pass_td,min_pass,max_pass)
            rush_td=total_td-pass_td
            # All downstream team/DST audits must reflect the feasible TD draw.
            stat_draws[f'__TEAM_SCORING__|{team}']['simulated_offensive_tds']=total_td
            stat_draws[f'__TEAM_SCORING__|{team}']['simulated_offensive_points']=7*total_td+3*fgs
            int_rate=np.clip(int_pg/max(pass_pg,1),.005,.065); ints=rng.binomial(attempts,int_rate)
            if possession_world is not None:
                ints=possession_world['interceptions'].astype(np.int32)
                if np.any(ints>attempts):
                    raise ValueError("Drive interceptions exceed simulated pass attempts")

            # Allocate scores using *scenario-specific* opportunity rather than
            # fixed pregame target/carry shares. This preserves correlation:
            # a player drawing extra targets/carries in a simulated game also
            # earns more touchdown chances in that same game.
            # The rushing allocation explicitly includes the QB, previously
            # assigned zero rushing TDs regardless of his rushing workload.
            rec_td_full=np.zeros((ns,len(skill)+1),dtype=np.int16)
            if receiving_td_weight:
                receiving_td_multiplier=np.append(
                    receiving_td_efficiency**float(receiving_td_weight),1.)
            else:
                receiving_td_multiplier=None
            redzone_receiving=np.append([
                factor_for(redzone_lookup,team,str(p["Name"]),"receiving")
                for _,p in skill.iterrows()],1.)
            redzone_rushing=np.append([
                factor_for(redzone_lookup,team,str(p["Name"]),"rushing")
                for _,p in skill.iterrows()], [
                    factor_for(redzone_lookup,team,qname,"rushing"),1.])
            # Role matchup TD factors modify which real opportunities score,
            # never increase the market-conditioned team touchdown budget.
            role_receiving_td=np.append([role_factor(p["Name"],team,opp,"receive_td_rate")
                                        for _,p in skill.iterrows()],1.)
            role_rushing_td=np.append([role_factor(p["Name"],team,opp,"rush_td_rate")
                                      for _,p in skill.iterrows()],[1.,1.])
            if role_effects:
                stat_draws[f"__FINAL_ROLE_DEFENSE__|{team}"]={
                    "opponent":opp,
                    "receiver_td_factors":dict(zip(skill["Name"].astype(str),role_receiving_td[:-1])),
                    "rusher_td_factors":dict(zip(skill["Name"].astype(str),role_rushing_td[:-2])),
                    "team_td_budget_preserved":True,
                }
            if redzone_strength:
                stat_draws[f'__REDZONE_OPPORTUNITY__|{team}']={
                    'source':'nflverse pregame player GSIS red-zone target and goal-line carry usage',
                    'strength':float(redzone_strength),
                    'team_receiving_factors':dict(zip(
                        skill["Name"].astype(str),redzone_receiving[:-1])),
                    'team_rushing_factors':dict(zip(
                        skill["Name"].astype(str),redzone_rushing[:-2])),
                    'qb_goal_line_factor':float(redzone_rushing[-2]),
                    'total_team_tds_unchanged':True,
                    'production_enabled':False,
                }
            stat_draws[f'__RECEIVING_TD_EFFICIENCY__|{team}']={
                'strength':float(receiving_td_weight),
                'actual_pre_game_catch_td_factors':dict(
                    zip(skill['Name'].astype(str),receiving_td_efficiency.tolist())),
                'changes_live_scoring':bool(receiving_td_weight),
                'source':'nflverse historical per-catch receiving TD; shrink 40 catch prior',
            }
            rush_td_full=np.zeros((ns,len(skill)+2),dtype=np.int16)
            qb_carries=carr[:,-2]
            for si in range(ns):
                if pass_td[si]:
                    # Target share alone can assign a receiving TD to a player
                    # with zero catches or multiple TDs on one reception.
                    # Use actual catches as capacity and scoring opportunity.
                    catches=rec_counts[si]
                    weights=np.asarray(catches,dtype=float)+.05*(catches>0)
                    if role_effects:
                        weights*=role_receiving_td
                    if redzone_strength:
                        weights*=redzone_receiving
                    if receiving_td_multiplier is not None:
                        # Does NOT create an extra TD, move a TD to a player
                        # without a catch, or change the team's TD count.
                        weights*=receiving_td_multiplier
                    rec_td_full[si]=_td_allocation_with_capacity(
                        rng,int(pass_td[si]),weights,catches)
                if rush_td[si]:
                    # TD share is driven by both scenario carries and observed
                    # goal-line effectiveness; a QB's scramble share is not
                    # automatically his share of goal-line carries.
                    rush_weights=np.asarray(carr[si],dtype=float)
                    skill_tds=np.array([max(0.,_safe(z.get('rushing_tds_pg') if z is not None else 0,0)) for z in rr])
                    skill_hist=np.maximum(carry_rates,.25)
                    skill_factors=np.clip((skill_tds+.10)/(skill_hist*.065+.10),.55,2.0)
                    qb_td_pg=max(0.,_safe(qr.get('rushing_tds_pg') if qr is not None else 0,0))
                    # Empirical-Bayes shrinkage: limited rushing-TD observations must not
                    # turn ordinary QB carries into near-automatic goal-line TDs.
                    # Use a 4.5% rushing-TD-per-carry prior over 30 carries.
                    qb_games=max(1.,_safe(qr.get('games_played') if qr is not None else 0,1))
                    qb_hist_carries=max(0.,qb_carry)*qb_games
                    qb_hist_tds=qb_td_pg*qb_games
                    qb_smoothed_rate=(qb_hist_tds+30.*.045)/(qb_hist_carries+30.)
                    qb_factor=float(np.clip(qb_smoothed_rate/.065,.35,1.6))
                    rush_weights*=np.append(skill_factors,[qb_factor, .75])
                    if role_effects:
                        rush_weights*=role_rushing_td
                    if redzone_strength:
                        rush_weights*=redzone_rushing
                    # Only runners with carries in this simulation may score.
                    rush_weights=np.where(np.asarray(carr[si])>0,rush_weights,0.)
                    if rush_weights.sum()<=0: rush_weights=np.asarray(carr[si],dtype=float)
                    rush_weights/=rush_weights.sum()
                    rush_td_full[si]=_td_allocation_with_capacity(
                        rng,int(rush_td[si]),rush_weights,carr[si])
            rec_td_alloc=rec_td_full[:,:len(skill)]
            rush_td_alloc=rush_td_full[:,:len(skill)]
            qb_rush_td=rush_td_full[:,-2]
            oth_rec_td=rec_td_full[:,-1]
            oth_rush_td=rush_td_full[:,-1]

            # Explicit accounting-only OTHER rusher. Never enters DFS eligibility.
            modeled_ypc=[]
            for z in rr:
                c=max(_safe(z.get('carries_pg') if z is not None else np.nan,0),.1)
                modeled_ypc.append(_safe(z.get('rushing_yards_pg') if z is not None else np.nan,c*4.0)/c)
            oth_ypc=float(np.clip(np.nanmean(modeled_ypc) if modeled_ypc else 4.0,2.5,6.5))
            oth_rush_y=np.where(oth_carries>0,
                                np.maximum(0.,rng.normal(oth_carries*oth_ypc,
                                np.sqrt(np.maximum(oth_carries,1))*1.8,ns)),0.)

            stat_draws[f"__OTHER_RECEIVER__|{team}"]={
                'targets':oth_t,'receptions':oth_c,'receiving_yards':oth_y,'receiving_tds':oth_rec_td}
            stat_draws[f"__OTHER_RUSHER__|{team}"]={
                'carries':oth_carries,'rushing_yards':oth_rush_y,'rushing_tds':oth_rush_td}

            # Fail closed if team accounting does not conserve the simulated football totals.
            modeled_rec=np.sum([player_rec[j][1] for j in player_rec],axis=0) if player_rec else np.zeros(ns)
            modeled_rec_y=np.sum([player_rec[j][2] for j in player_rec],axis=0) if player_rec else np.zeros(ns)
            if not np.array_equal(team_comp,modeled_rec+oth_c):
                raise ValueError(f'V3.4 completion conservation failed for {team}')
            if not np.allclose(team_rec_yd,modeled_rec_y+oth_y,atol=.001):
                raise ValueError(f'V3.4 passing-yard conservation failed for {team}')
            if not np.array_equal(pass_td,np.sum(rec_td_alloc,axis=1)+oth_rec_td):
                raise ValueError(f'V3.4 passing-TD conservation failed for {team}')
            skill_carries=np.sum(carr[:,:len(skill)],axis=1) if len(skill) else np.zeros(ns,dtype=int)
            if not np.array_equal(rushes,skill_carries+carr[:,-2]+oth_carries):
                raise ValueError(f'V3.4 rush-attempt conservation failed for {team}')
            if not np.all(rec_td_full<=rec_counts):
                raise ValueError(f'V3.6 receiving TDs exceed catches for {team}')
            if not np.all(rush_td_full<=carr):
                raise ValueError(f'V3.6 rushing TDs exceed carries for {team}')
            if not np.array_equal(pass_td,np.sum(rec_td_full,axis=1)):
                raise ValueError(f'V3.6 passing TD conservation failed for {team}')
            if not np.array_equal(rush_td,np.sum(rush_td_alloc,axis=1)+qb_rush_td+oth_rush_td):
                raise ValueError(f'V3.4 rushing-TD conservation failed for {team}')

            if draft_personnel:
                ledger=stat_draws[f"__DRAFT_PERSONNEL__|{team}"]
                ledger["mean_other_targets"]=float(oth_t.mean())
                ledger["mean_other_receiving_yards"]=float(oth_y.mean())
                ledger["mean_other_receiving_tds"]=float(oth_rec_td.mean())
                ledger["named_target_means"]={str(p["Name"]):float(targ[:,j].mean()) for j,(_,p) in enumerate(skill.iterrows())}
                ledger["mean_passing_yards"]=float(team_rec_yd.mean())
                ledger["mean_passing_tds"]=float(pass_td.mean())
                for entry in ledger["questionable_worlds"]:
                    j=skill["Name"].astype(str).tolist().index(entry["player"])
                    for label,which in (("active",masks[:,j]),("inactive",~masks[:,j])):
                        entry[label]={"mean_passing_yards":float(team_rec_yd[which].mean()),
                            "mean_passing_tds":float(pass_td[which].mean()),
                            "named_target_means":{str(p["Name"]):float(targ[which,k].mean()) for k,(_,p) in enumerate(skill.iterrows())}}
            # Record team passing even if DraftKings has no eligible QB for this
            # team. This is accounting only, never a selectable DFS player.
            # Receiver TDs and opposing DST scores depend on these team events.
            qidx=name_index.get((qname,team,'QB')) if qbrow is not None else None
            if qidx is None:
                stat_draws[f'__OTHER_QB_PASSING__|{team}']={
                    'pass_attempts':attempts,
                    'completions':team_comp,
                    'passing_yards':team_rec_yd,
                    'passing_tds':pass_td,
                    'interceptions':ints,
                    'sacks_taken':sacks,
                    'carries':carr[:,-2],
                    'rushing_tds':qb_rush_td,
                }
            # QB DK score.
            if qidx is not None:
                qb_carries=carr[:,-2]; qb_ypc=_safe(qr.get('rushing_yards_pg') if qr is not None else np.nan,15)/max(qb_carry,.5)
                qb_rushyd=np.where(qb_carries>0,rng.normal(qb_carries*qb_ypc,np.sqrt(np.maximum(qb_carries,1))*2.2,ns),0.)
                dk=.04*team_rec_yd+4*pass_td-ints+.1*qb_rushyd+6*qb_rush_td+3*(team_rec_yd>=300)+3*(qb_rushyd>=100)
                out[:,qidx]=dk.astype(np.float32)
                stat_draws[str(qbrow['Name'])]={'pass_attempts':attempts,'completions':team_comp,'passing_yards':team_rec_yd,'passing_tds':pass_td,'interceptions':ints,'sacks_taken':sacks,'carries':qb_carries,'rushing_yards':qb_rushyd,'rushing_tds':qb_rush_td}

            for j,(_,p) in enumerate(skill.iterrows()):
                idx=name_index.get((str(p['_name']),team,str(p['Position'])))
                if idx is None: continue
                tt,recs,recyd=player_rec[j]; cc,rushyd=player_rush[j]
                rtd=rec_td_alloc[:,j]; utd=rush_td_alloc[:,j]
                dk=recs+.1*recyd+6*rtd+.1*rushyd+6*utd+3*(recyd>=100)+3*(rushyd>=100)
                out[:,idx]=dk.astype(np.float32)
                stat_draws[str(p['Name'])]={'targets':tt,'receptions':recs,'receiving_yards':recyd,'receiving_tds':rtd,'carries':cc,'rushing_yards':rushyd,'rushing_tds':utd}

            # Opposing DST derives from this exact offensive scenario.
            didx_candidates=x.index[(x.TeamAbbrev==opp)&(x.Position.astype(str)=='DST')].tolist()
            if didx_candidates:
                didx=didx_candidates[0]
                # Fumble recoveries/defensive TDs are rare events tied partly to sacks/turnovers.
                fum=(possession_world['fumbles_lost'].astype(np.int32)
                     if possession_world is not None else
                     rng.binomial(np.maximum(sacks,0),.075))
                takeaways=ints+fum
                def_td=rng.binomial(np.minimum(takeaways,1),.075)
                saf=rng.binomial(1,.012,size=ns)
                pts_allowed=7*total_td+3*fgs+2*saf
                dst_dk=sacks+2*ints+2*fum+6*def_td+2*saf+_pa_points(pts_allowed)
                out[:,didx]=dst_dk.astype(np.float32)
                stat_draws[str(x.loc[didx,'Name'])]={'sacks':sacks,'interceptions':ints,'fumble_recoveries':fum,'defensive_tds':def_td,'safeties':saf,'points_allowed':pts_allowed}
            processed.add(team)
        if wr_role_team_rng_isolated:
            rng=original_game_rng

    # Verify that skill-player non-touchdown points were actually generated.
    # A previous broken deployment returned only 0/6/12 scores while passing
    # through the older mean>0 gate.  That result must never reach an optimizer.
    broken=[]
    for _, row in x[x['Position'].astype(str).isin(['RB','WR','TE'])].iterrows():
        name=str(row['Name'])
        stats=stat_draws.get(name)
        if stats is None:
            broken.append(f"{name}: no simulated football stats")
            continue
        non_td=(np.asarray(stats['receptions'],float)
                +.1*np.asarray(stats['receiving_yards'],float)
                +.1*np.asarray(stats['rushing_yards'],float))
        idx=name_index.get((str(row['_name']),str(row['TeamAbbrev']),str(row['Position'])))
        if idx is None:
            broken.append(f"{name}: missing lineup index")
            continue
        td=np.asarray(stats['receiving_tds'],float)+np.asarray(stats['rushing_tds'],float)
        if not np.allclose(out[:,idx],non_td+6*td
                           +3*(np.asarray(stats['receiving_yards'])>=100)
                           +3*(np.asarray(stats['rushing_yards'])>=100),atol=.0001):
            broken.append(f"{name}: DK scoring differs from simulated stats")
        elif (not bool(row.get('football_only',False))
              and float(np.mean(non_td))<0.15 and float(np.mean(td))>0.02):
            # This guard blocks bogus TD-only fantasy punts in the SALARY
            # selection pool. Football-only low-volume teammates are never
            # exported to the optimizer; their TD counts are still checked
            # against actual simulated catches/carries by team invariants.
            broken.append(f"{name}: TD-only output (non-TD mean={np.mean(non_td):.3f})")
    if broken:
        raise ValueError('V3.4 skill allocation validation failed: '
                         +'; '.join(broken[:18])
                         + '. No lineup CSV will be generated. Inspect nflverse baselines and team allocation.')

    # Fail closed on players that could not be generated rather than silently inventing points.
    means=out.mean(axis=0)
    missing=(means==0)&(~x.Position.astype(str).eq('DST'))&(pd.to_numeric(x.proj,errors='coerce').fillna(0)>1)
    if missing.any():
        names=x.loc[missing,'Name'].astype(str).tolist()[:15]
        raise ValueError('Stat-driven engine could not match observed-stat baselines for: '+', '.join(names))
    x['simulation_engine']='Stat-driven football simulation'
    x['portfolio_relevant']=True
    x['sim_p99_sanity']=np.percentile(out,99,axis=0); x['sim_max_sanity']=out.max(axis=0)
    if football_only_players is not None:
        # Filter the modeled-but-not-salary-selectable players AFTER the entire
        # shared football world (including QB and DST) has been simulated.
        # The football-only box-score distributions remain in stat_draws for
        # auditing, but are impossible to select in DraftKings lineup builds.
        select=~x['football_only'].fillna(False).to_numpy(bool)
        if not select.any():
            raise ValueError("Full football universe removed all eligible DK players")
        x=x.loc[select].copy().reset_index(drop=True)
        out=out[:,select]
        # pandas concat with internal teammates adds their provenance fields
        # to EVERY row. Remove those research-only fields from the public
        # eligible-DK result, preserving exactly the preexisting schema.
        output_cols=list(dict.fromkeys(original_dk_columns+
            ['_name','simulation_engine','portfolio_relevant',
             'sim_p99_sanity','sim_max_sanity']))
        x=x.loc[:,output_cols].copy()
    return x,out,stat_draws
