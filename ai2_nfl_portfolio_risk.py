"""Evidence-sensitive NFL Classic portfolio risk policy.

This operates AFTER simulating players; it does not fabricate scores or infer a
depth chart. NFL Classic portfolios must diversify meaningful uncertainty:
a cheap reserve/backup-like RB can have upside without being treated as a
stable starting runner. User approval and injury verification remain required.
"""
from itertools import combinations
from math import floor, isfinite

DEFAULT_MAX_EXPOSURE = 0.28
UNCERTAIN_RB_EXPOSURE = 0.12
RETURN_COMPETITION_EXPOSURE = 0.08
MAX_SHARED_PLAYERS = 4
VALUE_SALARY_THRESHOLD = 5500
MAX_PAIR_APPEARANCES = 2
MAX_TRIPLE_APPEARANCES = 1


def _finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if isfinite(value) else None


def uncertain_running_back_reason(player):
    """Conservative evidence-based workload flag, not a depth-chart claim.

    Raw observed pregame data must be present; simulated injury-driven
    opportunity cannot on its own establish a sustainable workload.
    """
    if str(player.get("Position", "")).upper() != "RB":
        return None
    if player.get("emerging_role_limited") is True:
        return ("Emerging two-game role: needs official current-week confirmation; "
                + str(player.get("emerging_role_evidence") or ""))
    returning = str(player.get("return_competition_reason") or "").strip()
    if returning:
        return "Returning starter/teammate workload uncertainty: " + returning
    games = _finite(player.get("observed_games"))
    carries = _finite(player.get("observed_carries_pg"))
    targets = _finite(player.get("observed_targets_pg"))
    yards = _finite(player.get("observed_rushing_yards_pg"))
    modeled = _finite(player.get("projected_touches"))
    if games is None or games < 3 or any(x is None for x in (carries, targets, yards)):
        return None
    observed_touches = carries + targets
    recent_n = _finite(player.get("observed_recent_four_games"))
    recent_yards = _finite(player.get("observed_recent_four_rush_yd_pg"))
    recent_carries = _finite(player.get("observed_recent_four_carries_pg"))
    recent_targets = _finite(player.get("observed_recent_four_targets_pg"))
    # Unweighted recent game volume provides a cross-check when one spike
    # distorts recency-weighted historical projections.
    if (recent_n is not None and recent_n >= 4
            and all(x is not None for x in (recent_yards,recent_carries,recent_targets))
            and recent_yards < 35 and recent_carries < 12
            and recent_targets < 4):
        return (f"Limited last-four-game rushing role: {recent_yards:.1f} "
                f"rushing yards, {recent_carries:.1f} carries and "
                f"{recent_targets:.1f} targets per game; "
                "backup/rotation workload needs current-week verification")
    # A player who historically carries infrequently is not automatically a
    # featured back after one injury-dependent spike.
    if carries < 8 and yards < 40 and targets < 4:
        return (f"Limited observed RB rushing role: {carries:.1f} carries, "
                f"{yards:.1f} rushing yards, {targets:.1f} targets per game "
                f"across {int(games)} weighted source games")
    if modeled is not None and observed_touches < 12 and modeled > observed_touches * 1.60:
        return (f"Projected {modeled:.1f} touches exceeds observed "
                f"{observed_touches:.1f} touches by >60% without a verified "
                "current-week lead-back role")
    return None


def maximum_player_appearances(player, lineup_count, overall_fraction=DEFAULT_MAX_EXPOSURE, *, small_slate=False):
    """Strict whole-count exposure ceiling; special RB limit when evidenced."""
    if lineup_count < 1 or not 0 < overall_fraction <= 1:
        raise ValueError("Invalid NFL portfolio exposure parameters")
    overall = max(1, floor(lineup_count * overall_fraction))
    # A salary discount is not evidence of repeatable opportunity. No
    # automatic exception until source-verified role-change approval is wired.
    salary = _finite(player.get("Salary"))
    if not small_slate and str(player.get("Position", "")).upper() in {"QB","RB","WR","TE"} and salary is not None and salary < VALUE_SALARY_THRESHOLD:
        overall = min(overall, 1)
    if player.get("return_competition_reason"):
        return min(overall, max(1, floor(lineup_count * RETURN_COMPETITION_EXPOSURE)))
    # Emerging two-game role is an opportunity candidate, not a validated
    # full-game workhorse. Retain only limited exploratory GPP exposure.
    if player.get("emerging_role_limited") is True:
        return min(overall, max(1, floor(lineup_count * RETURN_COMPETITION_EXPOSURE)))
    if uncertain_running_back_reason(player):
        return min(overall, max(1, floor(lineup_count * UNCERTAIN_RB_EXPOSURE)))
    return overall


def overlap_conflicts(roster, selected_rosters, *, max_shared=MAX_SHARED_PLAYERS):
    keys = {str(p.get("ID")) for p in roster}
    return sum(len(keys & set(other)) > max_shared for other in selected_rosters)


def overlap_groups(scored, *, max_shared=MAX_SHARED_PLAYERS):
    """Groups of candidate indexes that cannot jointly be selected.

    Two 9-player rosters sharing >=7 players necessarily contain a repeated
    7-ID subset. One sparse set-packing constraint per repeated subset
    avoids pairwise quadratic constraints.
    """
    required = max_shared + 1
    shared = {}
    for i, item in enumerate(scored):
        ids = sorted({str(p["ID"]) for p in item["candidate"]["players"]})
        if len(ids) < required:
            continue
        for sig in combinations(ids, required):
            shared.setdefault(sig, []).append(i)
    return [indexes for indexes in shared.values() if len(indexes) > 1]


def combination_groups(scored, size):
    """Candidate incidence for repeated offensive pairs/triples."""
    groups = {}
    for i, item in enumerate(scored):
        ids = sorted({str(p["ID"]) for p in item["candidate"]["players"]
                      if str(p.get("Position","")).upper() != "DST"})
        for key in combinations(ids, size):
            groups.setdefault(key, []).append(i)
    return list(groups.values())


def offensive_keys(roster):
    return sorted({str(p["ID"]) for p in roster
                   if str(p.get("Position","")).upper() != "DST"})


def combination_conflicts(roster, selected_offenses):
    """True if adding roster would reuse an offensive pair >2 or triple >1."""
    from collections import Counter
    keys = offensive_keys(roster)
    for size, cap in ((2, MAX_PAIR_APPEARANCES), (3, MAX_TRIPLE_APPEARANCES)):
        counts = Counter(sig for other in selected_offenses
                         for sig in combinations(sorted(set(other)), size))
        if any(counts[sig] >= cap for sig in combinations(keys, size)):
            return True
    return False


def portfolio_combination_violations(rosters):
    """Independent final check; DST excluded from offensive pair/triple limits."""
    from collections import Counter
    keys = [offensive_keys(roster) for roster in rosters]
    violations = []
    for size, cap in ((2, MAX_PAIR_APPEARANCES), (3, MAX_TRIPLE_APPEARANCES)):
        counts = Counter(sig for other in keys for sig in combinations(other, size))
        violations.extend((sig, n, cap) for sig,n in counts.items() if n > cap)
    return violations


def injury_stress_report(ranked, minimum_exposure=2):
    """Deterministic zero-score stress scenario, not an injury forecast."""
    from collections import Counter
    appearances = Counter()
    names = {}
    rosters = []
    for item in ranked:
        roster = {str(p["ID"]): p for p in item["candidate"]["players"]
                  if str(p.get("Position","")).upper() != "DST"}
        rosters.append(roster)
        appearances.update(roster.keys())
        names.update({key: str(p.get("Name",key)) for key,p in roster.items()})
    results = []
    for key, count in appearances.items():
        if count < minimum_exposure:
            continue
        overlap = Counter(other for roster in rosters if key in roster
                          for other in roster if other != key)
        affected = [i+1 for i,roster in enumerate(rosters) if key in roster]
        stressed = []
        for i in affected:
            item = ranked[i-1]
            forecast = _finite(rosters[i-1][key].get("proj"))
            stressed.append({"lineup": i, "mean_minus_player_mean":
                             round(float(item["simulated_mean"])-forecast,2)
                             if forecast is not None else None})
        results.append({"player_id":key,"player":names[key],
                        "affected_lineups":affected,"affected_count":count,
                        "unaffected_lineups":len(rosters)-count,
                        "coexposures":[{"player":names[other],"affected":n,
                                        "total":appearances[other],
                                        "unaffected":appearances[other]-n}
                                       for other,n in overlap.most_common()],
                        "zero_score_sensitivity":stressed})
    return sorted(results,key=lambda x:(-x["affected_count"],x["player"]))
