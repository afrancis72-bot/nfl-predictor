"""Proposed pre-simulation QB gate. Requires independently verified source records.

Not a source collector or a QB projection engine. No fallback to historical role.
"""
from datetime import datetime, timedelta, timezone
import re

MAX_AGE = timedelta(hours=72)
RANK = {"depth_chart": 1, "official_announcement": 2}
ALIASES = {"JAC":"JAX","LA":"LAR","WAS":"WSH"}
def team(value):
    value = str(value).strip().upper()
    return ALIASES.get(value, value)
def name(value):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(value).lower()).split())
def stamp(value):
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Timestamp must include timezone")
    return dt.astimezone(timezone.utc)

def audit_starters(expected_teams, modeled_qbs, evidence, *, season, week, as_of):
    """Return explicitly actionable issues for each slate team.

    modeled_qbs: iterable (team, player) pairs from the actual simulation pool.
    evidence: source records containing season, week, team, player, kind,
      source_url, published_at. Caller must independently verify source content.
    An official announcement supersedes a generic chart; equal-rank conflicts
    at the newest timestamp fail closed. Stale/future/wrong-week records ignored.
    """
    cutoff = stamp(as_of)
    expected = {team(t) for t in expected_teams}
    modeled = {t: [] for t in expected}
    for t, p in modeled_qbs:
        t = team(t)
        if t in modeled:
            modeled[t].append(str(p))
    by_team = {t: [] for t in expected}
    for record in evidence:
        try:
            t = team(record["team"])
            pub = stamp(record["published_at"])
            kind = record["kind"]
            player = str(record["player"]).strip()
            if (t not in expected or int(record["season"]) != season
                    or int(record["week"]) != week or kind not in RANK
                    or not player or not str(record["source_url"]).startswith("https://")
                    or not timedelta(0) <= cutoff - pub <= MAX_AGE):
                continue
            by_team[t].append((RANK[kind], pub, player))
        except (KeyError, TypeError, ValueError):
            continue
    issues = {}
    for t in sorted(expected):
        rows = by_team[t]
        if not rows:
            issues[t] = "No current verified starter evidence"
            continue
        best = max((rank, pub) for rank, pub, _ in rows)
        leaders = {name(p): p for rank, pub, p in rows if (rank, pub) == best}
        if len(leaders) != 1:
            issues[t] = "Conflicting current starter evidence"
            continue
        verified_name, display = next(iter(leaders.items()))
        if len(modeled[t]) != 1 or name(modeled[t][0]) != verified_name:
            issues[t] = f"Expected {display}; modeled {', '.join(modeled[t]) or 'NONE'}"
    return issues

def require_starters(*args, **kwargs):
    issues = audit_starters(*args, **kwargs)
    if issues:
        raise ValueError("QB starter gate failed: " + "; ".join(f"{t}: {v}" for t,v in issues.items()))
