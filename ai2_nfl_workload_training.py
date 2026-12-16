"""Research-only chronological training and prospective workload factors.

A target is a season/week boundary: only completed *earlier* weeks may enter
training or features. Caller must supply completed-week data; a retrospective
nflverse download is not an archived point-in-time injury/roster snapshot.
"""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
from props_data import clean_weekly, fetch_weekly, make_rates
from ai2_nfl_workload_features import build_features, forecast_factors
from ai2_nfl_learned_workload import COLS, TARGETS, train, vector


def before_week(history, season, week):
    return history[(history.season < season) |
                   ((history.season == season) & (history.week < week))].copy()


def labeled_week(history, season, week):
    """Build features before joining same-week outcomes, never the reverse."""
    prior = before_week(history, season, week)
    actual = history[(history.season == season) & (history.week == week)]
    if prior.empty or actual.empty:
        return {}, {}, {}
    rates = make_rates(prior, season, week, current_team_only=True)
    features, positions = build_features(prior, rates, season, week)
    truth = {}
    for key in features:
        obs = actual[(actual.recent_team == key[0]) &
                     (actual.player_name == key[1])]
        if len(obs) != 1:
            continue
        y = {'car': float(obs.iloc[0].carries),
             'tgt': float(obs.iloc[0].targets)}
        if all(np.isfinite(list(y.values()))) and min(y.values()) >= 0:
            truth[key] = y
    return features, positions, truth


def collect_training_rows(raw, target_season, target_week, *, first_season=2023):
    """Recreate every eligible training forecast using its own earlier weeks."""
    target_season, target_week = int(target_season), int(target_week)
    if not 1 <= target_week <= 19 or first_season > target_season:
        raise ValueError("Invalid workload training cutoff")
    history = before_week(clean_weekly(raw), target_season, target_week)
    history = history[history.season >= first_season]
    rows, weeks = [], []
    for (season, week), _ in history.groupby(['season', 'week'], sort=True):
        season, week = int(season), int(week)
        if not 5 <= week <= 18:
            continue
        features, positions, truth = labeled_week(history, season, week)
        batch = [(positions[k], vector(features[k]), truth[k])
                 for k in features if k in truth]
        if batch:
            rows.extend(batch)
            weeks.append([season, week, len(batch)])
    return rows, weeks


def fit_pregame(raw, target_season, target_week, *, first_season=2023):
    rows, weeks = collect_training_rows(raw, target_season, target_week,
                                       first_season=first_season)
    counts = {}
    for pos, stat, least in TARGETS:
        j = COLS.index('e_' + stat)
        counts[pos + ':' + stat] = sum(
            p == pos and np.isfinite(v[j]) and v[j] >= least
            for p, v, _ in rows)
    # HistGradientBoosting's existing min_samples_leaf=60 needs at least
    # two leaves' worth of examples. Refuse an insufficient training cohort.
    if min(counts.values()) < 120:
        raise ValueError(f"Insufficient workload training observations: {counts}")
    # Fingerprint the exact model inputs, including missing values and labels.
    payload = json.dumps(rows, sort_keys=True, separators=(',', ':'))
    manifest = dict(target_season=int(target_season), target_week=int(target_week),
                    first_season=int(first_season), training_weeks=weeks,
                    training_rows=len(rows), eligible_counts=counts,
                    training_sha256=hashlib.sha256(payload.encode()).hexdigest(),
                    feature_columns=list(COLS), mode='research_completed_weeks_only')
    return train(rows), manifest


def train_and_forecast(raw, target_season, target_week, *, first_season=2023):
    """Return adapter-compatible factors and provenance; no live activation."""
    models, manifest = fit_pregame(raw, target_season, target_week,
                                   first_season=first_season)
    history = before_week(clean_weekly(raw), target_season, target_week)
    rates = make_rates(history, target_season, target_week, current_team_only=True)
    factors = forecast_factors(models, history, rates, target_season, target_week)
    if not factors:
        raise ValueError("No prospective workload factors; current-team history required")
    manifest['factor_count'] = len(factors)
    return factors, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--season', required=True, type=int)
    parser.add_argument('--week', required=True, type=int)
    parser.add_argument('--first-season', type=int, default=2023)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 2023 <= args.first_season <= args.season or not 1 <= args.week <= 19:
        parser.error('Invalid season/week cutoff')
    factors, manifest = train_and_forecast(
        fetch_weekly(range(args.first_season, args.season + 1)),
        args.season, args.week, first_season=args.first_season)
    output = dict(manifest=manifest, factors=[
        dict(team=team, player=player, **channels)
        for (team, player), channels in sorted(factors.items())])
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print(json.dumps(manifest, allow_nan=False))


if __name__ == '__main__':
    main()
