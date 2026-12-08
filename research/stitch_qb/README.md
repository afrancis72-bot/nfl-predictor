# Quarterback module: integration and validation

`qb_engine.py` needs Python 3.10+ and numpy. **Status: tested on synthetic football only. It has not been run on NFL data, so it makes no accuracy claim yet.**

```
python -m unittest -v test_qb_engine
```

## 1. Review of the previous engine's allocation

Glitch's finding is correct, and it is a design error. (Reviewed from the redesign PDF; `nfl_engine.py` and Glitch's fix were not available.)

| Fault | Cause | Fix here |
|---|---|---|
| Player targets exceed team targets | Each player's share had its own Beta posterior and own binomial draw. Nothing forced shares to sum to 1. | `allocate()`: one Dirichlet-multinomial draw per team, plus an `OTHER` bucket. The sum is exact. |
| Receiving TDs exceed receptions | TDs came from an opportunity rate, separately from catches. | TDs are drawn out of simulated catches. |
| QB and receiver totals disagree | There was no QB, so nothing tied them together. | The QB line is the sum of his receivers' lines. |

**Check for Glitch:** if the fix caps or rescales totals *after* drawing, replace it with `allocate()`. Capping makes the totals legal but biases stars downward and distorts teammate correlation. Use `allocate()` for RB carries too, with `other_carries` as the total.

## 2. How each requirement is met

| Requirement | Mechanism |
|---|---|
| All QB passing and rushing statistics | 15 learned components (`SPECS`) |
| States across weeks and seasons | Weekly and offseason forgetting, learned per factor |
| QB-receiver tendencies, QB changes | `qbpos` and `qbrecv` target factors; `qb` factor on catch rate, yards and TDs |
| Starter, spot starter, relief | `role` factor, learned exit probability, historical exit timing |
| Defense and changing offenses | `def`, `defpos`, `team`, `league` factors |
| No manual performance coefficients | Strength and forgetting chosen by one-step-ahead likelihood. A factor that does not pay for itself is switched off. Grids, the 3-point AIC penalty and safety limits are fixed settings. |
| Reconciliation | By construction, in every simulation |
| No leakage | `simulate()` accepts only `Pregame`, which has no outcome fields; a poison test covers the whole loop |
| Updated vs frozen | `walk_forward()` freezes only QB factors, so the comparison isolates QB learning |
| Error diagnosis | `diagnose()` splits each miss exactly: plays, tenure, dropback rate, attempts, completion rate, yards or TDs |

## 3. Required data

| Source | Fields |
|---|---|
| Play-by-play | `game_id play_id season week posteam defteam play_type pass_attempt sack qb_scramble rush_attempt complete_pass interception passing_yards rushing_yards pass_touchdown rush_touchdown two_point_attempt passer_player_id receiver_player_id rusher_player_id` |
| Weekly rosters | `season week team gsis_id position status` (`ACT` = active on game day) |
| Starters | `{(game_id, team): qb_id}`, **as announced before kickoff** |

Two leakage traps:
- **Do not infer starters from the box score** or use snap counts to decide who was active. Both are known only afterwards.
- `ACT` is known about 90 minutes before kickoff. If you forecast earlier, use the report you had then.

## 4. Integration

```python
import qb_engine as Q

games = Q.load_nflverse(pbp_files, roster_files, starters)
engine = Q.QBEngine().fit(games)          # completed games only

pre = Q.Pregame(2026, 14, "KC", "DEN", starter_id, backup_id, active_receivers)
sim = engine.simulate(
    pre, n=10000,
    plays=team_plays_mean,                # optional: your team-volume layer
    dropback=dropback_rate,               # optional
    shares=target_shares,                 # optional: your Beta-Binomial posterior means
    rec_rates={wr_id: {"catch": .66, "ypc": 12.1, "ptd": .06}},  # optional
)
engine.observe(completed_week_games)      # after the week, once
```

1. Use `sim["receivers"]` as the **only** receiving simulation. Running the old one alongside brings the mismatch back.
2. Split `sim["other_carries"]` among non-QB runners with `allocate()`.
3. Compute fantasy points from simulated statistics, then build lineups.
4. If you pass `rec_rates`, they must **not** already include defense or QB effects, or those count twice.

## 5. Validation

```python
for season in (2024, 2025, 2026):
    rows, diag = Q.walk_forward(games, season)
    Q.report(rows)
    Q.report([r for r in rows if r["known"]])            # excludes QBs new that season
    Q.report([r for r in rows if r["role"] == "spot"])   # after a QB change
    print(Q.diagnosis_summary(diag))
```

Agree these before running. Accept only if all hold:

| # | Criterion | Threshold |
|---|---|---|
| 1 | Reconciliation violations | Exactly 0 |
| 2 | Poison test | Identical forecasts |
| 3 | Loaded totals vs official box scores | Within 1% per statistic per season; investigate every skipped game |
| 4 | Updated vs frozen, `pass_yards` and `attempts` CRPS | 95% interval above 0 in at least 2 of 3 seasons, none significantly negative |
| 5 | Same, `known` QBs only | Pooled gain above 0 |
| 6 | Updated vs trailing 8 starts | 95% interval above 0 for `pass_yards` and `dk_points` |
| 7 | 80% coverage of `pass_yards` and `attempts` | 0.76 to 0.84 (low-count statistics naturally run higher) |
| 8 | Bias of `pass_yards` | Within 3% of the mean |

Criterion 5 matters because a frozen model knows nothing about rookies, so beating it on them is easy. All three seasons have already been examined, so the real test is forecasts logged from now on, and any edge claim needs prop lines.

## 6. Known limits

- Teams are simulated separately, so game script and opposing-QB correlation are missing. Feed spread and total in through `plays` and `dropback`.
- Target shares are fitted per player and then normalized, so the fit is approximate.
- Dispersion is league-wide, so uncertainty for a QB with little history is probably understated.
- Catches cannot lose yards. Kneel-downs count as QB carries.
- Trick passes by non-QBs, and runs by a QB other than the one who last dropped back, are not credited to them.
- Fumbles and two-point plays are not modelled.