# Advanced defense module: integration and validation

Files: `def_engine.py`, `test_def_engine.py`. Needs the original `qb_engine.py`, unchanged.
**Status: synthetic football only. No NFL result, no accuracy claim.**

## 1. First: re-check the 9% quarterback result

The trailing-8 benchmark in `qb_engine.py` (Stitch's choice) is too weak. An 8-game list is penalized about 11% for being short. Synthetic passing yards:

| League | Model vs trailing 8 | League average, no QB knowledge, vs trailing 8 |
|---|---|---|
| All QBs identical (nothing to learn) | +10.3% | **+10.4%** |
| QBs genuinely differ | +10.3% | -1.9% |

So about 9% over trailing 8 cannot by itself show QB skill. The "vs league average" column can: it was -0.1% in the first league and +12.0% in the second. Replace README criterion 6 with it.

## 2. What it does

Each effect multiplies a rate inside qb_engine's simulation, so statistics still reconcile. Where an effect is active it **replaces** qb_engine's basic defense factor, and the two are learned together. With none active, results equal `qb_engine` exactly (tested).

| Requirement | Mechanism |
|---|---|
| Opponent-adjusted | Results vs the pregame expectation for the players faced |
| Passing | Target depth under 10, 10-19, 20+ air yards; pressure tier from QB hits |
| Rushing | Runner carries, explosive (10+) runs, yards, TDs; QB runs |
| Red zone | TD rate inside 5, 10, 20, by pass/run and position |
| Evolution | Fast-forgetting `trend` factor; `evolution()` tests for real change |
| Personnel | `missing_share()` ignores reports after decision time; unknown = neutral |
| Environment and script | Wind, cold, roof, spread, each crossed with defense quality |
| Keep or disable | `select()`: held-out seasons, corrected across all 52 candidates |
| Error attribution | `blame()` per player and effect; `diagnose()` per statistic |

Receiver roles (WR1, WR2...) are left to Glitch's test.

## 3. Data, beyond README.md

Play-by-play: `air_yards yardline_100 qb_hit home_team spread_line roof wind temp`.
Injuries (optional): timestamped reports and earlier-game snap shares.

Leakage: nflverse `wind`/`temp` are game-time observations and `spread_line` is a closing line. For earlier decisions supply forecasts and lines from that time, or leave `environment` and `script` out.

## 4. Run

```python
import def_engine as D, qb_engine as Q
games = D.load_nflverse(pbp_files, roster_files, starters, absences=None)
table = D.select(games, [2023, 2024])     # never include the test season
pairs = D.kept(table)                     # freeze this before testing
rows, diag = D.walk_forward(games, 2025, pairs)
D.report(rows)

# live use
engine = D.AdvEngine().fit(games).fit_layers(pairs)
engine.simulate(pregame)                  # D.AdvPregame; adds "runners"
engine.blame(week); engine.observe(week)  # in this order
```

If `pairs` is empty, stop: advanced defense is not supported. That is a valid result.

## 5. Accept only if all hold

1. All tests pass; zero reconciliation violations.
2. Real-data control: shuffle `pre.opp` across games. `select()` keeps at most 1 effect.
3. `select()` keeps at least one effect on 2023-24.
4. "vs no advanced" on 2025, statistics fed by kept effects: at least one 95% interval above 0, none below 0. Repeat on 2026 without reselecting.
5. "vs frozen defense": pooled gain above 0. If not, defenses need only preseason ratings.
6. 80% coverage of passing yards within 0.76-0.84.

2025 and 2026 have already been examined, so forecasts logged from now on are the real test.

## 6. Known limits

- Expect small gains. Two planted effects were missed in a 16-team league: a 30% deep weakness (position defense absorbs most of it) and injuries (p = 0.004, just short of the correction). Testing fewer pre-chosen `pairs` raises power.
- Effects change averages, not spread. Teams are still simulated separately.
- `missing_share()` treats every absent player's snaps as equally valuable.
- Supplied `shares`/`rec_rates` must not already contain defense. `plays`/`dropback` overrides bypass advanced effects.