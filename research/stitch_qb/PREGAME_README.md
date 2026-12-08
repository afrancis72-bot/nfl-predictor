# Pregame data, 2021-2026: sources, coverage, use

`pregame_data.py` (Python 3.10+, no packages). Decision time: 60 minutes before kickoff (`CUTOFF_MIN`). All sources are free and need no login.

```
python pregame_data.py collect DATA      # weather is slow: one 6-season pass, resumable
python pregame_data.py build DATA OUT
python pregame_data.py audit DATA OUT    # retrospective; never feed to a model
```

Grades: **A** = carries a time before the cutoff. **B** = official pregame record by rule, but no time on this copy. **C** = inferred by a fixed rule. Otherwise missing.

## Coverage, played games (measured Dec 8, 2026)

| Data | Source | 2021-24 | 2025-26 | Verdict |
|---|---|---|---|---|
| Injury reports | nflverse `injuries` | **A**, 2259/2278 team-games | **B**, 956/956; times blank | 2021-24 verified. 2025-26 official but unproven |
| Active/inactive | nflverse `weekly_rosters` | **B**, 2278/2278 | **B**, 956/956 | Usable only within 90 min of kickoff |
| Depth charts | nflverse `depth_charts` | **B**, 2278/2278, weekly, no time | **A**, 956/956, timed snapshots | 2021-24 often out of date |
| Starting QB | Inferred: first QB on chart who is active and not Out/Doubtful | **C**, 2269/2278, about 93% right | **C**, 956/956, about 97% right | **No free timed announcement archive found** |
| Weather forecast | NOAA NBM, Iowa State archive | 2021: 283/285 games. Rest still downloading | Still downloading | 2021 wind off by 3.1 mph on average, temperature by 2.4 F. Retractable roofs are grade B, no wind |

A team-game without injury rows may mean "nobody listed"; the source cannot tell them apart.

**Is the active list secretly a box score?** No sign of it. Checked against snap counts for players with a matching ID: 104,703 player-games were played by players marked active and 2 by players who were not (one each in 2025 and 2026, both on reserve). 2,842 active players had zero snaps, mostly backup QBs, which a list built from participation could not contain.

**Do 2021-24 charts leak?** No sign of it. In 240 games with a new starter, that week's chart showed the new starter 48 times and the next week's 123 times. They lag.

## Starter accuracy (audit)

| Season | `clear` | `check` |
|---|---|---|
| 2021 | 488/505 (96.6%) | 48/58 (82.8%) |
| 2022 | 473/497 (95.2%) | 58/71 (81.7%) |
| 2023 | 478/506 (94.5%) | 49/62 (79.0%) |
| 2024 | 486/517 (94.0%) | 37/53 (69.8%) |
| 2025 | 513/521 (98.5%) | 46/49 (93.9%) |
| 2026 | 346/354 (97.7%) | 27/32 (84.4%) |

`check` = QB1 was questionable or unavailable. Do **not** correct misses from the audit file: that is leakage.

## Identifiers

Players: `gsis_id`, native in every NFL table; 2025-26 chart gaps are filled through `espn_id`, rows with neither are dropped. Games: nflverse `game_id`. Weather: `stadium_id` to the nearest airport.

## Use with def_engine

```python
import pregame_data as P, def_engine as D
games = D.load_nflverse(pbp_files, ["OUT/pregame_active.csv"], P.starters_for("OUT"))
games = P.apply_weather(games, "OUT")    # replaces game-day wind, temp and roof
```

### Two engine behaviors to know (engine not changed)

1. **Wrong starters bias the test.** If the predicted starter never plays, `walk_forward` skips that game, so the scored sample depends on a postgame fact. Report how many were skipped. If he only relieved, his part-game is scored as a start.
2. **Wrong starters pollute training.** Runs before the real QB's first dropback are credited to the predicted QB.

`spread_line` is still a closing line. Outside this assignment.

## Not available free

- Timed starter announcements, any season.
- 2025-26 injury times. NFL.com pages in the Wayback Machine are too sparse. **Run `collect` daily from now:** it keeps dated copies, which become grade A.
- Weather for foreign or uncertain neutral sites. (Open-Meteo's archive returned London data from 2024 but none for 2021-23; not integrated.)
- Roof open/closed before kickoff. Retractables get no wind or temperature.
- nflverse `roof`, `wind`, `temp`, `home_qb_id` are **retrospective**, and some 2026 neutral-site roofs are wrong (Melbourne and Paris are listed as domes).