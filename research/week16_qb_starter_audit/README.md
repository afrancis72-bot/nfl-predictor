# Week 16 production QB starter audit (2026-12-23)

Scope: intended production branch feature/unified-ai2-platform at 44e4751f54eeb9ce226fa85c34b254a1526e0ca0; deployed runtime fingerprint and original raw input/log bundle not supplied. Original projection file SHA256 bf0f228f4f8cedcbb44f2647766e2224677b29b03492f29c4ff4bb295898881c. Comparison projection SHA256 be00a06325ffc9ae7bf3600c1cf6a5e6fe7b55e106959f9f75b14a128f89be1c. Original files unchanged. No retrospective labels or prospective seal edits.

## Root cause
- unified_app.py 300-350: fresh build collects game-day availability snapshots; rebuild reuses saved sources. ai2_nfl_availability_auto.py chooses existing mode when no game-day snapshot. Exact build mode and data snapshot unknown.
- ai2_nfl_oneclick.py 85-136 calls historical baselines then create_observed_model_pool BEFORE applying optional verified availability status. ai2_nfl_auto_intelligence.py 35-114 uses official injury status and weekly roster RES/IR rules, not depth-chart starter roles. It checks target-week roster availability, not publication timestamp; actual feed rows/freshness at original run unknown. Injuries are not benchings.
- props_data.py make_rates(current_team_only=True) returns last observed team and contiguous current-team history; ai2_nfl_auto_baselines.py 25-64 matches name+team+position. A transferred QB with no recent stats on the new team may fail the identity/history gate; no original target-week raw stats supplied to confirm Jones's exact exclusion.
- ai2_nfl_model_pool.py 119-137 rejects unmatched, under two observed games, over three weeks stale, or under 18 attempts/game; 182-194 picks highest historical attempts per team. No role precedence. Pittsburgh's debut starter cannot satisfy the historical gate. The simulation still generates team volume from historical fallback if a QB is absent (dfs_stats_engine.py 567-585); receiver projections may be affected even if no QB is picked.
- ai2_nfl_unified_availability.py 181-234 adds explicit OUT exclusions and verified active internal players, not starter precedence; benching Dalton does not mean he is OUT.
- research/stitch_qb/pregame_data.py 212-220 uses chart rank then availability. Corrected research report dated Dec 8 explicitly states no production approval. Branch comparison shows qb_starter.py/pregame_data.py added only on research branch; qb_engine.py is present in production repository tree but active adapter imports dfs_stats_engine.simulate_stat_driven_dfs, not research engine. Repository presence is not execution. Do not merge research engine or edit seals.

## All 16 teams, current Wednesday expected starters vs original model
Comparisons against the Dec 23 02:01 ET depth chart (secondary, not final inactives; chart has known stale entries for PIT and NO): https://lineupfield.com/starting-quarterbacks/
- TB Baker Mayfield 16.90 / ATL Andy Dalton 18.06 instead of Daniel Jones (official team announcement Dec 22 15:02 ET https://www.atlantafalcons.com/news/atlanta-falcons-name-daniel-jones-the-starting-quarterback-for-week-16).
- LAC Justin Herbert 19.21 / MIA Kyle McCord 14.93 instead of expected Malik Willis (depth chart Dec 23, official activation Dec 19 https://www.miamidolphins.com/news/dolphins-make-roster-moves-x3664; final Week 16 start not yet official).
- CAR Bryce Young 18.41 / PIT no QB forecast; officially Will Howard Dec 21 15:15 ET https://www.steelers.com/news/steelers-to-start-will-howard-at-qb-vs-carolina (first regular-season appearance).
- ARI Carson Beck 11.25 / NO Spencer Rattler 15.79 consistent with coach report ruling out Shough; https://www.cbssports.com/fantasy/football/news/saints-spencer-rattler-will-start-again-vs-cards/ (exact publication time unavailable; not used as a timestamped gate input).
- CLE Shedeur Sanders 14.63 / BAL Jacoby Brissett 14.13.
- NE Tommy DeVito 13.65 / NYJ Geno Smith 15.77.
- SF Brock Purdy 21.64 / KC Patrick Mahomes 16.73.
- LV Fernando Mendoza 19.76 / TEN Cam Ward 22.75.

13 match expected starter, 2 mismatches, 1 missing. Stitch projects all 16 expected starters; not independent validation of projections. No final status guaranteed.

## Proposed safeguard (prototype)
starter_gate.py accepts separately source-verified, timestamped team starter records, with official announcement precedence, 72-hour freshness, and rejection of missing/conflicting/wrong-week/future evidence. Every salary-slate team must have exactly one matching actual simulation-pool QB. No invented history, no substitution or distribution changes. All eight unit tests passed locally. Applied to the original projection pool and chart + official announcement evidence, flagged ATL/MIA/PIT plus NO (publication time unavailable). This is a safety component, not the production repair: no automatic source capture nor runtime integration yet. Next implement auditable live starter source acquisition and identity transfer, sparse/debut QB benchmark with uncertainty, then invoke gate before simulation and after new source snapshots; validate game-level downstream projections and deployment fingerprint. Do not deploy this prototype alone.
