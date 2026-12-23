# Current QB intelligence candidate — 2026-12-23

Base: feature/unified-ai2-platform @ 44e4751f54eeb9ce226fa85c34b254a1526e0ca0.
Scope: unified Classic live builds, both standard and 40-entry multi-seed routes.
No changed Showdown engine, no prospective lock edits, no deployment, no actual
entry exports, no claim of predictive-validation improvement.

Fresh Classic run fetches timestamped nflverse depth charts and ESPN team news;
explicit dated, opponent-specific QB announcements outrank the generic chart.
The three week-16 team-site announcements (ATL/PIT/NO) are pinned by URL and
verified again against article content on each build; they do not carry forward
to other weeks. This is not a general automatic official-team-site article
discovery system; the news reader recognizes bounded explicit patterns only.
Availability exclusions and source conflicts fail closed. Cached simulation
rebuilds expire after 24 hours or at kickoff. Missing source/identity aborts
rather than falling back to the historical passing-attempt ranking.

Role/identity are separate from rate learning. A source-backed QB is matched to
one DK salary identity and the current chart's GSIS ID; historical games are
strictly pre-target week. Transfer/sparse rate estimates use the athlete's
prior high-volume QB games (>=18 attempts) with 4-game cohort shrinkage, not
invented current-team games. Zero-history starters use the empirical pregame
high-volume QB-game rate prior, are marked with 0 individual games and real
cohort count, and are excluded from historical team passing-volume weighting.
This prior is a transparent research-stage modeling choice, not a calibrated
debut model or actual-starter-labeled cohort.

## Real-input validation
Retrieved December 23 2026 current nflverse depth chart snapshot
2026-12-23T07:01:09Z, weekly roster season 2026 week 16, pregame 2025/26 weekly
statistics and NFL injury page checked 2026-12-23T16:43:08Z. Independently
re-fetched the team announcements and current ESPN news. After adding the
chart-reversal safeguard, repeated the source-resolution check: all 16 expected
starters across the 8 Sunday main-slate games matched. Official sources:
https://www.atlantafalcons.com/news/atlanta-falcons-name-daniel-jones-the-starting-quarterback-for-week-16
https://www.steelers.com/news/steelers-to-start-will-howard-at-qb-vs-carolina
https://www.neworleanssaints.com/news/new-orleans-saints-quarterback-spencer-rattler-provided-second-straight-standout-performance

Reconstructed non-entry salary fixture from the user's two original projection
exports plus official slate schedule; missing DK IDs assigned synthetic fixture
IDs, never exported for entries. Actual original DK salary upload was not
available. In the neutral-stat 1,000-world seed-42 replay: all 16 starters in
the model pool; entire 190-player score matrix (1000,190) reconciled via the
existing component audit. Daniel Jones, Malik Willis and Will Howard modeled,
Dalton and McCord excluded. Howard's empirical prior used 962 actual
high-volume QB-game observations, 0 individual. No claim of final forecasts or
lineup approval. Original uploaded SHA-256 projection and immutable research
locks untouched.

## Tests
New focused QB tests: 9 passed (including gate invocation).
Targeted existing model pool, adapter, public history, oneclick and UI suite:
45 passed including the 8 initially written QB tests; ninth verified separately.
Full existing test_ai2_* suite with 8 new QB tests: 346 executed, 345 passed,
one failed: test_ai2_nfl_rebuild_regression.RebuildRegression.test_single_use_all_offensive_positions.
Reproduced that exact failure (5 != 1) on untouched base commit independently;
no exposure logic changed. Full production deployment fingerprint not verified.
