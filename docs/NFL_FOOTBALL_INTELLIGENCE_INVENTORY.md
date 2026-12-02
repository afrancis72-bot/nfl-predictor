# NFL football intelligence inventory — research checkpoint, 2026-12-02

Sole app: `unified_app.py` on `feature/unified-ai2-platform`.
All new research is on draft PR #51, not deployed. The existing
[NFL Bentley release contract](NFL_BENTLEY_RELEASE_CONTRACT.md) remains binding.
No item below is a release approval. A feature must have scored-path evidence,
source coverage, historical improvement and prospective proof, not merely code.

## Trace to actual score generation

| Factor | Current path in this branch | State / missing proof |
|---|---|---|
| Recent player performance | `props_data.make_rates` → `collect_automatic_baselines` → `build_oneclick_portfolio` → verified adapter → `simulate_stat_driven_dfs` | Scored inputs; recency and role changes need per-stat validation; no frozen historical roster snapshots |
| Home/away and extreme historical wind | `ai2_nfl_context_rates.contextual_rates` → draft contextual rate ledger → adapter | Opt-in draft only; current-game rain/weather, rest and surface not scored by this feature; missing wind evidence cannot imply calm |
| Team pace/passing | `predict_team_environment` → verified adapter → team plays/dropbacks/attempts | Scored if observed; blend is experimental at 100% team-prior weight; no final calibration |
| Snap-conditioned workload | `predict_snap_roles` → `apply_snap_roles_to_rates` | Scored on observed matches; actual routes unavailable; live replacement roles not independently proven |
| Defensive role-specific efficiency/volume | `role_channel_profiles` → `apply_role_defense_to_rates` → score engine | Explicit draft-only nonzero strength; legacy broad multiplier zero; role rank is a usage proxy, not verified DB coverage; historical gate not passed |
| Mobile/pocket QB | `ai2_nfl_qb_style` → optional role-defense and QB ceiling experiments | Research only, not exposed through one-click; rushing TD and style validation pending |
| Receiver allocation and unmodeled teammates | `_unmodeled_skill_opportunities`, redistribution, `__OPPORTUNITY__`; experimental `reconcile_target_share` | Existing allocation scored; measured same-game joint shares research only; separate modeled/omitted/unattributed opportunity audit; NOT a full throwaway event model |
| Injuries and current personnel | `fetch_official_injury_statuses`, weekly roster, `estimate_injury_presence`, confirmed OUT redistribution, optional availability-aware football universe | Conditional path; source coverage and Q-player forecasts need end-to-end validation; historical replay deliberately does not use future absence |
| Game script and shared play/TD accounting | `simulate_stat_driven_dfs` team plays/dropbacks/rushes, shared receiving yards and scoring, game-script scenarios | Scored event accounting; full chronological possession world exists as opt-in research and is not wired into one-click |
| Red zone | `load_draft_redzone` → draft `redzone_strength=.5` if evidence exists | Conditional experimental scoring; opponent red-zone role rates and dated historical coverage not proven |
| Stadium/weather/coaching/rest | Historical venue context partly present; team pace indirectly reflects recent offense | No complete explicit current coaching, rain, rest, surface, coverage or route model verified |
| P10/median/P90 and correlation | Shared stat draws, team conservation, player opportunity and QB/receiving yard/TD identity | Unit tests and partial historical results; calibration remains below target; need empirical pair/game dependence checks |
| Salary/optimizer/contest | Unified NFL builder and gate; separate Showdown path | No dated historical salaries/ownership/contest results in this replay; not evidence of ROI; preserve approved lineups |

## Frozen multi-season research protocol

`scripts/backtest_nfl_multiyear.py` + `.github/workflows/nfl-multiyear.yml`.
Run all completed regular-season days W4–18 2021–2025 and W4–12 2026.
Each season uses current and previous season source data, but existing pregame
functions must filter before target week. W1–3 needs a separate small-sample
protocol. A canceled 2022 game is explicitly excluded if present; unexpected
incomplete schedule evidence blocks the run. No model receives target-week
stats as inputs. Scored actuals are joined after simulated forecasts.

Compare five fixed configurations on identical cohorts and seeds: neutral,
previous contextual+role+ceiling candidate, stronger team passing prior,
joint receiving shares, both. Select only from 2021–23 (minimum 1% DK mean
MAE improvement over neutral, no >3% positional mean regression).
2024 is a separate reference, 2025–26 historical confirmation. Earlier
research used recent seasons; this is not an untouched prospective holdout.

Record exact checked-out SHA, source CSV SHA256/row counts, missing games,
per-week and position MAE/RMSE/bias/P90, statistical pinball loss, game-cluster
confidence interval, opportunity and team passing ledger, actual participants
not in pregame pool and modeled players without actual observation.
Compare both to neutral simulation and simple recency-weighted historical stat
projection. No fabricated actual zeros or retrospective inactive assignments.
A failed arm or missing season must not disappear from evaluation.
400 worlds/game is a research screening setting, not release-grade 10,000.

Proposed historical gate: >=2,000 graded player-games and >=150 games in
2025–26 combined; >=1% improvement over neutral and >=5% over simple history,
positive 95% game-cluster lower confidence bounds for both; improvement in
both confirmation years; 2024 no >1% regression; <=10% skipped games each
year; every position P90 coverage 85–95%; 75–85% P10–P90 interval coverage;
QB/WR P90 pinball improvement; no >3% mean positional regression.
These are engineering research criteria, not betting-profit criteria.
Gate never enables app builds or modifies the release checklist.

## Outstanding independent verification

- Complete season-by-season replay; inspect actual outputs, not green CI alone.
- Prior-only player role and coverage improvements, full team score/possession
  and role correlation diagnostics, real historical injury/route/rain sources
  when available. Distinguish missing observations from true zero opportunities.
- Preserve exact candidate configuration and freeze future-week pregame
  predictions, source timestamps and salary/injury snapshots BEFORE kickoff;
  grade separately after games. This is still not implemented by this protocol.
- Re-run the selected scoring path at 10,000 worlds for actual uploaded DK
  slates, then validate portfolio safeguards and contest exports, independent
  of player-level predictive accuracy. No deployment without contract review.
