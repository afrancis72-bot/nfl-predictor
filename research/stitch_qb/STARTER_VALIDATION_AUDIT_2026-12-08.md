# Starter uncertainty audit — 2026-12-08
Research only; original QB and defense engines and all acceptance thresholds unchanged.

## Independently executed on the supplied for_glitch.zip
- python -m unittest -v test_qb_starter: 12 passed, 2.059 s.
- qb_engine.py SHA256 987c9c012f1cf92cf846cdb15817c560b6638dac66caf9af3a49406f6f462f92, identical to previously supplied local original.
- pregame_data.py byte-identical to earlier local source.
- qb_starter.py SHA256 43d75f41be436c993ffcadd98c0ea2d300951f15b7a4335fc7c2c3f2a0a63e65
- qb_mixture.py SHA256 dea6cb5608ccb34eff5fd9a1bad35b29bf71240dc1f2274e2aa76a08096347fa
- test_qb_starter.py SHA256 bb1e397565d43882689baabd609e72eb89f0175d391b0e055c62cea9e6b54e77

## Supplied-label audit
65 differences from nflverse fields: 2021=1, 2022=7, 2023=0, 2024=37, 2025=8, 2026=12. First QB dropback is not necessarily official starting lineup. Random sample seed 42 (pandas sample):
2026_02_CAR_ATL ATL
2026_07_DAL_PHI PHI
2021_16_TB_CAR CAR
2025_04_WAS_ATL WAS
2022_15_KC_HOU HOU
2026_10_LAC_BAL BAL
2024_11_IND_NYJ IND
2024_09_WAS_NYG WAS
2026_12_NE_LAC NE
2024_14_LV_TB LV
2024_16_CLE_CIN CLE
2024_08_ARI_MIA MIA
2024_18_BUF_NE NE
2024_10_NYG_CAR CAR
2024_16_NO_GB NO
Official-source verification incomplete. Example official game book https://static.www.nfl.com/image/upload/v1734952111/gamecenter/b6da60e8-a8ea-11ef-b337-245a085f34dd.pdf confirms Dorian Thompson-Robinson started and Jameis Winston inactive. Do not use labels to correct forecast inputs.

## Re-score supplied probability file (not retraining)
All 2664 team-games with labels have exact candidate set equality to archive active QBs; no extras, no omissions. Max probability sum rounding error 0.00001.
| Sample | N | Rule accuracy | Blend accuracy | Rule Brier | Blend Brier | Gain [95% week bootstrap] |
|---|---:|---:|---:|---:|---:|---|
| All |2664|95.308%|96.547%|.09384|.06022|.03362 [.02003,.04802]|
| Clear |2395|96.326%|97.328%|.07349|.04638|.02711 [.01536,.04029]|
| Uncertain |269|86.245%|89.591%|.27509|.18347|.09163 [.02355,.16593]|
| 2022-24 |1708|92.916%|94.848%|.14169|.08834|.05335 [.03323,.07320]|
| 2025-26 |956|99.582%|99.582%|.00837|.00999|-.00162 [-.00459,-.00004]|

Old deterministic starter correctness recalculated from supplied labels (correct clear/total, correct check/total):
2021 489/505 48/58; 2022 471/497 59/71; 2023 478/506 49/62; 2024 486/517 44/53; 2025 518/521 49/49; 2026 354/354 31/32.
Previous pregame_data.audit used schedule QB fields. Earlier QB proxy experiments scored PBP quarterback stats, not those schedule fields; they need all-active-QB re-scoring because of sample-selection bias, independently of schedule label corrections.

## Weather audit
Against completed schedule from artifact 16181272795: 1583/1617 games covered, 34 missing. 1044 timestamped outdoor forecasts all satisfy nominal run+2h <= kickoff-60min; 295 fixed domes, 244 retractable with unknown opening status. Future-game rows not assessed. Weather may be investigated as explicitly authorized but missing data stay neutral, environment not certified complete; script excluded.

## Outstanding gates
Full official 15-game starter audit and 20-game pregame inactive/injury audit; full from-source probability retraining and hedged metrics; all-active CRPS replay and earlier QB rescore; original loader 1% reconciliation gate (QB rushing attribution). Supplied code tests pass but no full real NFL CRPS reproduction. qb_mixture.walk_forward skips games with missing probability lists and uses actual starter only in the separately marked oracle arm and after-game learning by design; coverage must be verified after loading. Keep live deterministic starter selection; prospective immutable probability logging at each decision cutoff is requested but not implemented. No deployment or merge.
