"""Research one-click input/application checks; synthetic fixtures only."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from ai2_nfl_combined_draft import MODE,prepare_inputs,simulation_options,application_report
from ai2_nfl_explosive_plays import FIELDS,BINS,SOURCE
from ai2_nfl_oneclick import build_oneclick_portfolio


def record():
    prob=np.zeros(len(BINS)); prob[BINS==5]=.75; prob[BINS==25]=.25
    return dict(probabilities=prob.tolist(),mean=10.,source=SOURCE,
        target_season=2026,target_week=8,latest_week=7,observations=40,
        player_id='fixture',explosive_rate=.25)


class CombinedDraftTests(unittest.TestCase):
    def test_future_rows_are_excluded_and_frozen_training_used(self):
        h=pd.DataFrame([dict(season=2026,week=w,player_id='r',player_name='Player R',
            recent_team='AAA',position='RB') for w in (7,8,9)])
        pbp=pd.DataFrame([{**dict.fromkeys(FIELDS,0),'season':2026,'week':w,
            'season_type':'REG'} for w in (7,8,9)])
        factors={('AAA','player r'):{'carries':1.1,'targets':1.2}}
        gains={('AAA','player r','receiving'):record()}
        with patch('ai2_nfl_combined_draft.fit_pregame',return_value=(object(),{})) as fit, \
             patch('ai2_nfl_combined_draft.make_rates',return_value=object()), \
             patch('ai2_nfl_combined_draft.forecast_factors',return_value=factors), \
             patch('ai2_nfl_combined_draft.profiles',return_value=gains) as prof:
            bundle=prepare_inputs(h,pbp,2026,8)
        self.assertEqual(fit.call_args.args[1:],(2026,1))
        self.assertEqual(list(fit.call_args.args[0].week),[7])
        self.assertEqual(list(prof.call_args.args[0].week),[7])
        self.assertEqual(bundle['manifest']['mode'],MODE)
        self.assertEqual(simulation_options(bundle,2026,8)['learned_workload_factors'],factors)
        with self.assertRaises(ValueError):
            simulation_options(bundle,2026,9)
        with self.assertRaisesRegex(ValueError,'stale'):
            prepare_inputs(h,pbp[pbp.week!=7],2026,8)

    def test_combined_cannot_be_used_as_certified_build(self):
        with self.assertRaisesRegex(ValueError,'manual-review'):
            build_oneclick_portfolio(None,draft_combined_engine=True)

    def test_application_requires_both_components(self):
        players=pd.DataFrame({'TeamAbbrev':['AAA']})
        bundle={'manifest':{'mode':MODE}}
        ledger={'__LEARNED_WORKLOAD__|AAA':{'carry_factors':{'R':1.1},
                                           'target_factors':{'W':1.2}},
                '__EXPLOSIVE_PLAYS__|AAA':[{'channel':'receiving'},{'channel':'rushing'}]}
        self.assertEqual(application_report(players,ledger,bundle)['applied_gain_count'],2)
        with self.assertRaises(ValueError):
            application_report(players,{},bundle)
        with self.assertRaises(ValueError):
            application_report(players,dict(ledger,**{'__EXPLOSIVE_PLAYS__|AAA':[]}),bundle)
