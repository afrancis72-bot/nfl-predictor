import unittest
import pandas as pd
from scripts.backtest_nfl_learned_workload_simulator import pair_rows, grade


class PairedWorkloadTest(unittest.TestCase):
    def setUp(self):
        self.base = pd.DataFrame(dict(season=[2026,2026],week=[10,10],
            game=['A@B','C@D'],player=['a','b'],actual=[10.,20.],
            mean=[8.,24.],p90=[9.,30.]))
        self.new = self.base.assign(mean=[9.,21.],p90=[12.,24.])
        self.keys = ['season','week','game','player']

    def test_pairs_identical_sample_and_grades_mean_and_tail(self):
        joined = pair_rows(self.base,self.new,self.keys,'actual',['mean','p90'])
        r = grade(joined,'actual','mean','p90')
        self.assertEqual(r['n'],2)
        self.assertEqual(r['base']['mae'],3.)
        self.assertEqual(r['learned']['mae'],1.)
        self.assertEqual(r['mae_improvement'],2.)
        self.assertEqual(r['base']['p90_coverage'],.5)
        self.assertEqual(r['learned']['p90_coverage'],1.)
        self.assertGreater(r['p90_pinball_improvement'],0)

    def test_rejects_mismatched_cohorts_and_labels(self):
        for bad in (self.new.iloc[:1],self.new.assign(actual=[0.,20.]),
                    pd.concat([self.new,self.new.iloc[:1]],ignore_index=True)):
            with self.assertRaises(ValueError):
                pair_rows(self.base,bad,self.keys,'actual',['mean','p90'])

    def test_channel_isolation_and_engine_audit(self):
        from scripts.backtest_nfl_player_dk_means import select_workload_channels
        from scripts.backtest_nfl_workload_ablation import assert_application
        factors={('A','p'):{'carries':1.2,'targets':.8},
                 ('B','q'):{'targets':1.3}}
        self.assertEqual(select_workload_channels(factors,('carries',)),
                         {('A','p'):{'carries':1.2}})
        self.assertEqual(select_workload_channels(factors,('targets',)),
                         {('A','p'):{'targets':.8},('B','q'):{'targets':1.3}})
        self.assertEqual(select_workload_channels(factors,('carries','targets')),factors)
        self.assertEqual(factors[('A','p')]['targets'],.8)
        for invalid in ((),('bad',),('carries','carries')):
            with self.assertRaises(ValueError):
                select_workload_channels(factors,invalid)
        audit=[dict(ledger_present=True,nonneutral_by_channel={'carries':2,'targets':0})]
        assert_application(audit,('carries',))
        for channels in (('targets',),('carries','targets')):
            with self.assertRaises(ValueError):
                assert_application(audit,channels)
        with self.assertRaises(ValueError):
            assert_application([],('carries',))

    def test_engine_ledger_washington_alias(self):
        from scripts.backtest_nfl_player_dk_means import workload_ledger
        from ai2_nfl_matchups import canonical_team
        ledger={'target_factors':{'Receiver':1.2},'carry_factors':{'Back':1.}}
        stats={'__LEARNED_WORKLOAD__|WSH':ledger}
        self.assertEqual(workload_ledger(stats,'WAS'),ledger)
        self.assertEqual(workload_ledger(stats,'WSH'),ledger)
        self.assertEqual(workload_ledger(stats,'BUF'),{})
        self.assertEqual(canonical_team('WSH'),canonical_team('WAS'))

    def test_both_windows_share_single_training_and_input_snapshot(self):
        from pathlib import Path
        from unittest.mock import patch
        from scripts import backtest_nfl_workload_ablation as ablation
        frozen=(object(),object(),object(),object(),{'training_sha256':'same'})
        with patch.object(ablation,'load_season_inputs',return_value=frozen) as load, \
             patch.object(ablation,'run_window') as run:
            ablation.run_season(2026,Path('out'))
            load.assert_called_once_with(2026)
            self.assertEqual(run.call_count,2)
            self.assertEqual([c.args[1] for c in run.call_args_list],['early','late'])
            for call in run.call_args_list:
                self.assertIs(call.args[3],frozen)


if __name__=='__main__':
    unittest.main()
