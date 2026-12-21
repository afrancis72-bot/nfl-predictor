import unittest
import numpy as np
import pandas as pd
from ai2_nfl_showdown import parse_showdown, select_showdown, showdown_role_options, showdown_status_allowed
from showdown_dk_export import export_showdown_ids

class ShowdownTests(unittest.TestCase):
    def fixture(self):
        rows=[]
        for i in range(12):
            for slot in ("CPT","FLEX"):
                rows.append({"Name":f"P{i}","ID":str(100+2*i+(slot=="CPT")),"Position":["QB","RB","WR","TE","K","DST"][i%6],
                             "TeamAbbrev":"CAR" if i<6 else "TB","Roster Position":slot,
                             "Salary":11400 if slot=="CPT" else 7600,"Game Info":"CAR@TB 11/30/2026 08:15PM ET","Status":""})
        return pd.DataFrame(rows)
    def test_portfolio(self):
        s,teams=parse_showdown(self.fixture().to_csv(index=False).encode())
        names=[f"P{i}" for i in range(12)]
        matrix=np.random.default_rng(42).normal(12,4,(500,12))
        result=select_showdown(s,names,matrix,count=4,exposure=.75)
        self.assertEqual(len(result),4)
        self.assertEqual(result.CPT.nunique(),4)
        slots=["CPT","FLEX1","FLEX2","FLEX3","FLEX4","FLEX5"]
        self.assertEqual(len({frozenset(r) for r in result[slots].to_numpy()}),4)
        self.assertLessEqual(pd.Series(result[slots].to_numpy().ravel()).value_counts().max(),3)
        self.assertTrue(result.Salary.eq(49400).all())
        self.assertEqual(len(export_showdown_ids(result,s)),4)
        self.assertTrue(result.equals(select_showdown(s,names,matrix,count=4,exposure=.75)))
    def test_missing_pair(self):
        with self.assertRaises(ValueError):
            parse_showdown(self.fixture().iloc[1:].to_csv(index=False).encode())
    def test_cap(self):
        s,_=parse_showdown(self.fixture().to_csv(index=False).encode())
        with self.assertRaises(ValueError):
            select_showdown(s,[f"P{i}" for i in range(12)],np.ones((100,12)),count=4,exposure=.25)

    def test_full_pool_fallback_keeps_constraints(self):
        from unittest.mock import patch
        s,_=parse_showdown(self.fixture().to_csv(index=False).encode())
        matrix=np.random.default_rng(22).normal(12,4,(500,12))
        with patch("ai2_nfl_showdown._exact_shortlist",return_value=None):
            result=select_showdown(s,[f"P{i}" for i in range(12)],matrix,count=4,exposure=.75)
        self.assertEqual(len(result),4)
        self.assertEqual(result.CPT.nunique(),4)
        self.assertEqual(len({frozenset(r) for r in result[["CPT","FLEX1","FLEX2","FLEX3","FLEX4","FLEX5"]].to_numpy()}),4)
        self.assertLessEqual(pd.Series(result[["CPT","FLEX1","FLEX2","FLEX3","FLEX4","FLEX5"]].to_numpy().ravel()).value_counts().max(),3)
        self.assertTrue(result["Selection method"].str.startswith("full eligible pool").all())
        self.assertEqual(len(export_showdown_ids(result,s)),4)

    def test_exact_shortlist_avoids_greedy_dead_end(self):
        from ai2_nfl_showdown import _exact_shortlist
        # Highest ranking roster shares too many players with either of two
        # complementary rosters. The lower pair is a feasible portfolio.
        candidates=[(100.,0,(1,2,3,4,5),49000),(90.,1,(0,2,6,7,8),49000),(89.,3,(4,5,9,10,11),49000)]
        chosen=_exact_shortlist(candidates,12,2,1)
        self.assertEqual([q[1] for q in chosen],[1,3])

    def test_questionable_qb_is_explicit_opt_in_only(self):
        raw=self.fixture()
        raw.loc[raw.Name.eq("P0"),"Status"]="Q"
        raw.loc[raw.Name.eq("P1"),"Status"]="QUESTIONABLE"  # RB
        raw.loc[raw.Name.eq("P6"),"Status"]="D"
        s,_=parse_showdown(raw.to_csv(index=False).encode())
        flex=s.loc[s["Roster Position"].eq("FLEX")]
        regular=showdown_role_options(flex)
        conditional=showdown_role_options(flex,allow_questionable_qb=True)
        self.assertNotIn("P0",set(regular.Name))
        self.assertIn("P0",set(conditional.Name))
        self.assertNotIn("P1",set(conditional.Name))
        self.assertNotIn("P6",set(conditional.Name))
        self.assertTrue(showdown_status_allowed(" QUESTIONABLE ","QB",allow_questionable_qb=True))
        for status in ("OUT","O","IR","INACTIVE","PUP","NFI","SUSPENDED","DOUBTFUL","D"):
            self.assertFalse(showdown_status_allowed(status,"QB",allow_questionable_qb=True))

    def test_conflicting_captain_and_flex_status_hard_block_wins(self):
        raw=self.fixture()
        raw.loc[raw.Name.eq("P0") & raw["Roster Position"].eq("CPT"),"Status"]="Q"
        raw.loc[raw.Name.eq("P0") & raw["Roster Position"].eq("FLEX"),"Status"]="OUT"
        s,_=parse_showdown(raw.to_csv(index=False).encode())
        self.assertTrue(s.loc[s.Name.eq("P0"),"Status"].eq("OUT").all())
        self.assertNotIn("P0",set(showdown_role_options(s,allow_questionable_qb=True).Name))

    def test_build_propagates_questionable_starting_qb_condition(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from ai2_nfl_showdown import build_showdown
        raw=self.fixture()
        raw.loc[raw.Name.eq("P0"),"Status"]="Q"
        s,_=parse_showdown(raw.to_csv(index=False).encode())
        flex=s.loc[s["Roster Position"].eq("FLEX")].copy()
        baseline=flex.assign(current_status=flex.Status)
        players=flex.loc[~flex.Position.eq("K")].copy()
        players["dk_status"]=players.Status
        players["observed_targets_pg"]=4
        players["observed_carries_pg"]=4
        stats={p.Name:{"targets":np.full(10000,4.),"carries":np.full(10000,4.)}
               for p in players.itertuples()}
        for team in ("CAR","TB"):
            stats["__TEAM_SCORING__|"+team]={"simulated_field_goals":np.full(10000,2.),"simulated_offensive_tds":np.full(10000,2.)}
        research={"players":baseline,"pregame_role_evidence":{"fixture":True}}
        audit={"player_pool_coverage":[]}
        modules={
            "ai2_nfl_oneclick":SimpleNamespace(_slate_week=lambda *_:(2026,16)),
            "ai2_nfl_auto_intelligence":SimpleNamespace(collect_automatic_baselines=lambda *a,**k:research),
            "ai2_nfl_model_pool":SimpleNamespace(create_observed_model_pool=lambda *a,**k:(players,None,[],audit)),
            "ai2_nfl_simulation_adapter":SimpleNamespace(run_verified_stat_simulation=lambda *a,**k:(players,np.ones((10000,len(players))),stats)),
            "ai2_nfl_player_audit":SimpleNamespace(summarize_simulated_players=lambda *a:None,require_reconciled_player_audit=lambda *a:None),
        }
        salary=("fixture.csv",raw.to_csv(index=False).encode())
        opts=dict(starters=["P0","P6"],kickers=["P4","P10"],count=1,exposure=1.0)
        lineup=pd.DataFrame([dict(zip(["CPT","FLEX1","FLEX2","FLEX3","FLEX4","FLEX5"],
                                      ["P0","P1","P2","P3","P4","P6"]))])
        with patch.dict(sys.modules,modules), patch("ai2_nfl_showdown.select_showdown",return_value=lineup) as select:
            with self.assertRaisesRegex(ValueError,"available QB"):
                build_showdown(salary,**opts)
            result=build_showdown(salary,**opts,allow_questionable_qb=True)
            q=result["projections"].set_index("Name").loc["P0"]
            self.assertTrue(q.Eligible)
            self.assertIn("P0",select.call_args.args[1])
            self.assertIn("conditional on playing",q.Evidence)
            self.assertEqual(result["conditional_qbs"],["P0"])
            # Fresh official hard-block overrides permissive user option.
            baseline.loc[baseline.Name.eq("P0"),"current_status"]="OUT"
            with self.assertRaisesRegex(ValueError,"availability not cleared"):
                build_showdown(salary,**opts,allow_questionable_qb=True)
