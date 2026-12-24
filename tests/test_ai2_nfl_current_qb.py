import json
import unittest
from unittest.mock import patch
import pandas as pd
from ai2_nfl_current_qb import (fetch_starters, condition_qb_rates, require_pool_starters,
                                require_fresh_cached_starters, PRIOR_SOURCE)

NOW="2026-12-23T16:30:00Z"
def salary(team, player, id, matchup="TB@ATL"):
    return dict(TeamAbbrev=team,Name=player,ID=id,Position="QB",Salary=5000,Status="",**{"Game Info":matchup+" 12/27/2026 01:00PM ET"})
def chart(team,player,id,rank,dt="2026-12-23T07:01:09Z"):
    return dict(team=team,player_name=player,gsis_id=id,pos_abb="QB",pos_rank=rank,dt=dt)
def baseline(rows):
    return pd.DataFrame(rows).rename(columns={"TeamAbbrev":"Team","Status":"current_status"})
def getter(_): return json.dumps({"articles":[]}).encode()
class CurrentQBTests(unittest.TestCase):
    def setUp(self):
        self.salary=[salary("ATL","Daniel Jones","1"),salary("ATL","Andy Dalton","2"),salary("TB","Baker Mayfield","3")]
        self.charts=[chart("ATL","Daniel Jones","j",1),chart("ATL","Andy Dalton","d",2),chart("TB","Baker Mayfield","b",1)]
    def resolve(self,rows=None,read=None,get=getter):
        with patch("ai2_nfl_current_qb.OFFICIAL_ARTICLES",{}):
            return fetch_starters(self.salary,baseline(rows or self.salary),2026,16,as_of=NOW,
                                  depth_reader=read or (lambda *a,**k:pd.DataFrame(self.charts)),getter=get)
    def test_chart_not_historical_attempts(self):
        a=self.resolve()
        self.assertEqual(a["ATL"]["player"],"Daniel Jones")
        self.assertEqual(a["ATL"]["gsis_id"],"j")
    def test_explicit_news_overrides_stale_chart(self):
        for c in self.charts:
            if c["team"]=="ATL": c["pos_rank"]=3-c["pos_rank"]
        a=dict(type="HeadlineNews",published="2026-12-22T20:02:00Z",headline="Falcons to start Daniel Jones at QB against Buccaneers",description="",categories=[dict(type="team",teamId=1)],links={"web":{"href":"https://www.espn.com/nfl/story/example"}})
        self.assertEqual(self.resolve(get=lambda _:json.dumps({"articles":[a]}).encode())["ATL"]["player"],"Daniel Jones")
    def test_out_not_selected(self):
        rows=[dict(x) for x in self.salary]; rows[0]["Status"]="OUT"
        self.assertEqual(self.resolve(rows=rows)["ATL"]["player"],"Andy Dalton")
    def test_stale_future_and_wrong_week_rejected(self):
        for dt in ("2026-12-19T07:00:00Z","2026-12-24T07:00:00Z"):
            for c in self.charts: c["dt"]=dt
            with self.assertRaisesRegex(ValueError,"missing/stale"): self.resolve()
    def test_missing_news_source(self):
        with self.assertRaises(OSError):
            self.resolve(get=lambda _:(_ for _ in ()).throw(OSError("offline")))
    def test_missing_qb_or_multiple_are_blocked(self):
        claims=self.resolve()
        pool=pd.DataFrame([dict(TeamAbbrev="ATL",Name="Andy Dalton",Position="QB",optimizer_eligible=True),
                           dict(TeamAbbrev="TB",Name="Baker Mayfield",Position="QB",optimizer_eligible=True)])
        with self.assertRaisesRegex(ValueError,"Daniel Jones"): require_pool_starters(pool,claims)
        pool.loc[0,"Name"]="Daniel Jones"
        require_pool_starters(pool,claims)
    def test_cached_source_expiry(self):
        claims=self.resolve()
        require_fresh_cached_starters(claims,"2026-12-23T17:00:00Z")
        with self.assertRaisesRegex(ValueError,"expired"): require_fresh_cached_starters(claims,"2026-12-25T17:00:00Z")
    def test_transfer_and_debut_have_distinct_provenance(self):
        records=[]
        for n in range(60):
            records.append(dict(player_id=f"x{n}",player_name=f"Other {n}",position="QB",recent_team="KC",season=2026,week=10,attempts=30,completions=20,passing_yards=200,passing_tds=1,interceptions=1,carries=3,rushing_yards=12,rushing_tds=0,sacks_suffered=2))
        records.append(dict(records[0],player_id="j",player_name="Daniel Jones",recent_team="IND",week=12))
        from props_data import make_rates
        h=pd.DataFrame(records)
        b=baseline(self.salary+[salary("PIT","Will Howard","4","CAR@PIT")])
        r=make_rates(h,2026,16,current_team_only=True)
        b["historical_partial_dk"]=0.; b["match_status"]="unmatched"
        claims={"ATL":dict(team="ATL",player="Daniel Jones",gsis_id="j"),"PIT":dict(team="PIT",player="Will Howard",gsis_id="w")}
        research=condition_qb_rates(dict(players=b,raw_rates=r,adjusted_rates=r,target_season=2026,target_week=16),h,claims)
        rates=research["raw_rates"]
        j=rates[(rates.player=="Daniel Jones")&(rates.team=="ATL")].iloc[0]
        w=rates[rates.player=="Will Howard"].iloc[0]
        self.assertEqual(j.games_played,1)
        self.assertEqual(j.qb_rate_kind,"transferred_or_sparse")
        self.assertEqual(w.games_played,0)
        self.assertEqual(w.source,PRIOR_SOURCE)
        self.assertEqual(w.qb_prior_sample,61)

class IntegrationTests(unittest.TestCase):
    def test_classic_oneclick_refuses_missing_starter_sources(self):
        from ai2_nfl_oneclick import build_oneclick_portfolio
        rows=[salary("ATL","Daniel Jones","100"),salary("TB","Baker Mayfield","101")]
        upload=("salary_fixture.csv",pd.DataFrame(rows).to_csv(index=False).encode())
        with patch("ai2_nfl_oneclick.collect_automatic_baselines",return_value={}) as collect:
            with self.assertRaisesRegex(ValueError,"No current starter sources"):
                build_oneclick_portfolio(upload,count=1,require_current_qb_starters=True)
        self.assertTrue(collect.call_args.kwargs["require_current_qb_starters"])
