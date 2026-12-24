"""Current-slate QB source resolver + explicitly sourced pregame rate conditioning.
No historical starter inference and no postgame labels. News parsing is conservative;
an unmatched story is not affirmative starter evidence. This is a draft rate model.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo
import json, re
import numpy as np
import pandas as pd
from ai2_nfl_auto_baselines import _norm_name
from ai2_nfl_matchups import canonical_team, opponent_from_game_info
from props_data import included_history, make_rates, COUNT_COLS, dk_classic_points

DEPTH_URL = "https://github.com/nflverse/nflverse-data/releases/download/depth_charts/depth_charts_{season}.csv"
NEWS_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/news?team={id}&limit=40"
TEAM_CODES = "ATL BUF CHI CIN CLE DAL DEN DET GB TEN IND KC LV LAR MIA MIN NE NO NYG NYJ PHI ARI PIT LAC SF SEA TB WAS CAR JAX BAL HOU".split()
TEAM_IDS = dict(zip(TEAM_CODES, list(range(1,29))+[29,30,33,34]))
TEAM_NAMES = dict(zip(TEAM_CODES, "Falcons Bills Bears Bengals Browns Cowboys Broncos Lions Packers Titans Colts Chiefs Raiders Rams Dolphins Vikings Patriots Saints Giants Jets Eagles Cardinals Steelers Chargers 49ers Seahawks Buccaneers Commanders Panthers Jaguars Ravens Texans".split()))
BLOCKED = {"OUT","O","IR","INACTIVE","PUP","NFI","SUSPENDED","D","DOUBTFUL"}
PRIOR_SOURCE = "nflverse empirical QB high-volume-game prior (not individual history)"
# Explicit, source-verified week-specific announcements discovered in the audit.
# Re-fetch text on every fresh build; cannot silently extend to later weeks.
OFFICIAL_ARTICLES = {
 (2026,16,"ATL"): ("Daniel Jones","2026-12-22T20:02:00Z","https://www.atlantafalcons.com/news/atlanta-falcons-name-daniel-jones-the-starting-quarterback-for-week-16","named Daniel Jones the starting quarterback"),
 (2026,16,"PIT"): ("Will Howard","2026-12-21T20:15:00Z","https://www.steelers.com/news/steelers-to-start-will-howard-at-qb-vs-carolina","Will Howard has yet to make his NFL debut"),
 (2026,16,"NO"): ("Spencer Rattler","2026-12-21T21:07:00Z","https://www.neworleanssaints.com/news/new-orleans-saints-quarterback-spencer-rattler-provided-second-straight-standout-performance","Rattler will make his fourth start this season"),
}
def _get(url):
    with urlopen(Request(url,headers={"User-Agent":"Mozilla/5.0 Team-AI2-Pro/1.0"}),timeout=30) as r:
        return r.read()
def _utc(x):
    t = pd.Timestamp(x)
    if t.tzinfo is None: raise ValueError("QB source timestamp missing timezone")
    return t.tz_convert("UTC")
def _kickoff(value):
    m=re.search(r'(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}:\d{2})\s*([AP]M)\s*ET',str(value),re.I)
    if not m: raise ValueError("QB source guard requires exact DraftKings kickoff date/time ET")
    dt=datetime.strptime(" ".join(m.groups()).upper(),"%m/%d/%Y %I:%M %p")
    return pd.Timestamp(dt.replace(tzinfo=ZoneInfo("America/New_York"))).tz_convert("UTC")
def _slate(salary):
    result={}
    for s in salary:
        team=canonical_team(s["TeamAbbrev"])
        opp=opponent_from_game_info(team,s["Game Info"])
        if not opp: raise ValueError("Invalid QB slate matchup")
        value=(opp,_kickoff(s["Game Info"]))
        if team in result and result[team]!=value: raise ValueError("Conflicting QB slate kickoff")
        result[team]=value
    return result
def _news_claims(payload,team,opp,players,cutoff,week_start):
    """Require current timestamp, headline news, team metadata, explicit team→QB start
    statement and opponent in headline/description. Ignore questions/speculation."""
    claims=[]
    for a in payload.get("articles",[]):
        if a.get("type")!="HeadlineNews": continue
        try: published=_utc(a["published"])
        except (ValueError,KeyError,TypeError): continue
        if not week_start<=published<=cutoff: continue
        if not any(c.get("type")=="team" and str(c.get("teamId"))==str(TEAM_IDS[team]) for c in a.get("categories",[])): continue
        headline=str(a.get("headline","")); desc=str(a.get("description",""))
        if not re.search(r'\b'+re.escape(TEAM_NAMES[opp])+r'\b', headline+" "+desc,re.I): continue
        url=a.get("links",{}).get("web",{}).get("href","")
        if not url.startswith("https://www.espn.com/"): continue
        for p in players:
            pattern=r'\b'+re.escape(TEAM_NAMES[team])+r'\s+(?:will\s+start|to\s+start|named|name)\s+'+re.escape(p)+r'\s+(?:at\s+quarterback|at\s+QB\b|(?:the\s+)?starting\s+quarterback)'
            if any(re.search(pattern,x,re.I) and "?" not in x for x in (headline,desc)):
                claims.append(dict(player=p,source_url=url,published_at=published.isoformat(),kind="explicit_news"))
    return claims
def fetch_starters(salary, baseline, season, week, *, as_of=None, depth_reader=None, getter=None):
    cutoff=_utc(as_of or datetime.now(timezone.utc))
    slate=_slate(salary)
    if any(k<=cutoff for _,k in slate.values()): raise ValueError("Current QB source guard refuses started slate")
    # Monday before the slate's earliest kickoff, ET. Do not use past-week news.
    first=min(k for _,k in slate.values()).tz_convert("America/New_York")
    week_start=(first.normalize()-pd.Timedelta(days=first.weekday())).tz_convert("UTC")
    depth_url=DEPTH_URL.format(season=season)
    depth=(depth_reader or pd.read_csv)(depth_url,usecols=["dt","team","player_name","gsis_id","pos_abb","pos_rank"])
    depth=depth[depth.pos_abb.eq("QB")].copy()
    depth["team"]=depth.team.map(canonical_team)
    # Modern nflverse source has UTC timestamps; reject naive and malformed records.
    depth=depth[depth.dt.astype(str).str.contains(r"(?:Z|[+-]\d\d:\d\d)$",regex=True)]
    depth["_at"]=pd.to_datetime(depth.dt,utc=True,errors="coerce")
    depth=depth[depth._at.le(cutoff)]
    chart_history=depth.copy()
    depth=depth[depth._at.ge(max(week_start,cutoff-pd.Timedelta(hours=72)))]
    getter=getter or _get
    statuses={(canonical_team(r.Team),_norm_name(r.Name)):str(r.current_status).upper().strip() for r in baseline.itertuples()}
    result={}
    def team_source(item):
        team,(opp,kick)=item
        rows=depth[depth.team.eq(team)]
        if rows.empty: raise ValueError(f"{team}: timestamped depth chart missing/stale")
        rows=rows[rows._at.eq(rows._at.max())].copy()
        rows["rank"]=pd.to_numeric(rows.pos_rank,errors="coerce")
        rows=rows.dropna(subset=["rank","player_name","gsis_id"]).sort_values("rank")
        if rows.empty or rows["rank"].duplicated().any() or rows.gsis_id.duplicated().any():
            raise ValueError(f"{team}: ambiguous chart ranks/identities")
        players=list(rows.player_name.astype(str))
        # Candidate identities are precise chart GSIS IDs, not historical starter labels.
        payload=json.loads(getter(NEWS_URL.format(id=TEAM_IDS[team])))
        if not isinstance(payload.get("articles"),list): raise ValueError(f"{team}: invalid news feed")
        claims=_news_claims(payload,team,opp,players,cutoff,week_start)
        official=OFFICIAL_ARTICLES.get((season,week,team))
        if official:
            from bs4 import BeautifulSoup
            p,when,url,phrase=official
            stamp=_utc(when)
            if not week_start<=stamp<=cutoff: raise ValueError(f"{team}: announcement outside pregame cutoff")
            article=" ".join(BeautifulSoup(getter(url),"html.parser").get_text(" ",strip=True).split())
            if phrase.casefold() not in article.casefold(): raise ValueError(f"{team}: official starter article not reverified")
            # Exact team source takes precedence; newer contradictory explicit news
            # is an unresolved reversal, not grounds for silently using a backup.
            if any(_norm_name(c["player"])!=_norm_name(p) and _utc(c["published_at"])>stamp for c in claims):
                raise ValueError(f"{team}: newer starter news conflicts with official announcement")
            claim=dict(player=p,published_at=stamp.isoformat(),source_url=url,kind="official_announcement")
        elif claims:
            stamp=max(_utc(c["published_at"]) for c in claims)
            latest=[c for c in claims if _utc(c["published_at"])==stamp]
            if len({_norm_name(c["player"]) for c in latest})!=1: raise ValueError(f"{team}: conflicting latest starter news")
            claim=latest[0]
        else:
            valid=rows[~rows.player_name.map(lambda p: statuses.get((team,_norm_name(p)),"") in BLOCKED)]
            if valid.empty: raise ValueError(f"{team}: no available chart QB")
            claim=dict(player=str(valid.iloc[0].player_name),published_at=valid.iloc[0]["_at"].isoformat(),source_url=depth_url,kind="depth_chart")
        if claim["kind"] != "depth_chart" and _norm_name(rows.iloc[0].player_name) != _norm_name(claim["player"]):
            # Distinguish a stale, unchanged QB1 rank from a subsequent chart
            # reversal. Never silently override a newly changed QB1.
            t=_utc(claim["published_at"])
            prev=chart_history[chart_history.team.eq(team)&chart_history._at.le(t)&chart_history._at.ge(t-pd.Timedelta(hours=72))]
            prev=prev[prev._at.eq(prev._at.max()) & pd.to_numeric(prev.pos_rank,errors="coerce").eq(1)]
            if len(prev)==1 and _norm_name(prev.iloc[0].player_name)!=_norm_name(rows.iloc[0].player_name):
                raise ValueError(f"{team}: chart QB1 changed after starter announcement; review reversal")
            if prev.empty and cutoff-t>pd.Timedelta(hours=72):
                raise ValueError(f"{team}: older announcement disagrees with chart and historical chart is unavailable")
        found=rows[rows.player_name.map(_norm_name).eq(_norm_name(claim["player"]))]
        if len(found)!=1: raise ValueError(f"{team}: named starter lacks unique current chart ID")
        if statuses.get((team,_norm_name(claim["player"])),"") in BLOCKED:
            raise ValueError(f"{team}: starter announcement conflicts with injury/reserve status")
        claim.update(team=team,gsis_id=str(found.iloc[0].gsis_id),chart_at=found.iloc[0]["_at"].isoformat(),
                     chart_rank=int(found.iloc[0]["rank"]),checked_at=cutoff.isoformat(),kickoff_at=kick.isoformat(),season=season,week=week)
        return team,claim
    with ThreadPoolExecutor(max_workers=8) as ex:
        for team,claim in ex.map(team_source,slate.items()): result[team]=claim
    return result

def _prior(history, season, week):
    h=included_history(history,season,week,prior_seasons=1)
    h=h[h.position.eq("QB") & h.attempts.ge(18)]
    fields=["attempts","completions","passing_yards","passing_tds","interceptions","carries","rushing_yards","rushing_tds","sacks_suffered"]
    h=h.dropna(subset=fields)
    if len(h)<50: raise ValueError("Insufficient pregame empirical QB high-volume sample")
    return {k:float(h[v].mean()) for k,v in COUNT_COLS.items() if v in fields},len(h)

def condition_qb_rates(research,history,claims):
    """Bind only named QB identities to a current team. For sparse/no history,
    shrink onto a real pre-cutoff high-volume QB-game cohort. Never fabricate
    games_played or call a cohort an individual observation."""
    b=research["players"].copy()
    raw=research["raw_rates"].copy()
    adj=research["adjusted_rates"].copy()
    season,week=research["target_season"],research["target_week"]
    h=included_history(history,season,week,prior_seasons=1)
    if "player_id" not in h: raise ValueError("QB rate transfer requires stable GSIS IDs")
    prior,n=_prior(history,season,week)
    reports=[]
    for team,c in claims.items():
        mask=b.Team.map(canonical_team).eq(team)&b.Position.eq("QB")&b.Name.map(_norm_name).eq(_norm_name(c["player"]))
        if mask.sum()!=1: raise ValueError(f"{team}: expected QB {c['player']} missing or ambiguous in salary file")
        idx=b.index[mask][0]; p=str(b.at[idx,"Name"])
        hist=h[h.player_id.astype(str).eq(c["gsis_id"])&h.position.eq("QB")]
        if not hist.empty and not hist.player_name.map(_norm_name).eq(_norm_name(p)).all():
            raise ValueError(f"{team}: chart GSIS ID conflicts with historical player name")
        # Full-volume games estimate individual efficiency, not today's starter role.
        hv=hist[hist.attempts.ge(18)]
        own=make_rates(hv,season,week,prior_seasons=1) if not hv.empty else pd.DataFrame()
        if len(own)>1: raise ValueError(f"{team}: ambiguous QB history")
        count=int(own.iloc[0].games_played) if len(own)==1 else 0
        ownrow=own.iloc[0].to_dict() if count else {}
        current=raw[raw.team.map(canonical_team).eq(team)&raw.position.eq("QB")&raw.player.map(_norm_name).eq(_norm_name(p))]
        if len(current)>1: raise ValueError(f"{team}: ambiguous current QB rate")
        # Preserve normal observed rates when ample current-team history exists.
        if len(current)==1 and float(current.iloc[0].games_played)>=2 and float(current.iloc[0].pass_attempts_pg)>=18:
            rate=current.iloc[0].to_dict(); kind="observed_current_team"
        else:
            rate=dict(ownrow); weight=count/(count+4.)
            for key,v in prior.items():
                x=ownrow.get(key,np.nan)
                rate[key]=weight*float(x)+(1-weight)*v if pd.notna(x) else v
            rate.update(player=p,team=team,position="QB",games_played=count,game="",
                        source=PRIOR_SOURCE if not count else "nflverse pregame individual QB games + empirical cohort shrinkage",
                        latest_observed_season=ownrow.get("latest_observed_season",np.nan),
                        latest_observed_week=ownrow.get("latest_observed_week",np.nan),
                        current_team_max_dk=np.nan,current_team_mean_dk=np.nan,
                        current_team_scored_games=0,
                        qb_prior_sample=n,qb_rate_kind="empirical_prior" if not count else "transferred_or_sparse")
            kind=rate["qb_rate_kind"]
            # Only for already source-backed current starters.
            def replace(frame):
                m=frame.team.map(canonical_team).eq(team)&frame.position.eq("QB")&frame.player.map(_norm_name).eq(_norm_name(p))
                return pd.concat([frame[~m],pd.DataFrame([rate])],ignore_index=True)
            raw=replace(raw); adj=replace(adj)
        score=dk_classic_points({v:rate.get(k,np.nan) for k,v in COUNT_COLS.items()},"QB")
        if not np.isfinite(score) or score<=0: raise ValueError(f"{team}: invalid QB rate projection")
        b.at[idx,"match_status"]="matched"; b.at[idx,"historical_partial_dk"]=score
        b.at[idx,"games_observed"]=rate["games_played"]
        for field in ["latest_observed_season","latest_observed_week","pass_attempts_pg","carries_pg","targets_pg"]:
            if field in rate: b.at[idx,field]=rate[field]
        reports.append(dict(c,rate_kind=kind,individual_games=int(rate["games_played"]),prior_sample=n if kind!="observed_current_team" else 0))
    return dict(research,players=b,raw_rates=raw,adjusted_rates=adj,qb_starters=claims,qb_starter_report=reports)

def require_pool_starters(pool, claims):
    for team,c in claims.items():
        q=pool[pool.TeamAbbrev.map(canonical_team).eq(team)&pool.Position.eq("QB")&pool.optimizer_eligible.eq(True)]
        if len(q)!=1 or _norm_name(q.iloc[0].Name)!=_norm_name(c["player"]):
            raise ValueError(f"{team}: simulation pool does not contain exactly the expected QB {c['player']}")

def require_fresh_cached_starters(claims, as_of=None):
    cutoff=_utc(as_of or datetime.now(timezone.utc))
    if not claims: raise ValueError("Cached build lacks current QB source evidence; refresh")
    for team,c in claims.items():
        if not _utc(c["checked_at"])<=cutoff<_utc(c["kickoff_at"]) or cutoff-_utc(c["checked_at"])>pd.Timedelta(hours=24):
            raise ValueError(f"{team}: cached QB starter sources expired; refresh sources and build")
