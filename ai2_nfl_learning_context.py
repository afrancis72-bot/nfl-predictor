"""Historical contextual features for the independent learning engine.
All player and team play-by-play inputs are from strictly earlier weeks.
No current-week injury, game result, or role information is inferred.
"""
import numpy as np
import pandas as pd
from props_data import clean_weekly
from ai2_nfl_auto_baselines import _norm_name
from ai2_nfl_matchups import canonical_team
from ai2_nfl_pbp_drives import PBP_RELEASE
from ai2_nfl_learning_engine import KEY,POS

PBP_COLS=["season","week","season_type","game_id","posteam","yardline_100",
          "pass_attempt","rush_attempt","receiver_player_id","rusher_player_id",
          "two_point_attempt","air_yards","complete_pass"]
ZONE_COLS=["targets","rz20_targets","rz10_targets","rz5_targets","endzone_targets_proxy",
           "air_yards","air_yard_targets","carries","rz20_carries","rz10_carries","rz5_carries"]
def read_pbp_weekly(seasons,reader=pd.read_parquet):
    players=[];teams=[]
    for y in seasons:
        p=reader(PBP_RELEASE.format(season=y),columns=PBP_COLS)
        a,b=aggregate_pbp(p,y)
        players.append(a);teams.append(b)
        print("PBP_CONTEXT_SOURCE",y,len(a),len(b),flush=True)
    return pd.concat(players,ignore_index=True),pd.concat(teams,ignore_index=True)

def aggregate_pbp(p,y):
    p=p.copy()
    if not set(PBP_COLS).issubset(p):raise ValueError("Missing PBP fields")
    if not pd.to_numeric(p.season,errors="coerce").dropna().eq(y).all():raise ValueError("Wrong season")
    p=p[p.season_type.eq("REG")&p.posteam.notna()&p.yardline_100.between(1,99)&p.two_point_attempt.fillna(0).eq(0)].copy()
    p["team"]=p.posteam.map(canonical_team)
    keys=["season","week","team"]
    teams=p[keys+["game_id"]].drop_duplicates()
    if teams.duplicated(keys).any():raise ValueError("Multiple team games per week")
    events=[]
    for event,idcol,kind in [("pass_attempt","receiver_player_id","targets"),("rush_attempt","rusher_player_id","carries")]:
        q=p[p[event].eq(1)&p[idcol].notna()].copy()
        q["player_id"]=q[idcol].astype(str)
        q[kind]=1.
        for zone in (20,10,5):q[f"rz{zone}_{kind}"]=q.yardline_100.le(zone).astype(float)
        if kind=="targets":
            q["endzone_targets_proxy"]=(q.air_yards>=q.yardline_100).astype(float).where(q.air_yards.notna())
            q["air_yard_targets"]=q.air_yards.notna().astype(float)
        cols=[z for z in ZONE_COLS if z in q and (kind in z or (kind=="targets" and z in ("air_yards","air_yard_targets","endzone_targets_proxy")))]
        events.append(q.groupby(keys+["player_id"])[cols].sum(min_count=1).reset_index())
    a=events[0].merge(events[1],on=keys+["player_id"],how="outer",validate="one_to_one")
    for col in ZONE_COLS:
        if col not in a:a[col]=np.nan
        if col not in ("air_yards","endzone_targets_proxy"):a[col]=a[col].fillna(0)
    return a[keys+["player_id"]+ZONE_COLS],teams

def add_context(panel,weekly,players,teams):
    h=clean_weekly(weekly)
    h["name"]=h.player_name.map(_norm_name);h["team"]=h.recent_team.map(canonical_team)
    h=h[h.player_id.notna()].copy();h["player_id"]=h.player_id.astype(str)
    h=h[KEY+["player_id"]].drop_duplicates()
    h=h.drop_duplicates(KEY,keep=False)
    frames=[]
    for (year,week),x in panel.groupby(["season","week"],sort=True):
        # Strictly prior identity mapping, including latest team.
        prev=h[h.season.eq(year)&h.week.lt(week)].sort_values("week")
        ids=prev.drop_duplicates(["player_id"],keep="last")[["name","team","position","player_id"]]
        ids=ids.drop_duplicates(["name","team","position"],keep=False)
        z=x.merge(ids,on=["name","team","position"],how="left",validate="many_to_one")
        hist=players[players.season.eq(year)&players.week.lt(week)]
        tg=teams[teams.season.eq(year)&teams.week.lt(week)]
        # Team-game denominators count games without player targets/carries.
        # Missing identity/coverage stays NaN, never fabricated zero.
        z["context_pbp_covered"]=0.
        for window in (3,8,18):
            games=tg.sort_values("week").groupby("team").tail(window)
            denom=games.groupby("team").size()
            sub=hist.merge(games[["season","week","team"]],on=["season","week","team"],validate="many_to_one")
            ag=sub.groupby(["team","player_id"])[ZONE_COLS].sum(min_count=1).reset_index()
            ag=ag.rename(columns={k:f"context_pbp{window}_{k}" for k in ZONE_COLS})
            z=z.merge(ag,on=["team","player_id"],how="left",validate="many_to_one")
            known=z.player_id.notna()&z.team.isin(denom.index)
            z.loc[known,"context_pbp_covered"]=1.
            for k in ZONE_COLS:
                c=f"context_pbp{window}_{k}"
                if k not in ("air_yards","endzone_targets_proxy"):z.loc[known,c]=z.loc[known,c].fillna(0)
                z[c]=z[c]/z.team.map(denom)
            teamzone=sub.groupby("team")[["rz20_targets","rz10_targets","rz5_carries"]].sum()
            for k in teamzone:
                v=f"context_pbp{window}_{k}"
                d=z.team.map(teamzone[k])/z.team.map(denom)
                z[f"context_pbp{window}_share_{k}"]=z[v]/d.where(d>0)
            n=z[f"context_pbp{window}_air_yard_targets"]
            z[f"context_pbp{window}_air_yards_per_target"]=z[f"context_pbp{window}_air_yards"]/n.where(n>0)
        frames.append(z.drop(columns="player_id"))
    return pd.concat(frames,ignore_index=True)
