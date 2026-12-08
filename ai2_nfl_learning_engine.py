"""Historical learning engine v1: independent of legacy simulation.
Research only: pregame features, observed outcomes, chronological evaluation.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from props_data import clean_weekly, dk_classic_points
from ai2_nfl_matchups import canonical_team
from ai2_nfl_auto_baselines import _norm_name

KEY=["season","week","name","team","position"]
GROUP=["name","team","position"]
POS=("QB","RB","WR","TE")
STATS=("attempts","completions","passing_yards","passing_tds","interceptions",
       "carries","rushing_yards","rushing_tds","targets","receptions","receiving_yards","receiving_tds")
LABELS=["dk","non_td_dk","td_game",*STATS]

def observed_games(weekly,snaps):
    h=clean_weekly(weekly)
    h["name"]=h.player_name.map(_norm_name)
    h["team"]=h.recent_team.map(canonical_team)
    h["position"]=h.position.str.upper()
    h=h.drop_duplicates(KEY,keep=False)
    h["dk"]=[dk_classic_points(row,row["position"]) for row in h.to_dict("records")]
    td=h[["passing_tds","rushing_tds","receiving_tds"]].sum(axis=1,min_count=1)
    h["td_game"]=(td>0).astype(float).where(td.notna())
    h["non_td_dk"]=h.dk-4*h.passing_tds.fillna(0)-6*(h.rushing_tds.fillna(0)+h.receiving_tds.fillna(0))
    s=snaps.copy()
    if "game_type" in s:s=s[s.game_type.astype(str).str.upper().eq("REG")]
    s["name"]=s.player.map(_norm_name);s["team"]=s.team.map(canonical_team)
    s["position"]=s.position.astype(str).str.upper()
    for c in ("season","week","offense_snaps","offense_pct"):s[c]=pd.to_numeric(s[c],errors="coerce")
    if s.offense_pct.max()<=1:s["offense_pct"]*=100
    s=s[s.position.isin(POS)&s.offense_snaps.between(1,125)&s.offense_pct.between(0,100)]
    s=s.drop_duplicates(KEY,keep=False)
    x=s[KEY+["offense_snaps","offense_pct"]].merge(h[KEY+LABELS],on=KEY,how="outer",indicator=True,validate="one_to_one")
    # Positive offensive snaps but no counting-stat row: zero PARTIAL offensive
    # points, not a claim of zero full DK score (returns/fumbles omitted).
    x["snap_only_zero"]=x._merge.eq("left_only")
    x.loc[x.snap_only_zero,LABELS]=0.
    return x.drop(columns="_merge").sort_values(["season","week"])

def schedule_context(schedule):
    s=schedule[schedule.game_type.astype(str).str.upper().eq("REG")].copy()
    home=s.home_team.map(canonical_team);away=s.away_team.map(canonical_team)
    spread=pd.to_numeric(s.spread_line,errors="coerce");total=pd.to_numeric(s.total_line,errors="coerce")
    spread=spread.where(spread.abs()<=28);total=total.where(total.between(27,68))
    roof=s.get("roof",pd.Series("",index=s.index)).astype(str).str.lower()
    frames=[]
    for side,opp,sign in [(home,away,1),(away,home,-1)]:
        frames.append(pd.DataFrame(dict(season=s.season,week=s.week,team=side,opponent=opp,game=s.game_id,
            home=float(sign==1),spread=sign*spread,game_total=total,implied_points=(total+sign*spread)/2,
            indoor=roof.isin(["dome","closed"]).astype(float).where(roof.isin(["dome","closed","open","outdoors"])))))
    z=pd.concat(frames,ignore_index=True)
    if z.duplicated(["season","week","team"]).any():raise ValueError("Ambiguous team-week schedule")
    return z

def build_week_features(history,context,season,week):
    if (history.season.gt(season)|(history.season.eq(season)&history.week.ge(week))).any():
        raise ValueError("Current or future outcomes in feature builder")
    h=history[history.season.eq(season)].sort_values("week").copy()
    if h.empty:return pd.DataFrame()
    last=h.groupby(["name","position"],sort=False).tail(1)
    last=last[last.week.ge(week-3)]
    base=last[GROUP+["week"]].rename(columns={"week":"last_week"})
    # Team/defense aggregates use every observed prior participant, not only
    # players recently active on the upcoming slate.
    all_prior=h.copy()
    # Contiguous current-team stint, including a return to a former team.
    h["stint"]=h.groupby(["name","position"],sort=False).team.transform(lambda s:s.ne(s.shift()).cumsum())
    h=h[h.stint.eq(h.groupby(["name","position"]).stint.transform("max"))]
    h=h.merge(base[GROUP],on=GROUP,validate="many_to_one")
    cols=LABELS+["offense_snaps","offense_pct"]
    g=h.groupby(GROUP,sort=False)
    x=base.merge(g.size().rename("observed_games").reset_index(),on=GROUP)
    for window in (3,5,8):
        means=g.tail(window).groupby(GROUP)[cols].mean().add_prefix(f"last{window}_").reset_index()
        x=x.merge(means,on=GROUP,validate="one_to_one")
    x=x.merge(g[cols].mean().add_prefix("season_").reset_index(),on=GROUP,validate="one_to_one")
    x=x.merge(g.dk.agg(["median","std","max","min"]).add_prefix("history_dk_").reset_index(),on=GROUP)
    x=x.merge(g.dk.apply(lambda q:(q.dropna()==0).mean()).rename("history_zero_rate").reset_index(),on=GROUP)
    x["weeks_since_observed"]=week-x.last_week
    x["season"]=season;x["week"]=week
    x=x.merge(context[(context.season==season)&(context.week==week)],on=["season","week","team"],validate="many_to_one")
    # Pregame role ranking within team and position, not eventual weekly rank.
    x["role_volume"]=np.where(x.position=="QB",x.last3_attempts,
        np.where(x.position=="RB",x.last3_carries+x.last3_targets,x.last3_targets))
    x["role_rank"]=x.groupby(["team","position"]).role_volume.rank(method="min",ascending=False)
    # Previous opponents' role/position production. All stats strictly lagged.
    prior=all_prior.merge(context[["season","week","team","opponent"]],on=["season","week","team"],validate="many_to_one")
    allowed=prior.groupby(["opponent","position"])[["dk","targets","carries","receiving_yards","rushing_yards","passing_yards"]].mean().add_prefix("defense_allowed_").reset_index()
    x=x.merge(allowed,on=["opponent","position"],how="left",validate="many_to_one")
    # Prior team passing/rushing environment.
    team=prior.groupby(["team","week"])[["attempts","carries","targets","passing_tds","rushing_tds"]].sum(min_count=1).groupby("team").mean().add_prefix("team_prior_").reset_index()
    x=x.merge(team,on="team",how="left",validate="many_to_one")
    return x

def assemble(weekly,snaps,schedule,seasons):
    h=observed_games(weekly,snaps);ctx=schedule_context(schedule)
    frames=[]
    for season in seasons:
        for week in sorted(h.loc[h.season.eq(season),"week"].unique()):
            if week<4:continue
            prior=h[(h.season<season)|((h.season==season)&(h.week<week))]
            x=build_week_features(prior,ctx,season,int(week))
            if x.empty:continue
            actual=h[(h.season==season)&(h.week==week)][KEY+LABELS+["snap_only_zero"]].copy()
            x=x.merge(actual.rename(columns={c:"actual_"+c for c in LABELS}),on=KEY,how="left",validate="one_to_one")
            # No row means unresolved participation, never zero.
            frames.append(x)
    if not frames:raise ValueError("No historical feature rows")
    return pd.concat(frames,ignore_index=True)

def feature_columns(df):
    # Explicit pregame-only allowlist: an accidental outcome column cannot enter training.
    prefixes=("last3_","last5_","last8_","season_","history_dk_","defense_allowed_","team_prior_")
    fixed={"observed_games","history_zero_rate","weeks_since_observed","home","spread","game_total","implied_points","indoor","role_volume","role_rank"}
    return [c for c in df.select_dtypes(include="number").columns if c in fixed or c.startswith(prefixes)]

def fit_and_predict(train,test,*,max_iter=100,depth=4,stat_models=True):
    if not len(train) or not len(test):raise ValueError("Empty train/test")
    if train[["season","week"]].apply(tuple,axis=1).max()>=test[["season","week"]].apply(tuple,axis=1).min():
        raise ValueError("Training overlaps forecast dates")
    fields=feature_columns(train)
    out=[]
    for pos in POS:
        t=train[train.position.eq(pos)&train.actual_dk.notna()]
        p=test[test.position.eq(pos)].copy()
        if p.empty:continue
        if len(t)<200:raise ValueError("Insufficient training: "+pos)
        def fit(label,loss="squared_error",quantile=None):
            eligible=t[t[label].notna()]
            opts=dict(loss=loss,max_iter=max_iter,max_depth=depth,min_samples_leaf=35,
                      l2_regularization=2.,random_state=17,early_stopping=False)
            if quantile is not None:opts["quantile"]=quantile
            model=HistGradientBoostingRegressor(**opts).fit(eligible[fields],eligible[label])
            return model.predict(p[fields])
        p["learned_mean"]=fit("actual_dk")
        for q in (.1,.5,.9):p[f"learned_p{int(q*100)}"]=fit("actual_dk","quantile",q)
        # Enforce quantile ordering without consulting outcomes.
        qs=np.sort(p[["learned_p10","learned_p50","learned_p90"]].to_numpy(),axis=1)
        p[["learned_p10","learned_p50","learned_p90"]]=qs
        p["dependable_median"]=fit("actual_non_td_dk","quantile",.5)
        t_td=t[t.actual_td_game.notna()]
        if t_td.actual_td_game.nunique()==2:
            model=HistGradientBoostingClassifier(max_iter=max_iter,max_depth=depth,min_samples_leaf=35,
              l2_regularization=2.,random_state=17,early_stopping=False).fit(t_td[fields],t_td.actual_td_game.astype(int))
            p["td_probability"]=model.predict_proba(p[fields])[:,1]
        else:p["td_probability"]=float(t_td.actual_td_game.mean())
        applicable={"QB":("attempts","completions","passing_yards","passing_tds","interceptions","carries","rushing_yards","rushing_tds"),
            "RB":("carries","rushing_yards","rushing_tds","targets","receptions","receiving_yards","receiving_tds"),
            "WR":("targets","receptions","receiving_yards","receiving_tds","carries","rushing_yards"),
            "TE":("targets","receptions","receiving_yards","receiving_tds")}[pos]
        for stat in applicable if stat_models else ():
            p["forecast_"+stat]=fit("actual_"+stat) if t["actual_"+stat].notna().sum()>=200 else np.nan
        out.append(p)
    return pd.concat(out,ignore_index=True)

def grade(rows):
    result={}
    for name,g in [("ALL",rows)]+[(p,rows[rows.position.eq(p)]) for p in POS]:
        q=g[g.actual_dk.notna()]
        rec={"pool":len(g),"matched":len(q),"unresolved":len(g)-len(q),"snap_only_zero":int(q.snap_only_zero.eq(True).sum())}
        for col in ("season_dk","last3_dk","history_dk_median","learned_mean","learned_p50","dependable_median"):
            z=q[[col,"actual_dk","actual_non_td_dk"]].dropna()
            actual=z.actual_non_td_dk if col=="dependable_median" else z.actual_dk
            err=z[col]-actual
            rec[col]={"n":len(z),"mae":float(err.abs().mean()),"rmse":float(np.sqrt((err**2).mean())),
                      "bias":float(err.mean()),"within5":float((err.abs()<=5).mean()),
                      "wape_actual_denominator":float(err.abs().sum()/max(actual.abs().sum(),1e-9))}
            if col!="dependable_median":
                ranks=[a[col].corr(a.actual_dk,method="spearman") for _,a in q.groupby(["season","week","position"]) if len(a)>3]
                rec[col]["mean_weekly_rank_corr"]=float(np.nanmean(ranks))
        rec["p90_exceedance"]=float((q.actual_dk>q.learned_p90).mean())
        rec["p10_below"]=float((q.actual_dk<q.learned_p10).mean())
        rec["td_brier"]=float(((q.td_probability-q.actual_td_game)**2).mean())
        rec["stat_mae"]={}
        for stat in STATS:
            c="forecast_"+stat
            if c not in q:continue
            z=q[[c,"actual_"+stat,"season_"+stat]].dropna()
            if len(z):rec["stat_mae"][stat]={"n":len(z),"learned":float((z[c]-z["actual_"+stat]).abs().mean()),"baseline":float((z["season_"+stat]-z["actual_"+stat]).abs().mean())}
        result[name]=rec
    return result
