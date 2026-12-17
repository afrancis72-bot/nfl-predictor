"""Research-only port of nfl-simulator/workload.py (source blob ee01cde393c4045cd32a03626f5d4b888df31f73).
Feature rows must originate from chronological pregame forecasts.
No production activation or external QB engine dependency.
"""
import numpy as np

TARGETS = (("RB", "car", 1.0), ("RB", "tgt", .5), ("WR", "tgt", .8), ("TE", "tgt", .8))
EXPECTED = ("tgt", "rec", "recyds", "rectd", "car", "ryds", "rtd")
MAIN = {"QB": "pyds", "RB": "ryds", "WR": "recyds", "TE": "recyds"}
COLS = (["w_games", "w_gap"] + [f"w_{k}{n}" for k in ("ts", "cs", "sn", "dk") for n in "13s"] + ["w_exp", "w_pick"]
        + ["p_wr", "p_te", "p_rb", "p_car", "p_all", "b_self", "b_car", "b_tgt"]
        + ["g_imp", "g_spread", "g_total", "g_home", "g_rest", "g_div", "g_hour", "g_week", "q_new", "q_exp"]
        + ["r_1", "r_3", "r_s", "r_dk3"] + [f"e_{k}" for k in (*EXPECTED, "dk", "sd", "plays")])

def train(rows):
    """rows: [(pos, feature vector in COLS order, {stat: actual})] -> {(pos, stat): (columns, models)}."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    out = {}
    for pos, stat, least in TARGETS:
        j = COLS.index("e_" + stat)
        d = [r for r in rows if r[0] == pos and r[1][j] >= least]
        X, y = np.array([r[1] for r in d], float), np.array([r[2][stat] - r[1][j] for r in d])
        use = [i for i in range(len(COLS)) if np.isfinite(X[:, i]).any()]
        out[pos, stat] = (use, [m.fit(X[:, use], y) for m in (
            HistGradientBoostingRegressor(learning_rate=.03, max_iter=150, max_leaf_nodes=7, min_samples_leaf=60,
                                          l2_regularization=20, random_state=0),
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(np.logspace(2, 5, 10))))])
    return out


def vector(f):
    return [f[c] for c in COLS]


def multipliers(models, feats, positions):
    """({player: target multiplier}, {player: carry multiplier})."""
    tm, cm = {}, {}
    for pos, stat, least in TARGETS:
        j, who = COLS.index("e_" + stat), []
        for p, f in feats.items():
            if positions.get(p) == pos and f["e_" + stat] >= least:
                who.append(p)
        if who:
            use, ms = models[pos, stat]
            X = np.array([vector(feats[p]) for p in who], float)
            fix = np.mean([m.predict(X[:, use]) for m in ms], axis=0)
            for p, x, d in zip(who, X[:, j], fix):
                (cm if stat == "car" else tm)[p] = float(np.clip((x + d) / x, .4, 2.5))
    return tm, cm


def combine(a, b):
    return tuple({p: x.get(p, 1.0) * y.get(p, 1.0) for p in {*x, *y}} for x, y in zip(a, b))



def conserve_workload(values, other, factors):
    """Reweight named skill players and OTHER; QB carries remain outside this budget."""
    values=np.asarray(values,dtype=float)
    factors=np.asarray(factors,dtype=float)
    other=float(other)
    if values.shape!=factors.shape or not np.all(np.isfinite(values)) or not np.all(np.isfinite(factors)) or not np.isfinite(other):
        raise ValueError("Invalid workload inputs")
    if np.any(values<0) or other<0 or np.any(factors<.4) or np.any(factors>2.5):
        raise ValueError("Invalid workload bounds")
    budget=float(values.sum()+other)
    adjusted=values*factors
    total=float(adjusted.sum()+other)
    if total==0 or np.all(factors==1):
        return values.copy(),other
    scale=budget/total
    return adjusted*scale,other*scale
