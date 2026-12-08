"""Leakage-free scoring when the starter is uncertain. Uses qb_engine / def_engine unchanged.

Forecast: split the simulations among possible starters by pregame probability. Each simulated
game has one starter, so passing and receiving still reconcile within it.
Score:    EVERY quarterback on the pregame active list, in EVERY game. A quarterback who never
          plays has an actual line of zero, and the forecast is judged on that. Nothing that
          happens in the game can remove a row.
Learn:    after the game, observe() receives the true starter, which is then history.
"""
import math
from collections import defaultdict
from dataclasses import replace

import numpy as np

import qb_engine as Q

ZERO = Q.QBLine().stats()


def shares(probs, n):
    """Whole simulations per QB: largest-remainder rounding, always totalling n."""
    tot = sum(probs.values())
    if not probs or tot <= 0:
        raise ValueError("need at least one quarterback with positive probability")
    raw = {q: n * p / tot for q, p in probs.items()}
    out = {q: int(v) for q, v in raw.items()}
    for q in sorted(raw, key=lambda q: out[q] - raw[q])[:n - sum(out.values())]:
        out[q] += 1
    return out


def simulate(engine, pre, probs, n=2000, seed=0, **hooks):
    """Same shape as engine.simulate(), with every QB in probs present."""
    qbs = {q: {k: np.zeros(n) for k in ("plays", "dropbacks", *Q.QB_STATS)} for q in probs}
    rec, plays, carries, at = defaultdict(dict), np.zeros(n, int), np.zeros(n, int), 0
    for q, c in shares(probs, n).items():
        if not c:
            continue
        rest = [x for x in probs if x != q]
        # the likeliest other QB relieves; with no other listed, qb_engine's anonymous backup
        pre_q = replace(pre, starter=q, backup=max(rest, key=probs.get) if rest else "RELIEF")
        s = engine.simulate(pre_q, c, seed, **hooks)
        cut = slice(at, at + c)
        for who, st in s["qbs"].items():
            line = qbs.setdefault(who, {k: np.zeros(n) for k in st})
            for k, v in st.items():
                line[k][cut] = v
        for r, st in s["receivers"].items():
            for k, v in st.items():
                rec[r].setdefault(k, np.zeros(n))[cut] = v
        plays[cut], carries[cut] = s["plays"], s["other_carries"]
        at += c
    return dict(qbs=qbs, receivers=dict(rec), plays=plays, other_carries=carries)


def score_game(sims, game, listed):
    """sims: {arm: simulation}. listed: every QB active before kickoff. One row per QB-stat and
    receiver-stat, whatever happened."""
    rows, p = [], game.pre
    tag = dict(season=p.season, week=(p.season, p.week), team=p.team)

    def add(who, kind, stat, get, y):
        rows.append(dict(tag, who=who, kind=kind, stat=stat, actual=float(y),
                         **{a: Q.crps(get(s), y) for a, s in sims.items()}))
    for q in listed:
        line = game.qbs.get(q)
        act = line.stats() if line else ZERO
        for s in Q.QB_STATS:
            add(q, "qb", s, lambda z: z["qbs"][q][s] if q in z["qbs"] else np.zeros(1), act[s])
    for r in p.active:
        v = np.sum([l.targets.get(r, (0,) * 4) for l in game.qbs.values()], axis=0)
        for s, y in zip(Q.REC_STATS, v):
            add(r, "rec", s, lambda z: z["receivers"][r][s], y)
    return rows


def walk_forward(games, test_season, probs, rule, n=1000):
    """games: loaded with TRUE starters (used only once each game is history).
    probs: {(season, week, team): {qb: probability}};  rule: {same key: qb}.
    Arms: mix = probabilities; rule = one certain starter; known = true starter, an
    after-the-fact ceiling that no real forecast can use."""
    train = [g for g in games if g.pre.season < test_season]
    engine = Q.QBEngine().fit(train)
    rows, lost = [], 0
    for t, wk in Q.by_week([g for g in games if g.pre.season == test_season]):
        for i, g in enumerate(wk):
            k = (*t, g.pre.team)
            if not probs.get(k):
                lost += 1
                continue
            listed = sorted(probs[k])
            pick = rule.get(k) or max(probs[k], key=probs[k].get)
            one = lambda q: {x: float(x == q) for x in {*listed, q}}
            p = {q: probs[k][q] for q in listed}
            sims = {a: simulate(engine, g.pre, w, n, [*t, i]) for a, w in
                    (("mix", p), ("rule", one(pick)), ("known", one(g.pre.starter)))}
            # pre.starter is the truth here; a forecast arm must not be able to see it
            new = score_game(sims, g, listed)
            for r in new:
                r["wrong"] = pick != g.pre.starter
                r["skipped_before"] = pick not in g.qbs
            rows += new
        engine.observe(wk)
    if lost:
        print(f"WARNING: {lost} team games have no pregame QB list and are unscored")
    return rows


def report(rows):
    print("% CRPS improvement [95% week-block interval]")
    f = lambda r, a, b: "%.2f [%.2f, %.2f]" % Q.compare(r, a, b)
    for kind, stats in (("qb", ("attempts", "pass_yards", "pass_tds", "dk_points")),
                        ("rec", ("receptions", "rec_yards"))):
        for s in stats:
            r = [x for x in rows if x["stat"] == s and x["kind"] == kind]
            w = [x for x in r if x["wrong"]]
            print(f"{s:<11} n {len(r):<6} mixture vs rule {f(r, 'rule', 'mix'):<24}"
                  f" ceiling vs rule {f(r, 'rule', 'known'):<24}"
                  + (f" | rule wrong: n {len(w)} mixture vs rule {f(w, 'rule', 'mix')}" if w else ""))
