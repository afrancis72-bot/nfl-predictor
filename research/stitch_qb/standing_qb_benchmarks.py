"""Standing QB benchmarks: unchanged Bench and walk_bench from Stitch challenge_qb.py.
Source SHA256 5b90c33789f648b07919df8ecaba80de09cba13cc9e3ecef5c09a069205a97fc.
Preserve for research comparisons; not a predictive-engine modification.
"""
from collections import defaultdict
import numpy as np
import qb_engine as Q
import qb_mixture as M

STATS = Q.QB_STATS
BENCH = ("league", "season", "trailing", "oppadj")
SIGNED = ("rush_yards", "dk_points")
POOL = 500

class Bench:
    def __init__(self):
        self.own = defaultdict(list)
        self.allowed = defaultdict(list)
        self.start, self.back = [], []
        self.miss = {a: {s: [] for s in STATS} for a in BENCH[1:]}
        self.X, self.y = {s: [] for s in STATS}, {s: [] for s in STATS}
        self.beta = {}

    def refit(self):
        for s in STATS:
            if len(self.y[s]) >= 200:
                self.beta[s] = np.linalg.lstsq(np.array(self.X[s]), np.array(self.y[s]), rcond=None)[0]

    def centers(self, qb, opp, season):
        own = self.own[qb][-8:]
        now = [x for y, x in self.own[qb] if y == season]
        last = [x for y, x in self.own[qb] if y == season - 1]
        opp8, lg = self.allowed[opp][-8:], self.start[-POOL:]
        out, feats = {a: {} for a in BENCH[1:]}, {}
        for s in STATS:
            L = np.mean([x[s] for x in lg]) if lg else 0.0
            avg = lambda v: np.mean([x[s] for x in v]) if v else L
            t = avg([x for _, x in own])
            se = avg(now or last)
            f = [1.0, t - L, len(own) / 8 * (t - L), se - L, avg(opp8) - L]
            feats[s] = (f, L)
            out["trailing"][s], out["season"][s] = t, se
            out["oppadj"][s] = L + float(np.dot(self.beta[s], f)) if s in self.beta else t
        return out, feats

    def sample(self, arm, stat, center, starter):
        if not starter:
            return np.array([x[stat] for x in self.back[-2 * POOL:]] or [0.0])
        if arm == "league":
            return np.array([x[stat] for x in self.start[-POOL:]] or [0.0])
        x = center[arm][stat] + np.array(self.miss[arm][stat][-POOL:] or [0.0])
        return x if stat in SIGNED else np.maximum(x, 0)


def walk_bench(b, games, listed, top, on_game=None):
    """Advance benchmarks one week; on_game(game, key, pick, centers) runs before anything is learned."""
    b.refit()
    todo = []
    for g in games:
        k = (g.pre.season, g.pre.week, g.pre.team)
        if k in listed:
            pick = top[k]
            c, f = b.centers(pick, g.pre.opp, g.pre.season)
            todo.append((g, k, pick, c, f))
            if on_game:
                on_game(g, k, pick, c)
    for g, k, pick, c, f in todo:
        act = g.qbs[pick].stats() if pick in g.qbs else M.ZERO
        for s in STATS:
            if b.start:
                for a in BENCH[1:]:
                    b.miss[a][s].append(act[s] - c[a][s])
                b.X[s].append(f[s][0])
                b.y[s].append(act[s] - f[s][1])
        b.start.append(act)
        b.back += [g.qbs[q].stats() if q in g.qbs else M.ZERO for q in listed[k] if q != pick]
    for g in games:
        line = g.qbs.get(g.pre.starter)
        if line:
            b.own[g.pre.starter].append((g.pre.season, line.stats()))
            b.allowed[g.pre.opp].append(line.stats())
