"""Team AI2 Pro advanced defensive intelligence. Sits on an UNCHANGED qb_engine.py.

Every defensive effect is a learned multiplier on qb_engine's pregame expectation of the
offense. Where an advanced effect is active it REPLACES qb_engine's basic defense factor and
the two are re-learned jointly. Stacking them would double-count: the basic factor adapts
weekly to the same misses. Multipliers act on rates inside qb_engine's simulation tree, so
reconciliation is untouched.

Two kinds of effect:
  Layer: factors keyed by defense, pressure tier, weather, script or absences.
  Mix:   a player's split over cells (pass depth or field zone) crossed with how the defense
         performs in each cell, e.g. a deep receiver against a defense weak deep.

select() decides which effects survive, on seasons the final test never sees.
"""
import bisect
import copy
import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

import qb_engine as Q

RB_SPECS = {  # non-QB rushing, which qb_engine leaves as one pool ("other_carries")
    "rb_share": ("binom", ("recv",)),               # runner's share of the pool
    "rb_exp": ("binom", ("recv", "team", "def")),   # 10+ yard runs per carry
    "rb_yds": ("yards", ("recv", "team", "def")),   # yards per other carry
    "rb_expyds": ("yards", ("recv",)),              # yards per explosive carry
    "rb_td": ("binom", ("recv", "team", "def")),    # per carry
    "hit": ("binom", ("qb", "def")),                # QB hits per dropback (feeds pressure tier)
}
_ENV = ("wx", "defwx", "script", "defscript")
ADV = {  # component: candidate defensive factors
    "plays": ("script", "wx"),
    "dropback": _ENV + ("trend",),
    "sack": ("trend", "pressure", "script", "frontout"),
    "scramble": ("trend", "pressure", "frontout"),
    "carry": ("qbrun", "script"),
    "target": ("funnel",),
    "catch": ("trend", "pressure", "dbout") + _ENV,
    "ypc": ("trend", "pressure", "dbout") + _ENV,
    "ptd": ("trend", "dbout", "script"),
    "int": ("trend", "pressure", "dbout", "wx", "script"),
    "car_yds": ("trend", "frontout"),
    "rtd": ("trend",),
    "rb_exp": ("trend", "frontout") + _ENV,
    "rb_yds": ("trend", "frontout") + _ENV,
    "rb_td": ("trend", "frontout", "script"),
}
MIX = {"catch": "depth", "ypc": "depth", "ptd": "redzone", "rtd": "redzone", "rb_td": "redzone"}
GROUP = {"wx": "environment", "defwx": "environment", "script": "script", "defscript": "script",
         "dbout": "personnel", "frontout": "personnel"}  # other slots are their own group
DEF_SLOTS = ("def", "defpos")
IDENTITY = DEF_SLOTS + ("trend", "pressure")  # follow one defense, so must be learned together
RUN_STATS = ("rb_carries", "rb_yards", "rb_tds")


def candidates():
    """All (component, group) effects that can be switched on."""
    return {(c, GROUP.get(s, s)) for c, ss in ADV.items() for s in ss} | set(MIX.items())


# ---------- data ----------
@dataclass
class AdvPregame(Q.Pregame):
    """Adds pregame context. None means not verified: the factor stays neutral."""
    roof: str | None = None       # dome, closed, open, outdoors
    wind: float | None = None     # FORECAST at decision time
    temp: float | None = None
    spread: float | None = None   # points this team is favored by, at decision time
    out: dict | None = None       # opposing defense, from missing_share()


@dataclass
class AdvGame(Q.TeamGame):
    runners: dict = field(default_factory=dict)  # id -> [carries, yards, explosive, expl. yards, TDs]
    depth: dict = field(default_factory=dict)    # (qb, receiver) -> {cell: [targets, catches, yards]}
    rz_pass: dict = field(default_factory=dict)  # (qb, receiver) -> {zone: [catches, TDs]}
    rz_rush: dict = field(default_factory=dict)  # runner or QB -> {zone: [carries, TDs]}
    hits: dict = field(default_factory=dict)     # qb -> hits taken

    def validate(self):
        super().validate()

        def need(ok, what):
            if not ok:
                p = self.pre
                raise ValueError(f"inconsistent {what}: {p.season} wk{p.week} {p.team}")
        if self.runners:
            pool = sum(l.plays - l.dropbacks - l.carries for l in self.qbs.values())
            need(sum(v[0] for v in self.runners.values()) == pool, "runner carries")
            need(all(v[2] <= v[0] and v[4] <= v[0] for v in self.runners.values()), "runner line")
        for d, (a, b) in ((self.depth, (0, 1)), (self.rz_pass, (1, 3))):
            for (q, r), cells in d.items():
                v = self.qbs[q].targets[r]
                need(sum(c[0] for c in cells.values()) == v[a]
                     and sum(c[1] for c in cells.values()) == v[b], "receiver cells")


def missing_share(prior_snaps, reports, decision_time):
    """Snap share a defense is missing, from verified pregame reports only.
    prior_snaps: {player: ("db" | "front", snap share in EARLIER games)}
    reports: [(player, "out" | "in", published time)]. Later than decision_time is ignored.
    Returns None (neutral) when nothing was published in time."""
    last = {}
    for player, status, when in sorted(reports, key=lambda r: r[2]):
        if when <= decision_time:
            last[player] = status
    if not last:
        return None
    out = {"db": 0.0, "front": 0.0}
    for player, status in last.items():
        if status == "out" and player in prior_snaps:
            group, share = prior_snaps[player]
            out[group] += share
    return out


# ---------- learning ----------
class Layer(Q.Rate):
    """Multipliers learned against an outside expectation p instead of a league mean."""

    def __init__(self, kind, slots=()):
        super().__init__(kind, ())
        self.slots = tuple(slots)
        self.hp = {s: [math.inf, 0.98, 0.6] for s in self.slots}
        self.mu, self.u = 1.0, 1.0

    def _factor(self, slot, key, t):
        return 1.0 if key is None else super()._factor(slot, key, t)

    @property
    def on(self):
        return any(h[0] != math.inf for h in self.hp.values())

    def boost(self, ctx, t):
        return math.prod(self._factor(s, ctx[s], t) for s in self.slots) if self.on else 1.0

    def absorb(self, rows, p, t):
        return self.observe([(c, n * max(q, 1e-9) / self.u, y / self.u)
                             for (c, n, y), q in zip(rows, p)], t)

    def fit(self, weeks, u=1.0):
        """weeks: [(t, rows, p)], p being the expectation made before that week."""
        self.u = u
        flat = [r for _, rows, _ in weeks for r in rows]
        if not flat or not self.slots:
            return
        n, y = (np.array([r[i] for r in flat], float) for i in (1, 2))
        p = np.array([q for _, _, ps in weeks for q in ps], float)
        m = np.maximum(n * p, 1e-6)
        var = {"binom": m * np.maximum(1 - p, 1e-3), "count": m, "yards": n}[self.kind]
        scale = max(np.mean((y - m) ** 2 / var), 1.0 if self.kind != "yards" else 1e-6)

        def loss():
            self.reset()
            f = []
            for t, rows, ps in weeks:
                f += self.absorb(rows, ps, t)
            return self._loss(p * np.array(f), n, y).sum() / scale
        best = loss()
        for _ in range(2):
            for s in self.slots:
                if all(r[0][s] is None for r in flat):
                    continue
                for i, grid in ((0, Q.K_GRID + (math.inf,)), (1, Q.DECAY_GRID),
                                (2, Q.SEASON_GRID)):
                    if i and self.hp[s][0] == math.inf:
                        break
                    for v in grid:
                        old = self.hp[s][i]
                        if v == old:
                            continue
                        need = 3 if i == 0 and old == math.inf else (-3 if v == math.inf else 0)
                        self.hp[s][i] = v
                        new = loss()
                        if new < best - need:
                            best = new
                        else:
                            self.hp[s][i] = old
        loss()  # leave the state as of the last training week


class Mix:
    """Player's cell split x defense's results by cell, as one multiplier on a rate."""

    def __init__(self, kind, level=()):
        self.share = Layer("binom", ("ent", "defcell"))  # how often each cell is used
        self.perf = Layer(kind, ("defcell", *level))     # how well each cell works, and overall
        self.names, self.h, self.pos = [], {}, {}

    def _use(self, ctx, t):
        """The player's own expected split over cells (sums to 1), before any defense."""
        w = [self.pos.get((ctx["pos"], c), 0) * self.share._factor("ent", (ctx["ent"], c), t)
             for c in self.names]
        return [x / (sum(w) or 1) for x in w]

    def _split(self, cells, cp, uses):
        sr, sp, pr, pp = [], [], [], []
        for (ctx, cc), p, w in zip(cells, cp, uses):
            # his cells must average back to his own expectation, or every defense looks biased
            norm = sum(a * self.h[c] for a, c in zip(w, self.names)) or 1.0
            total = sum(v[0] for v in cc.values())
            for c in self.names:
                key = dict(ctx, ent=(ctx["ent"], c), defcell=(ctx["opp"], c))
                k, y = cc.get(c, (0, 0))
                base = self.pos.get((ctx["pos"], c))
                if total and base:
                    sr.append((key, total, k))
                    sp.append(base)
                if k:
                    pr.append((key, k, y))
                    pp.append(p * self.h[c] / norm)
        return sr, sp, pr, pp

    def fit(self, weeks, u):
        """weeks: [(t, [(ctx, {cell: (n, y)})], p)]"""
        n, y, e = defaultdict(float), defaultdict(float), defaultdict(float)
        pos, tot = defaultdict(float), defaultdict(float)
        for _, cells, cp in weeks:
            for (ctx, cc), p in zip(cells, cp):
                for c, (k, v) in cc.items():
                    n[c] += k
                    y[c] += v
                    e[c] += k * p
                    pos[ctx["pos"], c] += k
                    tot[ctx["pos"]] += k
        self.names = sorted(c for c in n if n[c])
        self.h = {c: max(y[c] / e[c], 1e-3) if e[c] > 0 else 1.0 for c in self.names}
        self.pos = {k: v / tot[k[0]] for k, v in pos.items() if tot[k[0]]}
        S = [(t, *self._split(cells, cp, [self._use(c, t) for c, _ in cells])[:2])
             for t, cells, cp in weeks]
        self.share.fit(S)
        self.share.reset()
        uses = []  # splits as known before each week
        for (t, cells, _), (_, sr, sp) in zip(weeks, S):
            uses.append([self._use(c, t) for c, _ in cells])
            self.share.absorb(sr, sp, t)
        for _ in range(10):  # cell averages depend on each other through the normalization
            e = dict.fromkeys(self.names, 0.0)
            for (_, cells, cp), us in zip(weeks, uses):
                for (_, cc), p, w in zip(cells, cp, us):
                    norm = sum(a * self.h[c] for a, c in zip(w, self.names)) or 1.0
                    for c, (k, _) in cc.items():
                        e[c] += k * p * self.h[c] / norm
            self.h = {c: max(self.h[c] * y[c] / e[c], 1e-3) if e[c] > 0 else 1.0
                      for c in self.names}
        self.perf.fit([(t, *self._split(cells, cp, us)[2:])
                       for (t, cells, cp), us in zip(weeks, uses)], u)

    @property
    def on(self):
        """True when some DEFENSIVE effect is active; a player's own split alone is neutral."""
        return any(x.hp["defcell"][0] != math.inf for x in (self.share, self.perf))

    def boost(self, ctx, t):
        if not self.on:
            return 1.0
        a = b = num = den = 0.0
        for c, w in zip(self.names, self._use(ctx, t)):
            d = (ctx["opp"], c)
            w2 = w * self.share._factor("defcell", d, t)
            a, b = a + w, b + w2
            den += w * self.h[c]
            num += w2 * self.h[c] * self.perf._factor("defcell", d, t)
        level = math.prod(self.perf._factor(s, ctx[s], t) for s in self.perf.slots[1:])
        return level * ((num / b) / (den / a) if a and b and den else 1.0)

    def absorb(self, cells, cp, t):
        sr, sp, pr, pp = self._split(cells, cp, [self._use(c, t) for c, _ in cells])
        self.share.absorb(sr, sp, t)
        self.perf.absorb(pr, pp, t)


class AdvRate(Q.Rate):
    """qb_engine's rate, whose own learning is unchanged, times the defensive multipliers."""

    def __init__(self, kind, slots):
        super().__init__(kind, slots)
        self.mix, self.layer = None, Layer(kind)
        self.dslots = [s for s in self.slots if s in DEF_SLOTS]

    def base(self, ctx, t):
        return super().rate(ctx, t)

    def _basic(self, ctx, t):
        return math.prod(self._factor(s, ctx[s], t) for s in self.dslots)

    def offense(self, ctx, t):
        """Expectation with no defensive adjustment at all."""
        return self.mu * math.prod(self._factor(s, ctx[s], t) for s in self.slots
                                   if s not in DEF_SLOTS)

    @property
    def live(self):
        return bool(self.mix or self.layer.slots)

    def boost(self, ctx, t):
        """Advanced defense relative to qb_engine's basic defense, which it replaces."""
        if not self.live:
            return 1.0
        return ((self.mix.boost(ctx, t) if self.mix else 1.0) * self.layer.boost(ctx, t)
                / self._basic(ctx, t))

    def rate(self, ctx, t):
        r = super().rate(ctx, t) * self.boost(ctx, t)
        return min(.999, max(1e-4, r)) if self.kind == "binom" else r

    def observe(self, rows, t, cells=()):
        if self.live:
            cp = [self.offense(c, t) for c, _ in cells]
            op = [self.offense(c, t) * (self.mix.boost(c, t) if self.mix else 1.0)
                  for c, _, _ in rows]
        p = super().observe(rows, t)
        if self.mix:
            self.mix.absorb(cells, cp, t)
        if self.layer.slots:
            self.layer.absorb(rows, op, t)
        return p


class AdvEngine(Q.QBEngine):
    def __init__(self):
        super().__init__()
        self.rates = {k: AdvRate(*v) for k, v in {**Q.SPECS, **RB_SPECS}.items()}
        self.cuts = {}
        self._hist = None
        self._tiers = {}

    # context
    def _tier(self, comp, slot, pos, team, t):
        """Which third of the league this defense is in now: 0, 1, 2. None until learned."""
        r = self.rates[comp]
        if r.hp[slot][0] == math.inf or not r.state[slot]:
            return None
        k = (comp, t)
        if k not in self._tiers:
            key = (lambda d: (d, pos)) if pos else (lambda d: d)
            teams = {s[0] if pos else s for s in r.state[slot]}
            vals = sorted((r._factor(slot, key(d), t), d) for d in teams)
            self._tiers[k] = {d: 3 * i // len(vals) for i, (_, d) in enumerate(vals)}
        return self._tiers[k].get(team)

    def _bucket(self, name, x):
        cut = self.cuts.get(name)
        return None if x is None or not cut else bisect.bisect_right(cut, x)

    def _ctx(self, pre, qb, role, recv=None, pos=None):
        c = super()._ctx(pre, qb, role, recv, pos)
        t, opp = (pre.season, pre.week), pre.opp
        roof, wind, temp = (getattr(pre, k, None) for k in ("roof", "wind", "temp"))
        w, cold = self._bucket("wind", wind), self._bucket("temp", temp)
        wx = ("indoor" if roof in ("dome", "closed") else None if w is None
              else "windy" if w == 2 else "cold" if cold == 0 else "calm")
        script = self._bucket("spread", getattr(pre, "spread", None))
        tier = self._tier("ypc", "defpos", "WR", opp, t)
        out = getattr(pre, "out", None) or {}

        def absent(g):
            return None if g not in out else 0 if out[g] <= 0 else self._bucket(g, out[g])
        c.update(opp=opp, ent=recv or qb, trend=opp, qbrun=opp, funnel=(opp, pos), wx=wx, script=script,
                 pressure=self._tier("hit", "def", None, opp, t),
                 defwx=None if tier is None or wx is None else (tier, wx),
                 defscript=None if tier is None or script is None else (tier, script),
                 dbout=absent("db"), frontout=absent("front"))
        return c

    def _rows(self, g):
        out, pre = super()._rows(g), g.pre
        c0 = self._ctx(pre, pre.starter, "start")
        for q, h in getattr(g, "hits", {}).items():
            if g.qbs[q].dropbacks:
                out["hit"].append((self._ctx(pre, q, "start"), g.qbs[q].dropbacks, h))
        run = getattr(g, "runners", {})
        pool = sum(v[0] for v in run.values())
        if pool:
            got = defaultdict(lambda: [0] * 5)
            for r, v in run.items():
                k = self._runner(pre, r)
                got[k] = [a + b for a, b in zip(got[k], v)]
            for r in self._runners(pre):
                c = dict(c0, **self._ctx(pre, pre.starter, "start", r, "RB"))
                car, yd, ex, exy, td = got[r]
                out["rb_share"].append((c, pool, car))
                for comp, n, y in (("rb_exp", car, ex), ("rb_yds", car - ex, yd - exy),
                                   ("rb_expyds", ex, exy), ("rb_td", car, td)):
                    if n:
                        out[comp].append((c, n, y))
        return out

    @staticmethod
    def _runners(pre):
        return [r for r, p in pre.active.items() if p == "RB"] + [("OTHER", pre.team)]

    @staticmethod
    def _runner(pre, r):
        return r if pre.active.get(r) == "RB" else ("OTHER", pre.team)

    def _cells(self, g):
        """Cell rows per component: {comp: [(ctx, {cell: (n, y)})]}."""
        out, pre = defaultdict(list), g.pre

        def ctx(q, r):
            role = self.role(pre) if q == pre.starter else "relief"
            known = r in pre.active
            return self._ctx(pre, q, role, r if known else ("OTHER", pre.team),
                             pre.active[r] if known else "OTHER")
        for (q, r), cc in getattr(g, "depth", {}).items():
            c = ctx(q, r)
            out["catch"].append((c, {k: (v[0], v[1]) for k, v in cc.items()}))
            out["ypc"].append((c, {k: (v[1], v[2]) for k, v in cc.items() if v[1]}))
        for (q, r), cc in getattr(g, "rz_pass", {}).items():
            out["ptd"].append((ctx(q, r), {k: tuple(v) for k, v in cc.items()}))
        for r, cc in getattr(g, "rz_rush", {}).items():
            cells = {k: tuple(v) for k, v in cc.items()}
            if r in g.qbs:
                # QB rows elsewhere have pos None; keep that so the split matches
                out["rtd"].append((self._ctx(pre, r, "start"), cells))
            else:
                out["rb_td"].append((self._ctx(pre, pre.starter, "start",
                                               self._runner(pre, r), "RB"), cells))
        return out

    def _week(self, games):
        rows, cells = defaultdict(list), defaultdict(list)
        for g in games:
            for k, v in self._rows(g).items():
                rows[k] += v
            for k, v in self._cells(g).items():
                cells[k] += v
        return rows, cells

    def _absorb(self, rows, cells, t):
        for k, v in rows.items():
            self.rates[k].observe(v, t, cells.get(k, ()))
        self._tiers = {}

    # fitting
    def fit(self, games):
        """Fit qb_engine's own model only. Then call fit_layers() to add defense."""
        self.__init__()
        pres = [g.pre for g in games]
        for name, third in (("wind", 1), ("temp", 1), ("spread", 1)):
            x = [getattr(p, name, None) for p in pres]
            x = [v for v in x if v is not None]
            if x:
                self.cuts[name] = [float(v) for v in np.quantile(x, (1 / 3, 2 / 3))]
        for g in ("db", "front"):
            x = [(getattr(p, "out", None) or {}).get(g, 0) for p in pres]
            x = [v for v in x if v > 0]
            if x:  # bucket 1 = some missing, 2 = more than usual; 0 is nobody missing
                self.cuts[g] = [0.0, float(np.median(x))]
        data, weeks = defaultdict(list), Q.by_week(games)
        for t, wk in weeks:
            for k, v in self._week(wk)[0].items():
                data[k].append((t, v))
            self._note_starters(wk)
        for k, r in self.rates.items():
            r.fit(data[k])
            r.reset()
        # replay in time order so tiers and expectations are what was known that week
        self.last_start, self.exit_shares, self._hist = {}, [], defaultdict(list)
        for t, wk in weeks:
            rows, cells = self._week(wk)
            for k, v in rows.items():
                r, cl = self.rates[k], cells.get(k, [])
                cp = [r.offense(c, t) for c, _ in cl]
                self._hist[k].append((t, v, [r.offense(c, t) for c, _, _ in v], cl, cp))
            self._absorb(rows, cells, t)
            self._note_starters(wk)
        return self

    def fit_layers(self, pairs):
        """Switch on exactly these (component, group) effects; likelihood may still refuse them."""
        for k, r in self.rates.items():
            h = self._hist[k]
            r.mix, r.layer = None, Layer(r.kind)
            extra = [s for s in ADV.get(k, ()) if (k, GROUP.get(s, s)) in pairs]
            ident = r.dslots + [s for s in extra if s in IDENTITY]

            def start(layer):  # begin from qb_engine's own fitted defense settings
                for s in r.dslots:
                    if s in layer.hp:
                        layer.hp[s] = list(r.hp[s])
            u = 1.0 if r.kind == "binom" else r.mu
            if k in MIX and (k, MIX[k]) in pairs and any(x[3] for x in h):
                r.mix = Mix(r.kind, ident)
                start(r.mix.perf)
                r.mix.fit([(t, cl, cp) for t, _, _, cl, cp in h], u)
                if not r.mix.on:
                    r.mix = None
            if not extra:
                continue
            layer = Layer(r.kind, [s for s in extra if s not in IDENTITY] if r.mix
                          else r.dslots + extra)
            start(layer)
            weeks = []
            if r.mix:  # replay the mix so the layer sees only what it left unexplained
                for m in (r.mix.share, r.mix.perf):
                    m.reset()
            for t, rows, p, cl, cp in h:
                mb = [r.mix.boost(c, t) for c, _, _ in rows] if r.mix else [1.0] * len(rows)
                weeks.append((t, rows, [a * b for a, b in zip(p, mb)]))
                if r.mix:
                    r.mix.absorb(cl, cp, t)
            layer.fit(weeks, u)
            if any(layer.hp[s][0] != math.inf for s in layer.slots if s not in DEF_SLOTS):
                r.layer = layer
        return self

    def clone(self):
        h, self._hist = self._hist, None
        c = copy.deepcopy(self)
        self._hist = c._hist = h
        return c

    def freeze_def(self, t):
        """Pin everything known about defenses at time t; offense and QBs keep learning."""
        for r in self.rates.values():
            r.frozen = {s: t for s in r.slots if s in DEF_SLOTS}
            r.layer.frozen = {s: t for s in r.layer.slots}
            if r.mix:
                r.mix.share.frozen = {"defcell": t}
                r.mix.perf.frozen = {s: t for s in r.mix.perf.slots}

    def observe(self, games):
        if len({(g.pre.season, g.pre.week) for g in games}) != 1:
            raise ValueError("observe() takes one week at a time")
        self._absorb(*self._week(games), (games[0].pre.season, games[0].pre.week))
        self._note_starters(games)

    def simulate(self, pre, n=2000, seed=0, plays=None, dropback=None, shares=None,
                 rec_rates=None):
        """As qb_engine, plus "runners". Supplied shares and rec_rates get the advanced
        multipliers here, because qb_engine would otherwise bypass them."""
        R, t, role = self.rates, (pre.season, pre.week), self.role(pre)

        def boost(k, r):
            return R[k].boost(self._ctx(pre, pre.starter, role, r, pre.active.get(r)), t)
        shares = shares and {r: v * boost("target", r) for r, v in shares.items()}
        rec_rates = rec_rates and {r: {k: v * boost(k, r) for k, v in d.items()}
                                   for r, d in rec_rates.items()}
        out = super().simulate(pre, n, seed, plays, dropback, shares, rec_rates)
        rng = np.random.default_rng([*np.atleast_1d(seed), 7])
        ids = self._runners(pre)
        cs = [self._ctx(pre, pre.starter, "start", r, "RB") for r in ids]
        S = R["rb_share"]
        car = Q.allocate(rng, out["other_carries"], [S.rate(c, t) for c in cs], S.disp)
        out["runners"] = {}
        for j, (r, c) in enumerate(zip(ids, cs)):
            k = car[:, j]
            ex = R["rb_exp"].draw(rng, k, c, t)
            exy = np.maximum(R["rb_expyds"].draw(rng, ex, c, t), 10 * ex)
            out["runners"][r] = dict(
                rb_carries=k, explosive=ex, rb_tds=R["rb_td"].draw(rng, k, c, t),
                rb_yards=R["rb_yds"].draw(rng, k - ex, c, t) + exy)
        return out

    # explanation
    def active(self):
        """Every defensive effect the data switched on, with its learned settings."""
        out = {}
        for k, r in self.rates.items():
            parts = {"": r.layer}
            if r.mix:
                parts.update({f"{MIX[k]} usage:": r.mix.share, f"{MIX[k]} result:": r.mix.perf})
            for label, x in parts.items():
                for s, h in x.hp.items():
                    if h[0] != math.inf and s != "ent" and s not in DEF_SLOTS:
                        out[k, label + s] = dict(strength=h[0], weekly=h[1], offseason=h[2])
        return out

    def blame(self, games):
        """Before observe(): how each active effect changed each individual prediction.
        gain > 0 means that effect brought this statistic closer to what happened."""
        out = []
        for g in games:
            t = (g.pre.season, g.pre.week)
            for k, rows in self._rows(g).items():
                r = self.rates[k]
                for c, n, y in rows:
                    f = {s: r.layer._factor(s, c[s], t) for s in r.layer.slots
                         if s not in DEF_SLOTS}
                    if r.mix:
                        f[MIX[k]] = r.mix.boost(c, t) / r._basic(c, t)
                    full = r.rate(c, t)
                    for s, v in f.items():
                        if abs(v - 1) > 1e-9:
                            a, b = (float(r._loss(np.array([p]), np.array([n]),
                                                  np.array([y]))[0]) for p in (full / v, full))
                            out.append(dict(season=t[0], week=t[1], team=g.pre.team,
                                            opp=g.pre.opp, who=c["ent"], component=k, effect=s,
                                            multiplier=v, expected=n * full, actual=y, gain=a - b))
        return out


# ---------- evaluation ----------
def _bh(ps, q):
    """Benjamini-Hochberg: which p-values survive."""
    order, keep = sorted(range(len(ps)), key=lambda i: ps[i]), set()
    for rank, i in enumerate(order, 1):
        if ps[i] <= q * rank / len(ps):
            keep = set(order[:rank])
    return [i in keep for i in range(len(ps))]


def select(games, val_seasons, pairs=None, q=.05, seed=0):
    """Which effects beat plain qb_engine out of sample? Never include the test season.
    Scores exact component likelihood (no simulation noise) on weekly totals; a sign-flip
    test gives p, corrected across every candidate, including those that never switched on."""
    pairs = candidates() if pairs is None else set(pairs)
    diff, on = defaultdict(list), set()
    for s in val_seasons:
        train = [g for g in games if g.pre.season < s]
        weeks = Q.by_week([g for g in games if g.pre.season == s])
        if not train or not weeks:
            raise ValueError(f"need games before and during {s}")
        base = AdvEngine().fit(train)
        for group in sorted({g for _, g in pairs}):
            arm = base.clone().fit_layers({p for p in pairs if p[1] == group})
            live = [k for k, r in arm.rates.items() if r.live]
            on.update((k, group) for k in live)
            for t, wk in weeks:
                rows, cells = arm._week(wk)
                for k in live:
                    if rows.get(k):
                        r = arm.rates[k]
                        n, y = (np.array([x[i] for x in rows[k]], float) for i in (1, 2))
                        pb = np.array([r.base(c, t) for c, _, _ in rows[k]])
                        pa = np.array([r.rate(c, t) for c, _, _ in rows[k]])
                        diff[k, group].append(float((r._loss(pb, n, y) - r._loss(pa, n, y)).sum()))
                arm._absorb(rows, cells, t)
                arm._note_starters(wk)
    rng, table = np.random.default_rng(seed), []
    for k in sorted(pairs):
        d = np.array(diff.get(k, [0.0]))
        flips = (rng.choice((-1, 1), (10000, len(d))) * d).sum(1)
        p = float((1 + (flips >= d.sum()).sum()) / 10001) if k in on else 1.0
        table.append(dict(component=k[0], group=k[1], switched_on=k in on,
                          gain=float(d.sum()), p=p))
    for row, keep in zip(table, _bh([r["p"] for r in table], q)):
        row["keep"] = keep
    return table


def kept(table):
    return {(r["component"], r["group"]) for r in table if r["keep"]}


def walk_forward(games, test_season, pairs, n=1000, trail=8):
    """Arms, scored by CRPS:  u = advanced;  base = identical without advanced defense;
    f = advanced, defensive knowledge frozen at season start.
    QB benchmarks: b = last 8 starts as a raw list (qb_engine's); s = same 8-start average
    with a league-wide spread (the fair version); league = all QBs pooled, no QB knowledge."""
    train = [g for g in games if g.pre.season < test_season]
    weeks = Q.by_week([g for g in games if g.pre.season == test_season])
    if not train or not weeks:
        raise ValueError("need games before and during test_season")
    plain = AdvEngine().fit(train)
    adv = plain.clone().fit_layers(pairs)
    arms = {"u": adv, "base": plain, "f": adv.clone()}
    arms["f"].freeze_def(weeks[0][0])
    for a in arms.values():
        a._hist = None
    hist, pool, resid = defaultdict(list), [], defaultdict(list)

    def remember(g):
        l = g.qbs.get(g.pre.starter)
        if l:
            st, h = l.stats(), hist[g.pre.starter][-trail:]
            for k in Q.QB_STATS if len(h) >= 2 else ():
                resid[k].append(st[k] - np.mean([x[k] for x in h]))
            hist[g.pre.starter].append(st)
            pool.append(st)
    for _, wk in Q.by_week(train):
        for g in wk:
            remember(g)
    rows, diag = [], []
    for t, wk in weeks:
        for i, g in enumerate(wk):
            p = g.pre
            line = g.qbs.get(p.starter)
            if line is None:
                continue
            sims = {a: e.simulate(p, n, [*t, i]) for a, e in arms.items()}
            tag = dict(season=t[0], week=t, team=p.team, opp=p.opp, qb=p.starter)

            def score(who, stat, get, y, extra=None):
                x = {a: np.asarray(get(s), float) for a, s in sims.items()}
                lo, hi = np.quantile(x["u"], (.1, .9))
                r = dict(tag, who=who, stat=stat, actual=float(y), cover=lo <= y <= hi,
                         mean=float(x["u"].mean()), mean_base=float(x["base"].mean()),
                         b=math.nan, s=math.nan, league=math.nan)
                r.update({a: Q.crps(v, y) for a, v in x.items()})
                r.update({a: Q.crps(v, y) for a, v in (extra or {}).items()})
                rows.append(r)
            h, act = hist[p.starter][-trail:], line.stats()
            for s in Q.QB_STATS:
                lg = [x[s] for x in pool[-500:]]
                ex = {"league": lg}
                if len(h) >= 2:
                    own = [x[s] for x in h]
                    sm = np.mean(own) + np.array(resid[s][-500:] or [0.0])
                    if s not in ("rush_yards", "dk_points"):
                        sm = np.maximum(sm, 0)
                    ex.update(b=own, s=sm)
                score(p.starter, s, lambda z, s=s: z["qbs"][p.starter][s], act[s], ex)
            for r in p.active:
                v = np.sum([l.targets.get(r, (0,) * 4) for l in g.qbs.values()], axis=0)
                for s, y in zip(Q.REC_STATS, v):
                    score(r, s, lambda z, r=r, s=s: z["receivers"][r][s], y)
            run = getattr(g, "runners", {})
            for r in AdvEngine._runners(p)[:-1] if run else ():
                v = run.get(r, [0] * 5)
                for s, y in zip(RUN_STATS, (v[0], v[1], v[4])):
                    score(r, s, lambda z, r=r, s=s: z["runners"][r][s], y)
            diag += [dict(tag, **d) for d in Q.diagnose(
                sims["u"]["qbs"][p.starter], sims["u"]["plays"], line,
                sum(l.plays for l in g.qbs.values()))]
        for g in wk:
            remember(g)
        for a in arms.values():
            a.observe(wk)
    return rows, diag


def report(rows):
    def fmt(r, a):
        c = Q.compare(r, a)
        return "-" if c is None else f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]"
    print("% CRPS improvement of the advanced model [95% week-block interval]")
    print(f"{'statistic':<12}{'n':>6}{'bias':>7}{'cover80':>8}"
          + "".join(f"{x:>23}" for x in ("vs no advanced", "vs frozen defense",
                                         "vs league average", "vs fair trailing")))
    for s in Q.QB_STATS + Q.REC_STATS + RUN_STATS:
        r = [x for x in rows if x["stat"] == s]
        if r:
            print(f"{s:<12}{len(r):>6}{np.mean([x['mean'] - x['actual'] for x in r]):>7.2f}"
                  f"{np.mean([x['cover'] for x in r]):>8.2f}"
                  + "".join(f"{fmt(r, a):>23}" for a in ("base", "f", "league", "s")))


def evolution(engine, games, comps=("sack", "catch", "ypc", "rb_exp", "rb_yds"), q=.05):
    """Is a defense really changing? Tests each defense's weekly opponent-adjusted results
    for a trend, corrected across all defenses and components. Advances engine's state.
    direction > 0: the offense's rate against this defense is rising."""
    dev = defaultdict(list)
    for t, wk in Q.by_week(games):
        rows, cells = engine._week(wk)
        for k in comps:
            r, agg = engine.rates[k], defaultdict(lambda: [0.0, 0.0])
            for c, n, y in rows.get(k, ()):
                p = r.mu * math.prod(r._factor(s, c[s], t) for s in r.slots if s not in DEF_SLOTS)
                agg[c["trend"]][0] += y - n * p
                agg[c["trend"]][1] += n * p * max(1 - p, .01) if r.kind == "binom" else n * r.disp
            for d, (e, v) in agg.items():
                if v > 0:
                    dev[k, d].append((t[1], e / math.sqrt(v)))
        engine._absorb(rows, cells, t)
        engine._note_starters(wk)
    out = []
    for k in comps:
        mine = {d: np.array(v) for (c, d), v in dev.items() if c == k and len(v) >= 6}
        if not mine:
            continue
        # spread of weekly results around each defense's own average is the noise level
        sd = math.sqrt(sum(((v[:, 1] - v[:, 1].mean()) ** 2).sum() for v in mine.values())
                       / sum(len(v) - 1 for v in mine.values()))
        for d, v in mine.items():
            w = v[:, 0] - v[:, 0].mean()
            z = float((w * v[:, 1]).sum() / (sd * math.sqrt((w ** 2).sum())))
            out.append(dict(component=k, defense=d, direction=z,
                            p=math.erfc(abs(z) / math.sqrt(2))))
    for r, sig in zip(out, _bh([r["p"] for r in out], q)):
        r["real"] = sig
    return sorted(out, key=lambda r: r["p"])


# ---------- nflverse loading ----------
def load_nflverse(pbp_csvs, roster_csvs, starters, absences=None):
    """qb_engine's loader plus depth, red zone, runners, hits and environment.
    absences: {(season, week, DEFENSE team): missing_share() result}."""
    base = {(g.pre.season, g.pre.week, g.pre.team): g
            for g in Q.load_nflverse(pbp_csvs, roster_csvs, starters)}
    qbs = set()
    for path in roster_csvs:
        with open(path, newline="", encoding="utf-8") as fh:
            qbs.update(r["gsis_id"] for r in csv.DictReader(fh) if r["position"] == "QB")
    plays = defaultdict(list)
    for path in pbp_csvs:
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["posteam"] and r["play_type"] in ("pass", "run", "qb_kneel", "qb_spike") \
                        and not Q._f(r, "two_point_attempt"):
                    plays[int(r["season"]), int(r["week"]), r["posteam"]].append(r)
    out = []
    for key, g0 in base.items():
        ps = sorted(plays[key], key=lambda r: float(r["play_id"]))
        a, o = ps[0], g0.pre
        spread = _num(a, "spread_line")  # nflverse: positive = home favored
        if spread is not None and a.get("home_team") != o.team:
            spread = -spread
        pre = AdvPregame(**vars(o), roof=a.get("roof") or None, wind=_num(a, "wind"),
                         temp=_num(a, "temp"), spread=spread,
                         out=(absences or {}).get((o.season, o.week, o.opp)))
        g, qb = AdvGame(pre, g0.qbs), o.starter

        def add(d, k, cell, vals):
            v = d.setdefault(k, {}).setdefault(cell, [0] * len(vals))
            for i, x in enumerate(vals):
                v[i] += x
        for r in ps:
            scr, yl = Q._f(r, "qb_scramble"), _num(r, "yardline_100")
            zone = "4 unknown" if yl is None else "1 in5" if yl <= 5 else "2 in10" if yl <= 10 \
                else "3 in20" if yl <= 20 else "4 open"
            drop = scr or Q._f(r, "pass_attempt") or Q._f(r, "sack")
            if not drop and not Q._f(r, "rush_attempt"):
                continue
            if drop:
                passer = r["rusher_player_id"] if scr else r["passer_player_id"]
                if passer not in qbs:
                    continue
                qb = passer
                g.hits[qb] = g.hits.get(qb, 0) + int(Q._f(r, "qb_hit") or Q._f(r, "sack"))
            td, yd = int(Q._f(r, "rush_touchdown")), Q._f(r, "rushing_yards")
            if scr:
                add(g.rz_rush, qb, zone, (1, td))
            elif not drop:
                who = r["rusher_player_id"]
                add(g.rz_rush, who, zone, (1, td))
                if who != qb:
                    v = g.runners.setdefault(who, [0] * 5)
                    big = yd >= 10
                    for i, x in enumerate((1, yd, int(big), yd if big else 0, td)):
                        v[i] += x
            elif not Q._f(r, "sack"):
                rid, ca = r["receiver_player_id"], int(Q._f(r, "complete_pass"))
                if rid in ("", "NA") and not ca:
                    continue
                k, air = (qb, rid or "UNKNOWN"), _num(r, "air_yards")
                cell = "unknown" if air is None else "short" if air < 10 \
                    else "mid" if air < 20 else "deep"
                add(g.depth, k, cell, (1, ca, Q._f(r, "passing_yards") if ca else 0))
                if ca:
                    add(g.rz_pass, k, zone, (1, int(Q._f(r, "pass_touchdown"))))
        g.validate()
        out.append(g)
    return out


def _num(r, k):
    v = r.get(k)
    return None if v in (None, "", "NA") else float(v)