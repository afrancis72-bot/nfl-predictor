"""Team AI2 Pro quarterback module. Needs Python 3.10+ and numpy.

One simulated team game is a tree of splits, so totals reconcile by construction:
  plays -> starter/relief tenure -> dropbacks | rushes
  dropbacks -> sacks | scrambles | attempts
  attempts -> untargeted | targets by receiver -> catches -> yards, TDs
  incompletions -> interceptions;  rushes -> QB carries | other carries
A QB's passing line IS the sum of his receivers' lines.

Each split is a Rate: league mean x learned factors (QB, receiver, defense, team, role).
Factor strength and forgetting are chosen by one-step-ahead likelihood; a factor that
does not earn its place is switched off. The grids below are search bounds only.
"""
import copy
import csv
import math
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import permutations

import numpy as np

K_GRID = (2, 8, 32, 128, 512, 2048)
DECAY_GRID = (1.0, 0.98, 0.95, 0.9, 0.8)      # evidence kept per week
SEASON_GRID = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)  # evidence kept per offseason
QB_SLOTS = ("qb", "qbpos", "qbrecv")
_REC = ("pos", "recv", "qb", "defpos", "role")
SPECS = {  # component: (likelihood, factors)
    "plays": ("count", ("team", "def")),                    # per team-game
    "exit": ("binom", ("qb",)),                             # starter did not play every snap
    "dropback": ("binom", ("team", "qb", "def", "role")),   # per play
    "sack": ("binom", ("qb", "team", "def", "role")),       # per dropback
    "scramble": ("binom", ("qb", "def", "role")),           # per unsacked dropback
    "carry": ("binom", ("qb", "team", "role")),             # QB share of non-scramble rushes
    "untargeted": ("binom", ("qb", "role")),                # per attempt
    "target": ("binom", ("pos", "recv", "qbpos", "qbrecv")),  # share of targeted attempts
    "catch": ("binom", _REC),                               # per target
    "ypc": ("yards", _REC),                                 # per catch
    "ptd": ("binom", _REC),                                 # per catch
    "int": ("binom", ("qb", "def", "role")),                # per incompletion
    "scr_yds": ("yards", ("qb", "def")),                    # per scramble
    "car_yds": ("yards", ("qb", "team", "def")),            # per QB carry (kneels included)
    "rtd": ("binom", ("qb", "team", "def")),                # per QB scramble or carry
}
QB_STATS = ("attempts", "completions", "pass_yards", "pass_tds", "ints", "sacks",
            "carries", "rush_yards", "rush_tds", "dk_points")
REC_STATS = ("targets", "receptions", "rec_yards", "rec_tds")


# ---------- data ----------
@dataclass
class Pregame:
    """Everything a forecast may see. No outcome field exists here, by design."""
    season: int
    week: int
    team: str
    opp: str
    starter: str                 # announced starter at decision time
    backup: str = "RELIEF"
    active: dict = field(default_factory=dict)  # receiver id -> RB/WR/TE


@dataclass
class QBLine:
    """One QB's game. plays = dropbacks + team non-scramble rushes while he was in."""
    plays: int = 0
    dropbacks: int = 0
    sacks: int = 0
    scrambles: int = 0
    scramble_yards: float = 0
    carries: int = 0
    carry_yards: float = 0
    rush_tds: int = 0
    ints: int = 0
    untargeted: int = 0
    targets: dict = field(default_factory=dict)  # receiver id -> [targets, catches, yards, TDs]

    @property
    def attempts(self):
        return self.dropbacks - self.sacks - self.scrambles

    def rec(self, i):
        return sum(v[i] for v in self.targets.values())

    def stats(self):
        s = dict(attempts=self.attempts, completions=self.rec(1), pass_yards=self.rec(2),
                 pass_tds=self.rec(3), ints=self.ints, sacks=self.sacks,
                 carries=self.carries + self.scrambles,
                 rush_yards=self.carry_yards + self.scramble_yards, rush_tds=self.rush_tds)
        s["dk_points"] = float(dk_points(s))
        return s


@dataclass
class TeamGame:
    pre: Pregame
    qbs: dict  # qb id -> QBLine

    def validate(self):
        for q, l in self.qbs.items():
            ok = (l.rec(0) + l.untargeted == l.attempts and l.dropbacks <= l.plays
                  and l.carries <= l.plays - l.dropbacks
                  and l.ints <= l.attempts - l.rec(1)
                  and l.rush_tds <= l.carries + l.scrambles
                  and all(0 <= v[3] <= v[1] <= v[0] for v in l.targets.values()))
            if not ok:
                p = self.pre
                raise ValueError(f"inconsistent line: {p.season} wk{p.week} {p.team} QB {q}: {l}")


def dk_points(s):
    """DraftKings QB points from football statistics (fumbles and 2-pt plays not modelled)."""
    return (0.04 * s["pass_yards"] + 4 * s["pass_tds"] - s["ints"]
            + 0.1 * s["rush_yards"] + 6 * s["rush_tds"]
            + 3 * (np.asarray(s["pass_yards"]) >= 300) + 3 * (np.asarray(s["rush_yards"]) >= 100))


# ---------- learning ----------
class Rate:
    def __init__(self, kind, slots):
        self.kind, self.slots = kind, ("league",) + slots
        self.hp = {s: [math.inf, 0.98, 0.6] for s in self.slots}  # inf strength = factor off
        self.mu = self.disp = 0.0
        self.shared = 0.0  # variance of a game effect common to one QB's receivers
        self.frozen = {}
        self.reset()

    def reset(self):
        self.state = defaultdict(dict)

    def _decay(self, st, slot, t):
        _, dw, ds = self.hp[slot]
        m = dw ** (t[1] - st[3]) if t[0] == st[2] else ds ** (t[0] - st[2])
        return st[0] * m, st[1] * m

    def _factor(self, slot, key, t):
        k = self.hp[slot][0]
        st = self.state[slot].get(key)
        if k == math.inf or st is None:
            return 1.0
        y, e = self._decay(st, slot, self.frozen.get(slot, t))
        return min(20.0, max(0.05, (k + y) / (k + e)))

    def rate(self, ctx, t):
        r = self.mu
        for s in self.slots:
            r *= self._factor(s, ctx[s], t)
        return r if self.kind != "binom" else min(0.999, max(1e-4, r))

    def observe(self, rows, t):
        """rows: [(ctx, n, y)] from ONE week. All are predicted before any is absorbed."""
        fs, preds = [], []
        on = [s for s in self.slots if self.hp[s][0] != math.inf]
        for ctx, _, _ in rows:
            f = [self._factor(s, ctx[s], t) for s in on]
            fs.append(f)
            preds.append(self.mu * math.prod(f))
        # binomials keep evidence in events; yards and plays in opportunities
        unit = 1.0 if self.kind == "binom" else self.mu
        for (ctx, n, y), f in zip(rows, fs):
            prod = math.prod(f)
            for s, fj in zip(on, f):
                if s in self.frozen:
                    continue
                st = self.state[s].get(ctx[s])
                a, e = self._decay(st, s, t) if st else (0.0, 0.0)
                self.state[s][ctx[s]] = (a + y / unit, e + n * self.mu / unit * prod / fj, *t)
        return preds

    def _run(self, weeks):
        self.reset()
        out = []
        for t, rows in weeks:
            out += self.observe(rows, t)
        return np.array(out)

    def _loss(self, p, n, y):
        if self.kind == "binom":
            p = np.clip(p, 1e-4, 0.999)
            return -(y * np.log(p) + (n - y) * np.log1p(-p))
        m = np.maximum(n * p, 1e-6)
        return m - y * np.log(m) if self.kind == "count" else (y - m) ** 2 / (2 * n)

    def fit(self, weeks):
        """weeks: [((season, week), rows)] in time order, all before the test period."""
        n = np.array([r[1] for _, rows in weeks for r in rows], float)
        y = np.array([r[2] for _, rows in weeks for r in rows], float)
        if not len(n):
            return
        self.mu = max(y.sum() / n.sum(), 1e-4)
        m, res = n * self.mu, y - n * self.mu
        # Pearson scale turns the loss into a quasi-likelihood under overdispersion
        var = {"binom": m * (1 - min(self.mu, .999)), "count": m, "yards": n}[self.kind]
        scale = max(np.mean(res ** 2 / var), 1.0 if self.kind != "yards" else 1e-6)

        def loss():
            return self._loss(self._run(weeks), n, y).sum() / scale
        best = loss()
        for _ in range(2):
            for s in self.slots:
                for i, grid in ((0, K_GRID + (math.inf,)), (1, DECAY_GRID), (2, SEASON_GRID)):
                    if i and self.hp[s][0] == math.inf:
                        break
                    for v in grid:
                        old = self.hp[s][i]
                        if v == old:
                            continue
                        # AIC: switching a factor on must pay for its three parameters
                        need = 3 if i == 0 and old == math.inf else (
                            -3 if v == math.inf else 0)
                        self.hp[s][i] = v
                        new = loss()
                        if new < best - need:
                            best = new
                        else:
                            self.hp[s][i] = old
        p = self._run(weeks)
        m, res = n * p, y - n * p
        if "defpos" in self.slots:
            # products of two receivers' residuals isolate what their QB's game has in common
            grp = defaultdict(list)
            for i, key in enumerate((t, c["team"], c["qb"]) for t, rows in weeks
                                    for c, _, _ in rows):
                grp[key].append(i)
            num = den = 0.0
            for ix in grp.values():
                num += res[ix].sum() ** 2 - (res[ix] ** 2).sum()
                den += m[ix].sum() ** 2 - (m[ix] ** 2).sum()
            self.shared = float(max(num / den, 0.0)) if den > 0 else 0.0
        own = np.maximum(res ** 2 - self.shared * m ** 2, 0)  # leave the rest to the receiver
        if self.kind == "binom":     # intra-game correlation of a beta-binomial
            p = np.clip(p, 1e-4, .999)
            r2 = own / (n * p * (1 - p))
            self.disp = float(np.clip((r2 - 1).sum() / max((n - 1).sum(), 1), 1e-6, .5))
        elif self.kind == "count":   # negative-binomial alpha
            self.disp = float(max((res ** 2 - m).sum() / (m ** 2).sum(), 1e-6))
        else:                        # variance per opportunity
            self.disp = float(max(np.mean(own / n), 1e-6))

    def draw(self, rng, n, ctx, t, mean=None):
        """n: array of opportunities. Returns an integer total per simulation."""
        r = self.rate(ctx, t) if mean is None else mean
        if self.kind == "binom":
            r, c = np.clip(r, 1e-4, .999), 1 / self.disp - 1 if self.disp else 1e6
            return rng.binomial(n, rng.beta(r * c, (1 - r) * c, len(n)))
        if self.kind == "count":
            a = self.disp or 1e-6
            return rng.poisson(rng.gamma(1 / a, a * r, len(n)))
        return np.rint(rng.normal(n * r, np.sqrt(n * self.disp))).astype(int)

    def draw_gamma(self, rng, n, r):
        """Positive yards with the same mean and variance as draw().
        shortcut: catches never lose yards; use empirical per-catch yards if tails miscalibrate."""
        th = self.disp / r
        return np.rint(rng.gamma(np.maximum(n * r / th, 1e-9), th)).astype(int) * (n > 0)


def allocate(rng, totals, shares, rho):
    """Split integer team totals among players; rows ALWAYS sum to totals.
    Dirichlet-multinomial. Use this for RB carries too, instead of independent binomials."""
    w = np.maximum(np.asarray(shares, float), 1e-9)
    c = 1 / max(rho, 1e-6) - 1
    g = np.maximum(rng.gamma(w / w.sum() * c, 1.0, (len(totals), len(w))), 1e-300)
    p = g / g.sum(1, keepdims=True)
    p /= p.sum(1, keepdims=True) * (1 + 1e-12)  # multinomial rejects sums above 1
    return rng.multinomial(totals, p)


class QBEngine:
    def __init__(self):
        self.rates = {k: Rate(*v) for k, v in SPECS.items()}
        self.last_start = {}   # team -> (season, qb)
        self.exit_shares = []  # historical share of plays when a starter left

    def role(self, pre):
        last = self.last_start.get(pre.team)
        return "spot" if last and last[0] == pre.season and last[1] != pre.starter else "start"

    @staticmethod
    def _ctx(pre, qb, role, recv=None, pos=None):
        return {"league": 0, "team": pre.team, "def": pre.opp, "qb": qb, "role": role,
                "recv": recv, "pos": pos, "defpos": (pre.opp, pos),
                "qbpos": (qb, pos), "qbrecv": (qb, recv)}

    @staticmethod
    def _pool(pre):
        return list(pre.active.items()) + [(("OTHER", pre.team), "OTHER")]

    def _rows(self, g):
        g.validate()
        pre, out = g.pre, defaultdict(list)
        total = sum(l.plays for l in g.qbs.values())
        other = ("OTHER", pre.team)

        def add(comp, ctx, n, y):
            if n > 0:
                out[comp].append((ctx, n, y))

        c = self._ctx(pre, pre.starter, "start")
        add("plays", c, 1 if total else 0, total)
        for q, l in g.qbs.items():
            role = self.role(pre) if q == pre.starter else "relief"
            c = self._ctx(pre, q, role)
            if q == pre.starter:
                add("exit", c, 1, int(l.plays < total))
            unsacked, rushes = l.dropbacks - l.sacks, l.plays - l.dropbacks
            add("dropback", c, l.plays, l.dropbacks)
            add("sack", c, l.dropbacks, l.sacks)
            add("scramble", c, unsacked, l.scrambles)
            add("carry", c, rushes, l.carries)
            add("untargeted", c, l.attempts, l.untargeted)
            add("int", c, l.attempts - l.rec(1), l.ints)
            add("scr_yds", c, l.scrambles, l.scramble_yards)
            add("car_yds", c, l.carries, l.carry_yards)
            add("rtd", c, l.scrambles + l.carries, l.rush_tds)
            got = defaultdict(lambda: [0, 0, 0, 0])
            for r, v in l.targets.items():
                key = r if r in pre.active else other
                got[key] = [a + b for a, b in zip(got[key], v)]
            n = l.attempts - l.untargeted
            for r, pos in self._pool(pre):
                rc = self._ctx(pre, q, role, r, pos)
                tg, ca, yd, td = got[r]
                add("target", rc, n, tg)
                add("catch", rc, tg, ca)
                add("ypc", rc, ca, yd)
                add("ptd", rc, ca, td)
        return out

    def _note_starters(self, games):
        for g in games:
            p, line = g.pre, g.qbs.get(g.pre.starter)
            total = sum(l.plays for l in g.qbs.values())
            if line and line.plays < total:
                self.exit_shares.append(line.plays / total)
            self.last_start[p.team] = (p.season, p.starter)

    def fit(self, games):
        """Learn hyperparameters AND states from completed games."""
        self.__init__()
        data = defaultdict(list)
        for t, wk in by_week(games):
            rows = defaultdict(list)
            for g in wk:
                for k, v in self._rows(g).items():
                    rows[k] += v
            for k, v in rows.items():
                data[k].append((t, v))
            self._note_starters(wk)
        for k, r in self.rates.items():
            r.fit(data[k])
        return self

    def observe(self, games):
        """Absorb ONE completed week. Call only after that week is forecast."""
        if len({(g.pre.season, g.pre.week) for g in games}) > 1:
            raise ValueError("observe() takes one week at a time")
        rows = defaultdict(list)
        for g in games:
            for k, v in self._rows(g).items():
                rows[k] += v
        t = (games[0].pre.season, games[0].pre.week)
        for k, v in rows.items():
            self.rates[k].observe(v, t)
        self._note_starters(games)

    def freeze_qb(self, t):
        """Pin every QB-specific factor at time t; everything else keeps learning."""
        for r in self.rates.values():
            r.frozen = {s: t for s in r.slots if s in QB_SLOTS}

    def simulate(self, pre, n=2000, seed=0, plays=None, dropback=None,
                 shares=None, rec_rates=None):
        """Joint simulation of one team game. Optional hooks for the existing engine:
        plays / dropback: pregame means from the team-volume layer
        shares: {receiver: target share} (QB tilts are applied on top)
        rec_rates: {receiver: {"catch"|"ypc"|"ptd": rate}} (QB/defense/role applied on top)
        """
        if pre.backup == pre.starter:
            raise ValueError("backup must differ from starter")
        R, rng, t = self.rates, np.random.default_rng(seed), (pre.season, pre.week)
        pool, role = self._pool(pre), self.role(pre)
        c0 = self._ctx(pre, pre.starter, role)
        total = R["plays"].draw(rng, np.ones(n), c0, t, plays)
        first = total.copy()
        left = R["exit"].draw(rng, np.ones(n, int), c0, t) > 0
        frac = rng.choice(self.exit_shares or [1.0], n)
        first[left] = np.rint(total * frac).astype(int)[left]
        rec = {r: np.zeros((4, n), int) for r, _ in pool}
        qbs, rb = {}, np.zeros(n, int)
        for q, ro, pl in ((pre.starter, role, first), (pre.backup, "relief", total - first)):
            c = self._ctx(pre, q, ro)
            d = R["dropback"].draw(rng, pl, c, t, dropback)
            sacks = R["sack"].draw(rng, d, c, t)
            scr = R["scramble"].draw(rng, d - sacks, c, t)
            att = d - sacks - scr
            car = R["carry"].draw(rng, pl - d, c, t)
            rb += pl - d - car
            targeted = att - R["untargeted"].draw(rng, att, c, t)
            ctxs = [self._ctx(pre, q, ro, r, pos) for r, pos in pool]
            T = R["target"]
            w = []
            for (r, _), rc in zip(pool, ctxs):
                base = T.rate(rc, t)
                if shares and r in shares:
                    base = shares[r] * T._factor("qbpos", rc["qbpos"], t) \
                        * T._factor("qbrecv", rc["qbrecv"], t)
                w.append(base)
            tg = allocate(rng, targeted, w, T.disp)
            line = np.zeros((4, n), int)
            day = {k: rng.gamma(1 / R[k].shared, R[k].shared, n) if R[k].shared > 1e-9
                   else 1.0 for k in ("catch", "ypc", "ptd")}
            for j, ((r, _), rc) in enumerate(zip(pool, ctxs)):
                given = (rec_rates or {}).get(r, {})
                m = {k: (math.prod([given[k]] + [R[k]._factor(s, rc[s], t)
                                                 for s in ("qb", "defpos", "role")])
                         if k in given else R[k].rate(rc, t)) * day[k] for k in day}
                ca = R["catch"].draw(rng, tg[:, j], rc, t, m["catch"])
                td = R["ptd"].draw(rng, ca, rc, t, m["ptd"])
                yd = np.maximum(R["ypc"].draw_gamma(rng, ca, np.maximum(m["ypc"], .1)), td)
                got = np.array([tg[:, j], ca, yd, td])
                rec[r] += got
                line += got
            s = dict(plays=pl, dropbacks=d, attempts=att, completions=line[1],
                     pass_yards=line[2], pass_tds=line[3],
                     ints=R["int"].draw(rng, att - line[1], c, t), sacks=sacks,
                     carries=scr + car, rush_tds=R["rtd"].draw(rng, scr + car, c, t),
                     rush_yards=R["scr_yds"].draw(rng, scr, c, t)
                     + R["car_yds"].draw(rng, car, c, t))
            s["dk_points"] = dk_points(s)
            qbs[q] = s
        return {"plays": total, "qbs": qbs, "other_carries": rb,
                "receivers": {r: dict(zip(REC_STATS, v)) for r, v in rec.items()}}


# ---------- validation ----------
def by_week(games):
    d = defaultdict(list)
    for g in games:
        d[g.pre.season, g.pre.week].append(g)
    return sorted(d.items())


def crps(x, y):
    """CRPS of the empirical distribution. Not the "fair" variant: that would score a short
    list of past games as if its true distribution were known, flattering the benchmark."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    spread = ((2 * np.arange(1, n + 1) - n - 1) * x).sum() / n ** 2
    return float(np.abs(x - y).mean() - spread)


def walk_forward(games, test_season, n=1000, trail=8):
    """Returns (score rows, diagnosis rows). Fits only on seasons before test_season.
    Arms: u = updated, f = identical but QB states frozen at season start,
    b = QB's last `trail` starts as an empirical distribution (benchmark only)."""
    train = [g for g in games if g.pre.season < test_season]
    weeks = by_week([g for g in games if g.pre.season == test_season])
    if not train or not weeks:
        raise ValueError("need games before and during test_season")
    up = QBEngine().fit(train)
    fr = copy.deepcopy(up)
    fr.freeze_qb(weeks[0][0])
    known, hist, league = set(), defaultdict(list), []

    def remember(g):
        l = g.qbs.get(g.pre.starter)
        if l:
            hist[g.pre.starter].append(l.stats())
            league.append(l.stats())
    for _, wk in by_week(train):
        for g in wk:
            remember(g)
            known.update(g.qbs)
    rows, diag = [], []
    for t, wk in weeks:
        for i, g in enumerate(wk):
            p, seed = g.pre, [*t, i]
            line = g.qbs.get(p.starter)
            if line is None:
                continue
            u, f = up.simulate(p, n, seed), fr.simulate(p, n, seed)
            tag = dict(week=t[1], team=p.team, qb=p.starter, role=up.role(p),
                       known=p.starter in known)
            past = hist[p.starter][-trail:]
            past = past if len(past) >= 2 else league[-200:]
            act = line.stats()

            def score(who, stat, xu, xf, y, xb=None):
                lo, hi = np.quantile(xu, (.1, .9))
                rows.append(dict(tag, who=who, stat=stat, actual=y, mean=float(xu.mean()),
                                 mean_f=float(xf.mean()), cover=lo <= y <= hi,
                                 u=crps(xu, y), f=crps(xf, y),
                                 b=crps(xb, y) if xb is not None else math.nan))
            su, sf = u["qbs"][p.starter], f["qbs"][p.starter]
            for s in QB_STATS:
                score(p.starter, s, su[s], sf[s], act[s], [h[s] for h in past])
            for r in p.active:
                v = np.sum([l.targets.get(r, (0,) * 4) for l in g.qbs.values()], axis=0)
                for s, y in zip(REC_STATS, v):
                    score(r, s, u["receivers"][r][s], f["receivers"][r][s], float(y))
            diag += [dict(tag, **d) for d in diagnose(su, u["plays"], line,
                                                     sum(l.plays for l in g.qbs.values()))]
        for g in wk:
            remember(g)
        up.observe(wk)
        fr.observe(wk)
    return rows, diag


def compare(rows, a="f", b="u", boot=2000, seed=0):
    """% CRPS improvement of b over a, with a week-block bootstrap 95% interval."""
    d = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        if not math.isnan(r[a]):
            d[r["week"]][0] += r[a]
            d[r["week"]][1] += r[b]
    x = np.array(list(d.values()))
    if not len(x):
        return None
    pick = np.random.default_rng(seed).integers(0, len(x), (boot, len(x)))
    s = x[pick].sum(1)
    lo, hi = np.quantile(100 * (1 - s[:, 1] / s[:, 0]), (.025, .975))
    return float(100 * (1 - x[:, 1].sum() / x[:, 0].sum())), float(lo), float(hi)


def report(rows):
    """Print per-statistic skill, bias (forecast - actual) and calibration."""
    print(f"{'statistic':<13}{'n':>6}{'MAE':>8}{'bias':>8}{'cover80':>9}"
          f"{'vs frozen % [95% CI]':>27}{'vs trailing %':>27}")

    def fmt(c):
        return "-" if c is None else f"{c[0]:.2f} [{c[1]:.2f}, {c[2]:.2f}]"
    for s in QB_STATS + REC_STATS:
        r = [x for x in rows if x["stat"] == s]
        if r:
            e = np.array([x["mean"] - x["actual"] for x in r])
            print(f"{s:<13}{len(r):>6}{np.abs(e).mean():>8.2f}{e.mean():>8.2f}"
                  f"{np.mean([x['cover'] for x in r]):>9.2f}"
                  f"{fmt(compare(r)):>27}{fmt(compare(r, 'b')):>27}")


CHAINS = {  # statistic: ordered quantities; each ratio is one cause of error
    "pass_yards": ("team_plays", "plays", "dropbacks", "attempts", "completions", "pass_yards"),
    "pass_tds": ("team_plays", "plays", "dropbacks", "attempts", "completions", "pass_tds"),
    "ints": ("team_plays", "plays", "dropbacks", "attempts", "ints"),
    "rush_yards": ("team_plays", "plays", "carries", "rush_yards"),
    "rush_tds": ("team_plays", "plays", "carries", "rush_tds"),
}


def diagnose(sim, sim_plays, line, team_plays):
    """Exact Shapley split of (actual - forecast mean) across the football chain."""
    act = dict(line.stats(), team_plays=team_plays, plays=line.plays, dropbacks=line.dropbacks)
    fc = {k: float(np.mean(v)) for k, v in dict(sim, team_plays=sim_plays).items()}
    out = []
    for stat, ch in CHAINS.items():
        names = [ch[0]] + [f"{b}/{a}" for a, b in zip(ch, ch[1:])]

        def factors(v, default=None):
            return [v[ch[0]]] + [v[b] / v[a] if v[a] else (default[i + 1] if default else 0.0)
                                 for i, (a, b) in enumerate(zip(ch, ch[1:]))]
        F = factors(fc)
        A = factors(act, F)  # an unobserved ratio gets no blame
        blame, perms = np.zeros(len(F)), list(permutations(range(len(F))))
        for perm in perms:
            x = list(F)
            prev = math.prod(x)
            for j in perm:
                x[j] = A[j]
                cur = math.prod(x)
                blame[j] += cur - prev
                prev = cur
        out.append(dict(stat=stat, error=act[stat] - fc[stat],
                        causes=dict(zip(names, (blame / len(perms)).tolist()))))
    return out


def diagnosis_summary(diag):
    """Per statistic and cause: mean signed (actual - forecast) and mean absolute contribution."""
    d = defaultdict(list)
    for r in diag:
        for k, v in r["causes"].items():
            d[r["stat"], k].append(v)
    return {k: dict(signed=float(np.mean(v)), size=float(np.mean(np.abs(v))))
            for k, v in d.items()}


# ---------- nflverse loading ----------
def load_nflverse(pbp_csvs, roster_csvs, starters):
    """Play-by-play + weekly rosters -> [TeamGame].
    starters: {(game_id, team): qb gsis id}, as announced before kickoff."""
    pos, act = {}, defaultdict(dict)
    for path in roster_csvs:
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                p = {"FB": "RB", "HB": "RB"}.get(r["position"], r["position"])
                pos[r["gsis_id"]] = p
                if r["status"] == "ACT" and p in ("QB", "RB", "WR", "TE"):
                    act[int(r["season"]), int(r["week"]), r["team"]][r["gsis_id"]] = p
    plays = defaultdict(list)
    for path in pbp_csvs:
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["posteam"] and r["play_type"] in ("pass", "run", "qb_kneel", "qb_spike") \
                        and not _f(r, "two_point_attempt"):
                    plays[r["game_id"], r["posteam"]].append(r)
    games, skipped = [], []
    for (gid, team), ps in plays.items():
        ps.sort(key=lambda r: float(r["play_id"]))
        season, week = int(ps[0]["season"]), int(ps[0]["week"])
        roster, qb = act.get((season, week, team)), starters.get((gid, team))
        if not roster or not qb:
            skipped.append((gid, team))
            continue
        g = TeamGame(Pregame(season, week, team, ps[0]["defteam"], qb,
                             next((i for i, p in roster.items() if p == "QB" and i != qb),
                                  "RELIEF"),
                             {i: p for i, p in roster.items() if p != "QB"}), {})
        for r in ps:
            scr = _f(r, "qb_scramble")
            passer = r["rusher_player_id"] if scr else r["passer_player_id"]
            drop = scr or _f(r, "pass_attempt") or _f(r, "sack")
            if not drop and not _f(r, "rush_attempt"):
                continue
            if drop:
                if pos.get(passer) != "QB":
                    continue  # trick pass by a non-QB
                qb = passer
            l = g.qbs.setdefault(qb, QBLine())
            l.plays += 1
            if not drop:
                if r["rusher_player_id"] == qb:
                    l.carries += 1
                    l.carry_yards += _f(r, "rushing_yards")
                    l.rush_tds += int(_f(r, "rush_touchdown"))
                continue
            l.dropbacks += 1
            if _f(r, "sack"):
                l.sacks += 1
            elif scr:
                l.scrambles += 1
                l.scramble_yards += _f(r, "rushing_yards")
                l.rush_tds += int(_f(r, "rush_touchdown"))
            else:
                l.ints += int(_f(r, "interception"))
                rid, ca = r["receiver_player_id"], int(_f(r, "complete_pass"))
                if rid in ("", "NA") and not ca:
                    l.untargeted += 1
                else:
                    v = l.targets.setdefault(rid or "UNKNOWN", [0, 0, 0, 0])
                    v[0] += 1
                    v[1] += ca
                    v[2] += _f(r, "passing_yards") if ca else 0
                    v[3] += int(ca and _f(r, "pass_touchdown"))
        g.validate()
        games.append(g)
    if skipped:
        print(f"load_nflverse: skipped {len(skipped)} team-games without roster or starter, "
              f"e.g. {skipped[:3]}")
    return games


def _f(r, k):
    v = r.get(k)
    return float(v) if v not in (None, "", "NA") else 0.0