"""Probability that each quarterback starts, from pregame information. Research code.
Needs numpy and pregame_data.py. DATA and OUT are that module's folders.

  python qb_starter.py labels DATA         who really started; writes DATA/starter_labels.csv
  python qb_starter.py run DATA OUT        walk-forward test; writes OUT/starter_probs.csv

DATA also needs nflverse snap_counts_YYYY.csv and play_by_play_YYYY.csv.gz. Labels come from
play-by-play (first QB to drop back) because nflverse's own *_qb_id is sometimes wrong, e.g.
naming a quarterback who was inactive.

Model: for each team game, a softmax over the listed QBs. Before every week it is refitted on
all earlier weeks, so it learns continuously. Regularization and forgetting are not fixed by
hand: several settings run side by side and each week uses whichever predicted best so far.
The final "blend" averages this model with the simple chart rule, weighted by how well each has
predicted so far with the same kind of chart (timestamped or not).
Actual starters are used only as labels of games already completed.
"""
import csv
import gzip
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import pregame_data as P

FEATURES = {  # group -> features; a group can be dropped to measure its worth
    "chart": ("first", "second", "unlisted", "first_timed", "second_timed", "unlisted_timed"),
    "chart change": ("promoted", "demoted"),
    "previous starts": ("prev", "prev_timed", "opener_prev", "share4", "career", "team_starts"),
    "recent playing time": ("snaps_last", "prev_pulled"),
    "injury": ("questionable", "doubtful", "no_practice", "limited"),
    "returning": ("absent_last", "absent_last_first"),
    "rookie": ("rookie", "rookie_r1", "rookie_r1_late"),
    "situation": ("prev_final_week", "prev_losing"),
}
NAMES = [f for g in FEATURES.values() for f in g]
SETTINGS = [(l2, keep) for l2 in (0.3, 1.0, 3.0, 10.0) for keep in (1.0, 0.5)]


# ---------- data ----------
def labels(data):
    data, out = Path(data), []
    games = {g["game_id"]: g for g in P.read(data / "games.csv")}
    for y in P.SEASONS:
        qbs = {r["gsis_id"] for r in P.read(data / f"roster_weekly_{y}.csv")
               if r["position"] == "QB" and r["gsis_id"]}
        first = {}
        with gzip.open(data / f"play_by_play_{y}.csv.gz", "rt", encoding="utf-8", newline="") as fh:
            rd = csv.reader(fh)
            head = next(rd)
            gid, team, pid, kind, scr, passer, rusher = (head.index(c) for c in (
                "game_id", "posteam", "play_id", "play_type", "qb_scramble", "passer_player_id",
                "rusher_player_id"))
            for r in rd:
                if r[kind] not in ("pass", "run"):
                    continue
                q = r[rusher] if r[scr] in ("1", "1.0") else r[passer]
                k, n = (r[gid], r[team]), float(r[pid])
                if q in qbs and (k not in first or n < first[k][0]):
                    first[k] = (n, q)
        for (g, t), (_, q) in first.items():
            side = "home" if games[g]["home_team"] == t else "away"
            out.append(dict(season=y, game_id=g, team=t, qb_id=q, nflverse=games[g][f"{side}_qb_id"]))
    P.write(data / "starter_labels.csv", list(out[0]), out)
    bad = [r for r in out if r["qb_id"] != r["nflverse"]]
    print(len(out), "team games;", len(bad), "differ from nflverse *_qb_id:",
          {y: sum(r["season"] == y for r in bad) for y in P.SEASONS})


def load(data, out):
    """[{key fields, start (actual starter), cands: [{id, pregame facts}]}] in week order."""
    data, out = Path(data), Path(out)
    ros, snaps = {}, {}
    for y in P.SEASONS:
        pfr = {}
        for r in P.read(data / f"roster_weekly_{y}.csv"):
            if r["gsis_id"]:
                if r["pfr_id"]:
                    pfr[r["pfr_id"]] = r["gsis_id"]
                ros[r["gsis_id"]] = (r["rookie_year"], r["draft_number"])
        p = data / f"snap_counts_{y}.csv"
        for r in P.read(p) if p.exists() else ():
            if r["pfr_player_id"] in pfr:
                snaps[r["game_id"], pfr[r["pfr_player_id"]]] = float(r["offense_pct"] or 0)
    chart, timed, act, hurt, rule = defaultdict(dict), {}, defaultdict(set), {}, {}
    for r in P.read(out / "pregame_depth.csv"):
        if r["position"] == "QB":
            k = (r["game_id"], r["team"])
            chart[k][r["gsis_id"]] = int(r["rank"])
            timed[k] = r["grade"] == "A"
    for r in P.read(out / "pregame_active.csv"):
        if r["position"] == "QB" and r["status"] == "ACT":
            act[r["game_id"], r["team"]].add(r["gsis_id"])
    for r in P.read(out / "pregame_injuries.csv"):
        hurt[r["game_id"], r["gsis_id"]] = (r["status"], r["practice"])
    for r in P.read(out / "pregame_starters.csv"):
        rule[r["game_id"], r["team"]] = (r["qb_id"], r["confidence"])
    real = {(r["game_id"], r["team"]): r["qb_id"] for r in P.read(data / "starter_labels.csv")}
    games = []
    for g in sorted(P.read(data / "games.csv"), key=lambda g: (int(g["season"]), int(g["week"]))):
        for s, o in (("home", "away"), ("away", "home")):
            k = (g["game_id"], g[f"{s}_team"])
            won = None if not g["result"] else (float(g["result"]) > 0) == (s == "home")
            games.append(dict(
                season=int(g["season"]), week=int(g["week"]), type=g["game_type"], game_id=k[0],
                team=k[1], won=won,
                # before 2021 only career start counts use this, so nflverse's field will do
                start=None if not g["result"] else real.get(k) if int(g["season"]) in P.SEASONS
                else g[f"{s}_qb_id"],
                rule=rule.get(k, (None, "check")), timed=timed.get(k, False),
                cands=[dict(id=q, rank=chart[k].get(q, 9), hurt=hurt.get((k[0], q), ("", "")),
                            info=ros.get(q, ("", "")))
                       # charted QBs count only if no active list exists
                       for q in sorted(act[k] or chart[k])],
                snaps={q: v for q in act[k] if (v := snaps.get((k[0], q))) is not None}))
    return games


class History:
    """What was known from completed games. add() only after a week is forecast."""

    def __init__(self):
        self.career, self.with_team = defaultdict(int), defaultdict(int)
        self.team = defaultdict(list)  # team -> completed games, oldest first

    def add(self, g):
        if g["start"]:
            self.career[g["start"]] += 1
            self.with_team[g["team"], g["start"]] += 1
            self.team[g["team"]].append(g)

    def features(self, g):
        past = self.team[g["team"]][-4:]
        now = [x for x in past if x["season"] == g["season"]]
        last = now[-1] if now else None
        losing = sum(x["won"] is False for x in now[-3:]) / 3
        rows, timed = [], float(g["timed"])
        for c in g["cands"]:
            q, rank = c["id"], c["rank"]
            first, second, off = float(rank == 1), float(rank == 2), float(rank == 9)
            prev = float(bool(last) and last["start"] == q)
            was = {x["id"]: x["rank"] for x in last["cands"]} if last else {}
            snap = last["snaps"].get(q, 0.0) if last else 0.0
            absent = float(bool(last and last["cands"]) and q not in was)
            year, pick = c["info"]
            rook = float(year == str(g["season"]))
            r1 = rook * (pick not in ("", "NA") and float(pick) <= 32)
            status, practice = c["hurt"]
            rows.append(dict(
                first=first, second=second, unlisted=off, first_timed=first * timed,
                second_timed=second * timed, unlisted_timed=off * timed,
                promoted=float(was.get(q, rank) > rank), demoted=float(was.get(q, rank) < rank),
                prev=prev, prev_timed=prev * timed,
                opener_prev=float(not last and bool(past) and past[-1]["start"] == q),
                share4=sum(x["start"] == q for x in now) / len(now) if now else 0.0,
                career=math.log1p(self.career[q]) / 5,
                team_starts=math.log1p(self.with_team[g["team"], q]) / 5,
                snaps_last=snap,
                prev_pulled=prev * float(bool(last and last["snaps"]) and snap < .5),
                questionable=float(status == "Questionable"),
                doubtful=float(status in ("Doubtful", "Out")),
                no_practice=float(practice.startswith("Did Not")),
                limited=float(practice.startswith("Limited")),
                absent_last=absent, absent_last_first=absent * first,
                rookie=rook, rookie_r1=r1, rookie_r1_late=r1 * g["week"] / 18,
                prev_final_week=prev * float(g["type"] == "REG" and g["week"] == 18),
                prev_losing=prev * losing))
        return np.array([[r[f] for f in NAMES] for r in rows]).reshape(len(rows), len(NAMES))


# ---------- model ----------
def softmax(u, starts):
    """Softmax within consecutive groups beginning at `starts`."""
    size = np.diff(np.append(starts, len(u)))
    e = np.exp(u - np.repeat(np.maximum.reduceat(u, starts), size))
    return e / np.repeat(np.add.reduceat(e, starts), size)


def fit(X, y, starts, w, l2, b):
    """Weighted conditional logit by Newton's method (the problem is convex)."""
    size = np.diff(np.append(starts, len(y)))
    W = np.repeat(w, size)
    for _ in range(25):
        p = softmax(X @ b, starts)
        wp = (W * p)[:, None] * X
        grad = X.T @ (W * (y - p)) - l2 * b
        mean = np.add.reduceat(p[:, None] * X, starts)
        step = np.linalg.solve(X.T @ wp - (w[:, None] * mean).T @ mean + l2 * np.eye(len(b)), grad)
        b = b + step
        if np.abs(step).max() < 1e-6:
            break
    return b


class StarterModel:
    """predict(g) before a week; learn(week) after it."""

    def __init__(self, drop=()):
        self.use = [i for i, f in enumerate(NAMES)
                    if not any(f in FEATURES[g] for g in drop)]
        self.hist = History()
        self.X, self.y, self.season = [], [], []
        self.b = [np.zeros(len(self.use)) for _ in SETTINGS]
        self.score = np.zeros(len(SETTINGS))  # running log loss of each setting
        self._pending = {}
        self.best = 0

    def refit(self, season):
        if self.X:
            X, y = np.vstack(self.X), np.concatenate(self.y)
            starts = np.cumsum([0] + [len(v) for v in self.y[:-1]])
            age = season - np.array(self.season)
            self.b = [fit(X, y, starts, keep ** age, l2, b)
                      for (l2, keep), b in zip(SETTINGS, self.b)]
        self.best = int(np.argmin(self.score))

    def predict(self, g):
        """{qb id: probability}. Call refit(season) once before each week."""
        if not g["cands"]:
            return {}
        X = self.hist.features(g)[:, self.use]
        ps = [softmax(X @ b, [0]) for b in self.b]
        self._pending[g["game_id"], g["team"]] = (X, ps)
        return {c["id"]: float(v) for c, v in zip(g["cands"], ps[self.best])}

    def learn(self, week):
        for g in week:
            X, ps = self._pending.pop((g["game_id"], g["team"]), (None, None))
            ids = [c["id"] for c in g["cands"]]
            if X is not None and g["start"] in ids:
                i = ids.index(g["start"])
                if self.X:
                    self.score += [-math.log(max(p[i], 1e-9)) for p in ps]
                self.X.append(X)
                self.y.append(np.eye(len(ids))[i])
                self.season.append(g["season"])
            self.hist.add(g)


# ---------- evaluation ----------
def walk_forward(games, first_test=2022, drop=()):
    """One row per team game. Nothing is excluded for what happened in it: an actual starter
    nobody listed simply costs every method a full miss."""
    m, rows = StarterModel(drop), []
    weeks = defaultdict(list)
    for g in games:
        weeks[g["season"], g["week"]].append(g)
    tally, past = {}, defaultdict(lambda: np.zeros(2))  # past: log loss of model, hedged rule
    for (season, week), wk in sorted(weeks.items()):
        if season < min(P.SEASONS):
            for g in wk:
                m.hist.add(g)
            continue
        m.refit(season)
        for g in wk:
            p = m.predict(g)
            pick, conf = g["rule"]
            others = [q for q in p if q != pick]
            # a new chart type starts from the older type's record, worth one game
            h0, n0 = tally.get((conf, False), (0.5, 1.0))
            h, n = tally.get((conf, g["timed"]), (h0 / n0, 1.0))
            # the rule given its own past hit rate: a fair probabilistic opponent
            hedge = {pick: h / n if others else 1.0, **{q: (1 - h / n) / len(others) for q in others}}
            v = np.exp(past[g["timed"]].min() - past[g["timed"]])  # Bayesian model averaging
            v /= v.sum()
            ids = sorted({*p, *hedge} - {None})
            blend = {q: v[0] * p.get(q, 0.0) + v[1] * hedge.get(q, 0.0) for q in ids}
            g["_said"] = (p, hedge)
            if season >= first_test:
                rows.append(dict(season=season, week=(season, week), game_id=g["game_id"],
                                 team=g["team"], start=g["start"], conf=conf, n=len(p),
                                 model=p, rule={pick: 1.0}, hedge=hedge, blend=blend))
        for g in wk:
            said = g.pop("_said")
            if g["start"]:
                k = (g["rule"][1], g["timed"])
                h0, n0 = tally.get((k[0], False), (0.5, 1.0))
                h, n = tally.get(k, (h0 / n0, 1.0))
                tally[k] = (h + (g["rule"][0] == g["start"]), n + 1)
                past[g["timed"]] += [logloss(x, g["start"]) for x in said]
        m.learn(wk)
    return rows, m


def brier(p, start):
    """0 is perfect, 2 is certain and wrong."""
    return sum((v - (q == start)) ** 2 for q, v in p.items()) + (start not in p)


def logloss(p, start):
    return -math.log(max(p.get(start, 0.0), 0.001))


def hit(p, start):
    return bool(p) and max(p, key=p.get) == start


def compare(rows, a, b, f=brier, boot=4000):
    """Average improvement of b over a in f (positive = b better), 95% week-block interval."""
    d = defaultdict(lambda: [0.0, 0])
    for r in rows:
        d[r["week"]][0] += f(r[a], r["start"]) - f(r[b], r["start"])
        d[r["week"]][1] += 1
    x = np.array(list(d.values()))
    s = x[np.random.default_rng(0).integers(0, len(x), (boot, len(x)))].sum(1)
    lo, hi = np.quantile(s[:, 0] / s[:, 1], (.025, .975))
    return x[:, 0].sum() / x[:, 1].sum(), lo, hi


def calibration(rows, arm="model", edges=(0, .02, .1, .3, .5, .7, .9, .98, 1.0001)):
    """Every QB's probability against how often he started: [(low, high, n, said, happened)]."""
    x = np.array([(v, q == r["start"]) for r in rows for q, v in r[arm].items()], float)
    return [(a, b, int(k.sum()), x[k, 0].mean(), x[k, 1].mean()) for a, b in zip(edges, edges[1:])
            if (k := (x[:, 0] >= a) & (x[:, 0] < b)).any()]


def summary(rows, label):
    if not rows:
        return
    m = lambda f, a: np.mean([f(r[a], r["start"]) for r in rows])
    print(f"{label:<26}{len(rows):>5}  accuracy rule {m(hit, 'rule'):.1%} model {m(hit, 'model'):.1%} blend {m(hit, 'blend'):.1%}"
          f"  Brier rule {m(brier, 'rule'):.4f} hedged {m(brier, 'hedge'):.4f} model {m(brier, 'model'):.4f} blend {m(brier, 'blend'):.4f}"
          f"  logloss hedged {m(logloss, 'hedge'):.3f} model {m(logloss, 'model'):.3f}"
          f" blend {m(logloss, 'blend'):.3f}")


def run(data, out):
    games = load(data, out)
    rows, m = walk_forward(games)
    done = [r for r in rows if r["start"]]
    print("Actual starter not among listed QBs:", sum(r["start"] not in r["model"] for r in done))
    print("No QB listed:", sum(not r["model"] for r in done))
    summary(done, "all 2022-26")
    for y in sorted({r["season"] for r in done}):
        for c in ("clear", "check"):
            summary([r for r in done if r["season"] == y and r["conf"] == c], f"{y} {c}")
    for c in ("clear", "check"):
        k = [r for r in done if r["conf"] == c]
        summary(k, c)
        for a in ("rule", "hedge"):
            print(f"   {c}: Brier gain vs {a}: {'%.4f [%.4f, %.4f]' % compare(k, a, 'model')}")
    sure = lambda r: bool(r["model"]) and max(r["model"].values()) >= .95
    summary([r for r in done if sure(r)], "model 95%+ sure")
    summary([r for r in done if not sure(r)], "model unsure")
    for a in ("rule", "hedge"):
        print(f"Brier gain vs {a}: {'%.4f [%.4f, %.4f]' % compare(done, a, 'model')}")
    print("log-loss gain vs hedged:", "%.4f [%.4f, %.4f]" % compare(done, "hedge", "model", logloss))
    print("accuracy gain vs rule:", "%.4f [%.4f, %.4f]" % compare(done, "rule", "model", lambda p, s: -hit(p, s)))
    for a in ("rule", "hedge", "model"):
        print(f"blend Brier gain vs {a}: {'%.4f [%.4f, %.4f]' % compare(done, a, 'blend')}")
    print("blend accuracy gain vs rule:", "%.4f [%.4f, %.4f]" % compare(done, "rule", "blend", lambda p, s: -hit(p, s)))
    for label, pick in (("2022-24, untimed charts", lambda r: r["season"] < 2025),
                        ("2025-26, timed charts", lambda r: r["season"] >= 2025)):
        k = [r for r in done if pick(r)]
        summary(k, label)
        for a in ("rule", "hedge"):
            for b in ("model", "blend"):
                print(f"   {b} Brier gain vs {a}: {'%.4f [%.4f, %.4f]' % compare(k, a, b)}")
    for c in ("clear", "check"):
        k = [r for r in done if r["conf"] == c]
        for a in ("rule", "hedge"):
            print(f"   {c}: blend Brier gain vs {a}: {'%.4f [%.4f, %.4f]' % compare(k, a, 'blend')}")
    print("Calibration of blend: range, n, predicted, happened")
    for c in calibration(done, "blend"):
        print("  %.2f-%.2f %6d   %.3f  %.3f" % c)
    print("Calibration of model: range, n, predicted, happened")
    for c in calibration(done):
        print("  %.2f-%.2f %6d   %.3f  %.3f" % c)
    print("Setting in use (shrinkage, season memory):", SETTINGS[m.best])
    print("Worth of each group (log loss lost without it, 95% interval):")
    for g in FEATURES:
        w = [r for r in walk_forward(games, drop=(g,))[0] if r["start"]]
        z = [dict(week=a["week"], start=a["start"], model=a["model"], without=b["model"])
             for a, b in zip(done, w)]
        print(f"  {g:<22}{'%.4f [%.4f, %.4f]' % compare(z, 'without', 'model', logloss)}")
    P.write(Path(out) / "starter_probs.csv",
            ["season", "week", "game_id", "team", "qb_id", "prob", "rule_pick", "rule_confidence"],
            [dict(season=r["season"], week=r["week"][1], game_id=r["game_id"], team=r["team"],
                  qb_id=q, prob=round(v, 5), rule_pick=int(q in r["rule"]),
                  rule_confidence=r["conf"]) for r in rows for q, v in r["blend"].items()])


if __name__ == "__main__":
    if (sys.argv[1:2], len(sys.argv)) == (["labels"], 3):
        labels(sys.argv[2])
    elif (sys.argv[1:2], len(sys.argv)) == (["run"], 4):
        run(*sys.argv[2:])
    else:
        sys.exit(__doc__)
